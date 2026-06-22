"""
Ideogram 4 LoRA Training with CLIP text conditioning - fixed flow matching
"""

import os, time, logging
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("C:/ideogram4/training.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

WEIGHTS_DIR    = "C:/ideogram4/weights_fp8"
LATENTS_DIR    = "C:/ideogram4/cache/latents"
OUTPUT_DIR     = "C:/ideogram4/lora_output"

LORA_RANK      = 4
LORA_ALPHA     = 8
LORA_DROPOUT   = 0.05
LEARNING_RATE  = 1e-4
PROJ_LR        = 1e-3
BATCH_SIZE     = 1
SAVE_EVERY     = 500
LOG_EVERY      = 50
CLIP_DIM       = 768
TRANSFORMER_DIM = 53248

os.makedirs(OUTPUT_DIR, exist_ok=True)


class CachedDataset(Dataset):
    def __init__(self, latents_dir):
        self.latents_dir = Path(latents_dir)
        self.files = sorted(self.latents_dir.glob("*.pt"))
        log.info(f"Dataset: {len(self.files)} cached items")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        return {"latent": data["latent"].float(), "text": data["text"]}


def find_latest_checkpoint(output_dir):
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def main():
    log.info("=" * 60)
    log.info(f"Ideogram 4 LoRA + CLIP Training -- {datetime.now()}")
    log.info("=" * 60)

    n_cached = len(list(Path(LATENTS_DIR).glob("*.pt")))
    if n_cached == 0:
        log.error("No cached latents. Run preprocess_vae.py first.")
        return
    log.info(f"Cached latents: {n_cached}")

    log.info("Loading CLIP ViT-L/14...")
    clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-large-patch14", torch_dtype=torch.float32)
    clip_encoder.eval()
    clip_encoder.requires_grad_(False)
    log.info("CLIP loaded.")

    projection = nn.Linear(CLIP_DIM, TRANSFORMER_DIM, bias=True)
    nn.init.normal_(projection.weight, std=0.02)
    nn.init.zeros_(projection.bias)
    log.info(f"Projection: {CLIP_DIM} -> {TRANSFORMER_DIM}")

    log.info("Loading transformer...")
    from diffusers import Ideogram4Transformer2DModel
    transformer = Ideogram4Transformer2DModel.from_pretrained(
        WEIGHTS_DIR + "/transformer",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    log.info("Transformer loaded.")

    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        WEIGHTS_DIR + "/scheduler", local_files_only=True)

    log.info("Applying LoRA...")
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()

    dataset = CachedDataset(LATENTS_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW([
        {"params": filter(lambda p: p.requires_grad, transformer.parameters()),
         "lr": LEARNING_RATE},
        {"params": projection.parameters(), "lr": PROJ_LR},
    ])

    global_step = 0
    resume_path = find_latest_checkpoint(OUTPUT_DIR)
    if resume_path:
        log.info(f"Resuming from {resume_path}")
        try:
            optimizer.load_state_dict(
                torch.load(os.path.join(resume_path, "optimizer.pt"), map_location="cpu"))
            projection.load_state_dict(
                torch.load(os.path.join(resume_path, "projection.pt"), map_location="cpu"))
            global_step = int(Path(resume_path).name.split("-")[1])
            log.info(f"Resumed at step {global_step}")
        except Exception as e:
            log.warning(f"Could not fully resume: {e}")

    transformer.train()
    projection.train()
    log.info(f"Training {len(dataset)} items. Ctrl+C to stop and save.")

    total_loss = 0.0
    step_times = []

    try:
        for epoch in range(9999):
            log.info(f"--- Epoch {epoch + 1} ---")
            for batch in dataloader:
                t0 = time.time()
                latents = batch["latent"]
                texts   = batch["text"]

                # CLIP encoding
                with torch.no_grad():
                    clip_inputs = clip_tokenizer(
                        texts, return_tensors="pt",
                        padding=True, truncation=True, max_length=77)
                    clip_emb = clip_encoder(**clip_inputs).last_hidden_state

                enc_hidden = projection(clip_emb)  # [B, 77, 53248]

                # Flow matching noise schedule
                noise = torch.randn_like(latents)
                B = latents.shape[0]
                u = torch.rand(B)
                t_idx = (u * scheduler.config.num_train_timesteps).long().clamp(
                    0, scheduler.config.num_train_timesteps - 1)
                sigmas = scheduler.sigmas.to(latents.device)
                sigma  = sigmas[t_idx].view(-1, 1, 1, 1)
                noisy  = (1.0 - sigma) * latents + sigma * noise

                # Build position/segment/indicator tensors
                seq_txt   = enc_hidden.shape[1]           # 77
                seq_img   = noisy.shape[2] * noisy.shape[3]
                total_seq = seq_img + seq_txt

                position_ids = torch.arange(total_seq).unsqueeze(0).expand(B, -1)
                segment_ids  = torch.cat([
                    torch.zeros(B, seq_img, dtype=torch.long),
                    torch.ones(B,  seq_txt, dtype=torch.long)
                ], dim=1)
                indicator = segment_ids.clone()

                pred = transformer(
                    noisy,
                    timestep=t_idx,
                    encoder_hidden_states=enc_hidden,
                    position_ids=position_ids,
                    segment_ids=segment_ids,
                    indicator=indicator,
                ).sample

                loss = nn.functional.mse_loss(pred.float(), noise.float())

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(transformer.parameters()) + list(projection.parameters()), 1.0)
                optimizer.step()

                global_step += 1
                total_loss  += loss.item()
                step_times.append(time.time() - t0)

                if global_step % LOG_EVERY == 0:
                    avg_loss = total_loss / LOG_EVERY
                    avg_t    = sum(step_times[-LOG_EVERY:]) / min(len(step_times), LOG_EVERY)
                    rem      = (len(dataset) - global_step % len(dataset)) * avg_t
                    log.info(
                        f"Step {global_step} | loss={avg_loss:.4f} | "
                        f"{avg_t:.1f}s/step | ~{rem/3600:.1f}h left this epoch"
                    )
                    total_loss = 0.0

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    os.makedirs(ckpt, exist_ok=True)
                    transformer.save_pretrained(ckpt)
                    torch.save(projection.state_dict(), os.path.join(ckpt, "projection.pt"))
                    torch.save(optimizer.state_dict(), os.path.join(ckpt, "optimizer.pt"))
                    log.info(f"Checkpoint saved: {ckpt}")

    except KeyboardInterrupt:
        log.info("Interrupted -- saving...")

    final = os.path.join(OUTPUT_DIR, f"lora_final_step{global_step}")
    os.makedirs(final, exist_ok=True)
    transformer.save_pretrained(final)
    torch.save(projection.state_dict(), os.path.join(final, "projection.pt"))
    log.info(f"Saved: {final}")
    log.info("Done.")


if __name__ == "__main__":
    main()