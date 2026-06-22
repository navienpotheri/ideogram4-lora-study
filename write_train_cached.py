script = '''"""
Phase 2: Train LoRA on cached latents and embeddings
Only the transformer is in memory — VAE and text encoder not needed
"""

import os, time, logging
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model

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
CACHE_DIR      = "C:/ideogram4/cache"
OUTPUT_DIR     = "C:/ideogram4/lora_output"
LATENTS_DIR    = os.path.join(CACHE_DIR, "latents")
EMBEDDINGS_DIR = os.path.join(CACHE_DIR, "embeddings")

LORA_RANK     = 4
LORA_ALPHA    = 8
LORA_DROPOUT  = 0.05
LEARNING_RATE = 1e-4
BATCH_SIZE    = 1
SAVE_EVERY    = 500
LOG_EVERY     = 50
DTYPE         = torch.float32

os.makedirs(OUTPUT_DIR, exist_ok=True)


class CachedDataset(Dataset):
    def __init__(self, latents_dir, embeddings_dir):
        self.latents_dir = Path(latents_dir)
        self.embeddings_dir = Path(embeddings_dir)
        # Only include items that have both latent and embedding
        lat_stems = {p.stem for p in self.latents_dir.glob("*.pt")}
        emb_stems = {p.stem for p in self.embeddings_dir.glob("*.pt")}
        self.stems = sorted(lat_stems & emb_stems)
        log.info(f"Cached dataset: {len(self.stems)} items")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        latent = torch.load(
            self.latents_dir / f"{stem}.pt", map_location="cpu", weights_only=True)
        embedding = torch.load(
            self.embeddings_dir / f"{stem}.pt", map_location="cpu", weights_only=True)
        return {
            "latent": latent.float(),
            "embedding": embedding.float(),
        }


def find_latest_checkpoint(output_dir):
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def main():
    log.info("=" * 60)
    log.info(f"Ideogram 4 LoRA Training (cached) -- {datetime.now()}")
    log.info("=" * 60)

    # Check cache exists
    lat_count = len(list(Path(LATENTS_DIR).glob("*.pt")))
    emb_count = len(list(Path(EMBEDDINGS_DIR).glob("*.pt")))
    log.info(f"Cache: {lat_count} latents, {emb_count} embeddings")
    if lat_count == 0:
        log.error("No cached latents found. Run preprocess.py first.")
        return

    # Load only the transformer
    log.info("Loading transformer...")
    from diffusers import Ideogram4Transformer2DModel
    transformer = Ideogram4Transformer2DModel.from_pretrained(
        WEIGHTS_DIR + "/transformer",
        torch_dtype=DTYPE,
        local_files_only=True,
    )
    log.info("Transformer loaded.")

    # Load scheduler for timesteps
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        WEIGHTS_DIR + "/scheduler", local_files_only=True)

    # Apply LoRA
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

    dataset = CachedDataset(LATENTS_DIR, EMBEDDINGS_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, transformer.parameters()),
        lr=LEARNING_RATE,
    )

    global_step = 0
    resume_path = find_latest_checkpoint(OUTPUT_DIR)
    if resume_path:
        log.info(f"Resuming from {resume_path}")
        try:
            optimizer.load_state_dict(
                torch.load(os.path.join(resume_path, "optimizer.pt"), map_location="cpu"))
            global_step = int(Path(resume_path).name.split("-")[1])
            log.info(f"Resumed at step {global_step}")
        except Exception as e:
            log.warning(f"Could not load optimizer: {e}")

    transformer.train()
    log.info(f"Training {len(dataset)} cached samples. Ctrl+C to stop and save.")

    total_loss = 0.0
    step_times = []

    try:
        for epoch in range(9999):
            log.info(f"--- Epoch {epoch + 1} ---")
            for batch in dataloader:
                t0 = time.time()

                latents = batch["latent"]
                enc_hidden = batch["embedding"]

                noise = torch.randn_like(latents)
                B = latents.shape[0]
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (B,), dtype=torch.long)
                noisy = scheduler.add_noise(latents, noise, timesteps)

                pred = transformer(
                    noisy,
                    timestep=timesteps,
                    encoder_hidden_states=enc_hidden,
                ).sample

                loss = torch.nn.functional.mse_loss(pred.float(), noise.float())

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)
                optimizer.step()

                global_step += 1
                total_loss += loss.item()
                step_times.append(time.time() - t0)

                if global_step % LOG_EVERY == 0:
                    avg_loss = total_loss / LOG_EVERY
                    avg_t = sum(step_times[-LOG_EVERY:]) / min(len(step_times), LOG_EVERY)
                    rem = (len(dataset) - global_step % len(dataset)) * avg_t
                    log.info(
                        f"Step {global_step} | loss={avg_loss:.4f} | "
                        f"{avg_t:.1f}s/step | ~{rem/3600:.1f}h left this epoch"
                    )
                    total_loss = 0.0

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    os.makedirs(ckpt, exist_ok=True)
                    transformer.save_pretrained(ckpt)
                    torch.save(optimizer.state_dict(),
                               os.path.join(ckpt, "optimizer.pt"))
                    log.info(f"Checkpoint saved: {ckpt}")

    except KeyboardInterrupt:
        log.info("Interrupted -- saving...")

    final = os.path.join(OUTPUT_DIR, f"lora_final_step{global_step}")
    os.makedirs(final, exist_ok=True)
    transformer.save_pretrained(final)
    log.info(f"Saved: {final}")
    log.info("Done.")


if __name__ == "__main__":
    main()
'''

with open("C:/ideogram4/train_cached.py", "w", encoding="utf-8") as f:
    f.write(script)
print("Written: C:/ideogram4/train_cached.py")
print("Lines:", len(script.splitlines()))
