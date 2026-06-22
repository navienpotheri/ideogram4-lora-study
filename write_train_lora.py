import os

script = '''"""
Ideogram 4 LoRA Training Script - CPU overnight run
"""

import os, json, time, logging
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from diffusers import Ideogram4Pipeline
from peft import LoraConfig, get_peft_model

WEIGHTS_DIR   = "C:/ideogram4/weights_bf16"
DATASET_DIR   = "C:/Users/Navie/ideogram_finetune/dataset"
OUTPUT_DIR    = "C:/ideogram4/lora_output"
LOG_FILE      = "C:/ideogram4/training.log"
LORA_RANK     = 4
LORA_ALPHA    = 8
LORA_DROPOUT  = 0.05
LEARNING_RATE = 1e-4
BATCH_SIZE    = 1
SAVE_EVERY    = 500
LOG_EVERY     = 50
IMAGE_SIZE    = 256
DTYPE         = torch.float32

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


class IdeogramDataset(Dataset):
    def __init__(self, dataset_dir, image_size=256):
        self.dataset_dir = Path(dataset_dir)
        with open(self.dataset_dir / "manifest.json", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        log.info(f"Dataset: {len(self.manifest)} items")

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        item = self.manifest[idx]
        img_path = self.dataset_dir / item["image"]
        cap_path = self.dataset_dir / item["caption"]
        try:
            image = Image.open(img_path).convert("RGB")
            image = self.transform(image)
        except Exception:
            image = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        try:
            with open(cap_path, encoding="utf-8") as f:
                text = json.load(f).get("high_level_description", "")
        except Exception:
            text = ""
        return {"pixel_values": image, "text": text}


def find_latest_checkpoint(output_dir):
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def main():
    log.info("=" * 60)
    log.info(f"Ideogram 4 LoRA Training -- {datetime.now()}")
    log.info("=" * 60)

    log.info("Loading pipeline...")
    pipe = Ideogram4Pipeline.from_pretrained(
        WEIGHTS_DIR, torch_dtype=DTYPE, local_files_only=True,
    )
    transformer = pipe.transformer
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    noise_scheduler = pipe.scheduler
    log.info("Pipeline loaded.")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    text_encoder.eval()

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

    dataset = IdeogramDataset(DATASET_DIR, IMAGE_SIZE)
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
            optimizer.load_state_dict(torch.load(
                os.path.join(resume_path, "optimizer.pt"), map_location="cpu"))
            global_step = int(Path(resume_path).name.split("-")[1])
            log.info(f"Resumed at step {global_step}")
        except Exception as e:
            log.warning(f"Could not load optimizer: {e}")

    transformer.train()
    log.info(f"Training {len(dataset)} samples. Ctrl+C to stop and save.")

    total_loss = 0.0
    step_times = []

    try:
        for epoch in range(9999):
            log.info(f"--- Epoch {epoch + 1} ---")
            for batch in dataloader:
                t0 = time.time()
                pv = batch["pixel_values"]

                with torch.no_grad():
                    latents = vae.encode(pv).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                B = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (B,), dtype=torch.long)
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)

                with torch.no_grad():
                    inputs = tokenizer(batch["text"], return_tensors="pt",
                                       padding=True, truncation=True, max_length=256)
                    enc_hidden = text_encoder(**inputs).last_hidden_state

                pred = transformer(noisy, timestep=timesteps,
                                   encoder_hidden_states=enc_hidden).sample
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
                    log.info(f"Step {global_step} | loss={avg_loss:.4f} | "
                             f"{avg_t:.1f}s/step | ~{rem/3600:.1f}h left this epoch")
                    total_loss = 0.0

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    os.makedirs(ckpt, exist_ok=True)
                    transformer.save_pretrained(ckpt)
                    torch.save(optimizer.state_dict(), os.path.join(ckpt, "optimizer.pt"))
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

out = "C:/ideogram4/train_lora.py"
with open(out, "w", encoding="utf-8") as f:
    f.write(script)
print("Written:", out)
print("Lines:", len(script.splitlines()))
