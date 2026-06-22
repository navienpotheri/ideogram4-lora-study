"""
Phase 1 (VAE only): Encode images to latents
Fast - no text encoder needed
"""

import os, json, time, logging
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("C:/ideogram4/preprocess.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

WEIGHTS_DIR  = "C:/ideogram4/weights_fp8"
DATASET_DIR  = "C:/Users/Navie/ideogram_finetune/dataset"
LATENTS_DIR  = "C:/ideogram4/cache/latents"
IMAGE_SIZE   = 256
BATCH_SIZE   = 8

os.makedirs(LATENTS_DIR, exist_ok=True)


class ImageDataset(Dataset):
    def __init__(self, dataset_dir, image_size):
        self.dataset_dir = Path(dataset_dir)
        with open(self.dataset_dir / "manifest.json", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        item = self.manifest[idx]
        stem = Path(item["image"]).stem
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
        return {"pixel_values": image, "text": text, "stem": stem}


def main():
    log.info("=" * 60)
    log.info(f"VAE Preprocessing -- {datetime.now()}")
    log.info("=" * 60)

    existing = {p.stem for p in Path(LATENTS_DIR).glob("*.pt")}
    log.info(f"Already cached: {len(existing)} latents")

    log.info("Loading VAE...")
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(
        WEIGHTS_DIR + "/vae", torch_dtype=torch.float32, local_files_only=True)
    vae.eval()
    vae.requires_grad_(False)
    log.info("VAE loaded.")

    dataset = ImageDataset(DATASET_DIR, IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    log.info(f"Dataset: {len(dataset)} items")

    done = 0
    skipped = 0
    t0 = time.time()

    for batch in loader:
        stems = batch["stem"]
        need = [i for i, s in enumerate(stems) if s not in existing]

        if not need:
            skipped += len(stems)
            continue

        pv = batch["pixel_values"][need]
        with torch.no_grad():
            latents = vae.encode(pv).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

        for j, idx in enumerate(need):
            stem = stems[idx]
            # Save latent + caption text together
            torch.save({
                "latent": latents[j].half(),
                "text": batch["text"][idx],
            }, os.path.join(LATENTS_DIR, f"{stem}.pt"))
            existing.add(stem)

        done += len(need)
        skipped += len(stems) - len(need)

        total = done + skipped
        if total % 1000 == 0 or total == len(dataset):
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 1
            rem = (len(dataset) - total) / (rate if rate > 0 else 1) / 3600
            log.info(
                f"[{total}/{len(dataset)}] encoded={done} skipped={skipped} "
                f"| {rate:.1f} img/s | ~{rem:.2f}h remaining"
            )

    log.info(f"Done. Encoded={done}, skipped={skipped}")
    log.info(f"Cache: {LATENTS_DIR}")


if __name__ == "__main__":
    main()
