script = '''"""
Phase 1: Preprocess — encode all images and captions to disk
Uses only VAE + text encoder (not the full transformer)
Output: C:/ideogram4/cache/latents/ and C:/ideogram4/cache/embeddings/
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
CACHE_DIR    = "C:/ideogram4/cache"
IMAGE_SIZE   = 256
BATCH_SIZE   = 1

LATENTS_DIR    = os.path.join(CACHE_DIR, "latents")
EMBEDDINGS_DIR = os.path.join(CACHE_DIR, "embeddings")
os.makedirs(LATENTS_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)


class RawDataset(Dataset):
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
    log.info(f"Preprocessing — {datetime.now()}")
    log.info("=" * 60)

    # Load only VAE and text encoder
    log.info("Loading VAE...")
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(
        WEIGHTS_DIR + "/vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    vae.eval()
    vae.requires_grad_(False)
    log.info("VAE loaded.")

    log.info("Loading text encoder and tokenizer...")
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(
        WEIGHTS_DIR + "/tokenizer", local_files_only=True)
    text_encoder = AutoModel.from_pretrained(
        WEIGHTS_DIR + "/text_encoder",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    text_encoder.eval()
    text_encoder.requires_grad_(False)
    log.info("Text encoder loaded.")

    dataset = RawDataset(DATASET_DIR, IMAGE_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    log.info(f"Dataset: {len(dataset)} items")

    skipped = 0
    processed = 0
    t0 = time.time()

    for i, batch in enumerate(dataloader):
        stem = batch["stem"][0]
        lat_path = os.path.join(LATENTS_DIR, f"{stem}.pt")
        emb_path = os.path.join(EMBEDDINGS_DIR, f"{stem}.pt")

        # Skip if already cached
        if os.path.exists(lat_path) and os.path.exists(emb_path):
            skipped += 1
            if (i + 1) % 500 == 0:
                log.info(f"[{i+1}/{len(dataset)}] skipped {skipped}, processed {processed}")
            continue

        with torch.no_grad():
            # Encode image to latent
            pv = batch["pixel_values"]
            latent = vae.encode(pv).latent_dist.sample()
            latent = latent * vae.config.scaling_factor
            torch.save(latent.squeeze(0).half(), lat_path)

            # Encode text to embedding
            text = batch["text"]
            inputs = tokenizer(
                text, return_tensors="pt",
                padding=True, truncation=True, max_length=256
            )
            emb = text_encoder(**inputs).last_hidden_state
            torch.save(emb.squeeze(0).half(), emb_path)

        processed += 1

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            remaining = (len(dataset) - i - 1) / rate / 3600 if rate > 0 else 0
            log.info(
                f"[{i+1}/{len(dataset)}] processed={processed} skipped={skipped} "
                f"| {rate:.1f} items/s | ~{remaining:.1f}h remaining"
            )

    log.info(f"Done. Processed={processed}, skipped={skipped}")
    log.info(f"Latents: {LATENTS_DIR}")
    log.info(f"Embeddings: {EMBEDDINGS_DIR}")


if __name__ == "__main__":
    main()
'''

with open("C:/ideogram4/preprocess.py", "w", encoding="utf-8") as f:
    f.write(script)
print("Written: C:/ideogram4/preprocess.py")
print("Lines:", len(script.splitlines()))
