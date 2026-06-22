"""Run this once: python install_train.py — writes train_clip.py to C:/ideogram4/"""
import os

script = r'''
import os, time, logging
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.FileHandler("C:/ideogram4/training.log", encoding="utf-8"), logging.StreamHandler()])
log = logging.getLogger(__name__)

WEIGHTS_DIR = "C:/ideogram4/weights_fp8"
LATENTS_DIR = "C:/ideogram4/cache/latents"
OUTPUT_DIR  = "C:/ideogram4/lora_output"
LORA_RANK = 4
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
LEARNING_RATE = 1e-4
PROJ_LR = 1e-3
BATCH_SIZE = 1
SAVE_EVERY = 500
LOG_EVERY = 50
CLIP_DIM = 768
TRANSFORMER_DIM = 53248
PATCH_SIZE = 2
LLM_SEQ_LEN = 333
LLM_TOKEN_INDICATOR = 1
os.makedirs(OUTPUT_DIR, exist_ok=True)

def patchify(x, p=2):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H//p, p, W//p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H//p)*(W//p), C*p*p)

def unpatchify(x, p=2, H=None, W=None, C=None):
    B = x.shape[0]
    h, w = H//p, W//p
    x = x.reshape(B, h, w, C, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, H, W)

class CachedDataset(Dataset):
    def __init__(self, d):
        self.files = sorted(Path(d).glob("*.pt"))
        log.info(f"Dataset: {len(self.files)} cached items")
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        d = torch.load(self.files[i], map_location="cpu", weights_only=True)
        return {"latent": d["latent"].float(), "text": d["text"]}

def find_latest_checkpoint(d):
    ckpts = sorted(Path(d).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None

def main():
    log.info("="*60)
    log.info(f"Ideogram 4 LoRA + CLIP Training -- {datetime.now()}")
    log.info("="*60)
    n = len(list(Path(LATENTS_DIR).glob("*.pt")))
    if n == 0: log.error("No cached latents."); return
    log.info(f"Cached latents: {n}")

    log.info("Loading CLIP...")
    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip_enc = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32)
    clip_enc.eval(); clip_enc.requires_grad_(False)
    log.info("CLIP loaded.")

    proj = nn.Linear(CLIP_DIM, TRANSFORMER_DIM, bias=True)
    nn.init.normal_(proj.weight, std=0.02); nn.init.zeros_(proj.bias)
    log.info(f"Projection: {CLIP_DIM} -> {TRANSFORMER_DIM}")

    log.info("Loading transformer...")
    from diffusers import Ideogram4Transformer2DModel
    transformer = Ideogram4Transformer2DModel.from_pretrained(WEIGHTS_DIR+"/transformer", torch_dtype=torch.float32, local_files_only=True)
    log.info("Transformer loaded.")

    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(WEIGHTS_DIR+"/scheduler", local_files_only=True)

    log.info("Applying LoRA...")
    transformer = get_peft_model(transformer, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=["to_q","to_k","to_v","to_out.0"], lora_dropout=LORA_DROPOUT, bias="none"))
    transformer.print_trainable_parameters()

    dataset = CachedDataset(LATENTS_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW([
        {"params": filter(lambda p: p.requires_grad, transformer.parameters()), "lr": LEARNING_RATE},
        {"params": proj.parameters(), "lr": PROJ_LR},
    ])

    global_step = 0
    resume = find_latest_checkpoint(OUTPUT_DIR)
    if resume:
        log.info(f"Resuming from {resume}")
        try:
            optimizer.load_state_dict(torch.load(os.path.join(resume, "optimizer.pt"), map_location="cpu"))
            proj.load_state_dict(torch.load(os.path.join(resume, "projection.pt"), map_location="cpu"))
            global_step = int(Path(resume).name.split("-")[1])
            log.info(f"Resumed at step {global_step}")
        except Exception as e:
            log.warning(f"Could not fully resume: {e}")

    transformer.train(); proj.train()
    log.info(f"Training {len(dataset)} items. Ctrl+C to stop and save.")
    total_loss = 0.0; step_times = []

    try:
        for epoch in range(9999):
            log.info(f"--- Epoch {epoch+1} ---")
            for batch in dataloader:
                t0 = time.time()
                latents = batch["latent"]; texts = batch["text"]
                B, C, H, W = latents.shape

                with torch.no_grad():
                    ci = clip_tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
                    ce = clip_enc(**ci).last_hidden_state
                ep = proj(ce)
                pad = LLM_SEQ_LEN - ep.shape[1]
                enc = torch.cat([ep, torch.zeros(B, pad, TRANSFORMER_DIM)], dim=1)

                noise = torch.randn_like(latents)
                u = torch.rand(B)
                t_idx = (u * scheduler.config.num_train_timesteps).long().clamp(0, scheduler.config.num_train_timesteps-1)
                sigma = scheduler.sigmas.to(latents.device)[t_idx].view(-1,1,1,1)
                noisy = (1.0 - sigma) * latents + sigma * noise
                img_tok = patchify(noisy, PATCH_SIZE)

                si = img_tok.shape[1]; st = enc.shape[1]; total = si + st
                pos_ids = torch.arange(total).unsqueeze(0).expand(B, -1)
                seg_ids = torch.cat([torch.zeros(B,si,dtype=torch.long), torch.ones(B,st,dtype=torch.long)], dim=1)
                ind = torch.cat([torch.zeros(B,si,dtype=torch.long), torch.full((B,st),LLM_TOKEN_INDICATOR,dtype=torch.long)], dim=1)

                # Pass full concatenated sequence as encoder_hidden_states
                # image tokens padded to 53248 dim with zeros for the concat
                img_padded = torch.cat([img_tok, torch.zeros(B, si, TRANSFORMER_DIM - img_tok.shape[2])], dim=2)
                full_seq = torch.cat([img_padded, enc], dim=1)

                pred = transformer(
                    img_tok,
                    timestep=t_idx,
                    encoder_hidden_states=full_seq,
                    position_ids=pos_ids,
                    segment_ids=seg_ids,
                    indicator=ind,
                ).sample

                pred_4d = unpatchify(pred, PATCH_SIZE, H=H, W=W, C=C)
                loss = nn.functional.mse_loss(pred_4d.float(), noise.float())

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(transformer.parameters())+list(proj.parameters()), 1.0)
                optimizer.step()

                global_step += 1; total_loss += loss.item(); step_times.append(time.time()-t0)

                if global_step % LOG_EVERY == 0:
                    al = total_loss/LOG_EVERY
                    at = sum(step_times[-LOG_EVERY:])/min(len(step_times),LOG_EVERY)
                    rem = (len(dataset) - global_step%len(dataset))*at
                    log.info(f"Step {global_step} | loss={al:.4f} | {at:.1f}s/step | ~{rem/3600:.1f}h left this epoch")
                    total_loss = 0.0

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    os.makedirs(ckpt, exist_ok=True)
                    transformer.save_pretrained(ckpt)
                    torch.save(proj.state_dict(), os.path.join(ckpt, "projection.pt"))
                    torch.save(optimizer.state_dict(), os.path.join(ckpt, "optimizer.pt"))
                    log.info(f"Checkpoint saved: {ckpt}")

    except KeyboardInterrupt:
        log.info("Interrupted -- saving...")

    final = os.path.join(OUTPUT_DIR, f"lora_final_step{global_step}")
    os.makedirs(final, exist_ok=True)
    transformer.save_pretrained(final)
    torch.save(proj.state_dict(), os.path.join(final, "projection.pt"))
    log.info(f"Saved: {final}")
    log.info("Done.")

if __name__ == "__main__":
    main()
'''

out = r"C:\ideogram4\train_clip.py"
with open(out, "w", encoding="utf-8") as f:
    f.write(script.strip())
print(f"Written: {out}")
print(f"Lines: {len(script.strip().splitlines())}")

# verify syntax
import ast
try:
    ast.parse(script)
    print("Syntax OK")
except SyntaxError as e:
    print(f"Syntax error: {e}")
