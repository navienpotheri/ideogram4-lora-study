"""
Inference comparison: Stock Ideogram 4 vs LoRA-adapted model
Saves two images and their corresponding weight info to C:/ideogram4/inference_output/
"""

import os, torch, json, gc, argparse
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from transformers import CLIPTextModel, CLIPTokenizer
import safetensors.torch as st

try:
    import psutil
    def log_mem(label):
        m = psutil.virtual_memory()
        print(f"  [mem] {label}: {m.used/1e9:.1f}GB used / {m.total/1e9:.1f}GB total "
              f"({m.percent:.1f}%), {m.available/1e9:.1f}GB available")
except ImportError:
    def log_mem(label):
        print(f"  [mem] {label}: (install psutil for memory tracking: pip install psutil)")

WEIGHTS_DIR    = "C:/ideogram4/weights_fp8"
LORA_CKPT      = None   # Set to e.g. "C:/ideogram4/lora_output/checkpoint-500" or lora_final_stepN
PROJ_PATH      = None   # Set to e.g. "C:/ideogram4/lora_output/checkpoint-500/projection.pt"
OUTPUT_DIR     = "C:/ideogram4/inference_output"
PROMPT         = "a photograph"   # intentionally vague to let model prior dominate
STEPS          = 20
SEED           = 42
CLIP_DIM       = 768
TRANSFORMER_DIM = 53248
PATCH_SIZE     = 2
PATCH_DIM      = 128
LLM_SEQ_LEN    = 77
LLM_TOKEN_INDICATOR   = 1
IMAGE_TOKEN_INDICATOR = 0
LATENT_H = 32
LATENT_W = 32
LATENT_C = 32

os.makedirs(OUTPUT_DIR, exist_ok=True)


def dequantize_and_inject(model):
    log_mem("before loading raw safetensors")
    path = os.path.join(WEIGHTS_DIR, "transformer", "diffusion_pytorch_model.safetensors")
    raw = st.load_file(path)
    fp8_keys   = {k: v for k, v in raw.items() if v.dtype == torch.float8_e4m3fn}
    scale_keys = {k: v for k, v in raw.items() if k.endswith("_scale")}
    bf16_keys  = {k: v for k, v in raw.items() if v.dtype == torch.bfloat16}
    log_mem("after loading raw safetensors")

    def dequant(k, w):
        scale_k = k + "_scale"
        if scale_k in scale_keys:
            scale = scale_keys[scale_k].float()
            w_f32 = w.to(torch.float32)
            if scale.dim() == 1 and w_f32.dim() == 2:
                scale = scale.view(-1, 1)
            return w_f32 * scale
        return w.to(torch.float32)

    weights = {}
    for k, w in fp8_keys.items():
        w_f32 = dequant(k, w)
        if k.endswith("attention.qkv.weight"):
            prefix = k[:-len("attention.qkv.weight")]
            head = w_f32.shape[0] // 3
            weights[prefix + "attention.to_q.weight"] = w_f32[:head]
            weights[prefix + "attention.to_k.weight"] = w_f32[head:2*head]
            weights[prefix + "attention.to_v.weight"] = w_f32[2*head:]
        elif k.endswith("attention.o.weight"):
            prefix = k[:-len("attention.o.weight")]
            weights[prefix + "attention.to_out.0.weight"] = w_f32
        else:
            weights[k] = w_f32
    for k, w in bf16_keys.items():
        weights[k] = w.float()

    for module_name, module in model.named_modules():
        for param_name, param in list(module._parameters.items()):
            if param is None:
                continue
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if full_name in weights:
                module._parameters[param_name] = nn.Parameter(
                    weights[full_name], requires_grad=False)
            elif param.is_meta:
                module._parameters[param_name] = nn.Parameter(
                    torch.randn(param.shape, dtype=torch.float32) * 0.02,
                    requires_grad=False)
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None and buf.is_meta:
                full_name = f"{module_name}.{buf_name}" if module_name else buf_name
                module._buffers[buf_name] = weights.get(
                    full_name, torch.zeros(buf.shape, dtype=torch.float32))

    # Free transient buffers explicitly rather than waiting on refcounting/GC timing.
    # raw/fp8_keys/scale_keys/bf16_keys are no longer needed once params are assigned;
    # weights dict tensors are now the SAME objects as the model's parameters (not copies),
    # so dropping the dict reference doesn't free them, only the bookkeeping dict itself.
    del raw, fp8_keys, scale_keys, bf16_keys, weights
    gc.collect()
    log_mem("after dequant + inject + cleanup")
    return model


def patchify(x, p=2):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H//p, p, W//p, p)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H//p)*(W//p), C*p*p)


def unpatchify_latent(x, p=2, H=None, W=None, C=None):
    B = x.shape[0]
    h, w = H//p, W//p
    x = x.reshape(B, h, w, C, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, H, W)


def make_position_ids(B, si, st_len, grid_h, grid_w):
    total   = si + st_len
    seq_pos = torch.arange(total).unsqueeze(0).expand(B, -1)
    h_pos   = torch.zeros(B, total, dtype=torch.long)
    w_pos   = torch.zeros(B, total, dtype=torch.long)
    row_ids = torch.arange(grid_h).repeat_interleave(grid_w).unsqueeze(0).expand(B, -1)
    col_ids = torch.arange(grid_w).repeat(grid_h).unsqueeze(0).expand(B, -1)
    h_pos[:, :si] = row_ids
    w_pos[:, :si] = col_ids
    return torch.stack([seq_pos, h_pos, w_pos], dim=2)


def encode_prompt(prompt, clip_tok, clip_enc, proj=None):
    with torch.no_grad():
        ci  = clip_tok([prompt], return_tensors="pt",
                       padding=True, truncation=True, max_length=77)
        ce  = clip_enc(**ci).last_hidden_state  # [1, 77, 768]
    if proj is not None:
        enc_txt = proj(ce)  # [1, 77, 53248]
    else:
        enc_txt = torch.zeros(1, LLM_SEQ_LEN, TRANSFORMER_DIM)
    return enc_txt


@torch.no_grad()
def run_inference(transformer, enc_txt, scheduler, label):
    print(f"\nRunning inference: {label}")
    torch.manual_seed(SEED)

    B = 1
    # Start from pure noise
    latents = torch.randn(B, LATENT_C, LATENT_H, LATENT_W)

    scheduler.set_timesteps(STEPS)
    timesteps = scheduler.timesteps

    grid_h = LATENT_H // PATCH_SIZE
    grid_w = LATENT_W // PATCH_SIZE

    for i, t in enumerate(timesteps):
        print(f"  Step {i+1}/{STEPS} (t={t:.1f})", end="\r")

        img_tok = patchify(latents, PATCH_SIZE)
        si      = img_tok.shape[1]
        st_len  = enc_txt.shape[1]

        hs_txt  = torch.zeros(B, st_len, PATCH_DIM)
        hs      = torch.cat([img_tok, hs_txt], dim=1)
        enc_img = torch.zeros(B, si, TRANSFORMER_DIM)
        enc_seq = torch.cat([enc_img, enc_txt], dim=1)

        pos_ids = make_position_ids(B, si, st_len, grid_h, grid_w)
        seg_ids = torch.cat([
            torch.zeros(B, si, dtype=torch.long),
            torch.ones(B, st_len, dtype=torch.long),
        ], dim=1)
        ind = torch.cat([
            torch.full((B, si),     IMAGE_TOKEN_INDICATOR, dtype=torch.long),
            torch.full((B, st_len), LLM_TOKEN_INDICATOR,   dtype=torch.long),
        ], dim=1)

        pred_patches = transformer(
            hs,
            timestep=torch.tensor([t], dtype=torch.float32),
            encoder_hidden_states=enc_seq,
            position_ids=pos_ids,
            segment_ids=seg_ids,
            indicator=ind,
        ).sample

        pred_img = pred_patches[:, :si, :]
        pred_4d  = unpatchify_latent(pred_img, PATCH_SIZE, H=LATENT_H, W=LATENT_W, C=LATENT_C)

        latents = scheduler.step(pred_4d, t, latents).prev_sample

        if torch.isnan(latents).any() or torch.isinf(latents).any():
            print(f"\n  WARNING: latent went NaN/Inf at step {i+1}/{STEPS} (t={t:.1f}). "
                  f"max={latents[torch.isfinite(latents)].abs().max().item() if torch.isfinite(latents).any() else 'all non-finite'}")

    print(f"\n  Done. Latent shape: {latents.shape}")
    return latents


def decode_latents(latents):
    from diffusers import AutoencoderKL
    print("Loading VAE for decode...")
    vae = AutoencoderKL.from_pretrained(
        WEIGHTS_DIR + "/vae", torch_dtype=torch.float32, local_files_only=True)
    vae.eval()
    with torch.no_grad():
        # Scale latents
        latents_scaled = latents / vae.config.scaling_factor
        image = vae.decode(latents_scaled).sample
    # Convert to PIL
    image = (image / 2 + 0.5).clamp(0, 1)
    n_nan = torch.isnan(image).sum().item()
    n_inf = torch.isinf(image).sum().item()
    if n_nan or n_inf:
        print(f"  WARNING: decoded image contains {n_nan} NaN and {n_inf} Inf values "
              f"out of {image.numel()} — forward pass was numerically unstable. "
              f"Replacing with 0 so the rest of the image is still visible, but "
              f"this run's output should not be trusted for comparison.")
        image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = image[0].permute(1, 2, 0).numpy()
    image = (image * 255).astype("uint8")
    from PIL import Image
    return Image.fromarray(image)


def load_transformer():
    from diffusers import Ideogram4Transformer2DModel
    t = Ideogram4Transformer2DModel.from_pretrained(
        WEIGHTS_DIR + "/transformer",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    return dequantize_and_inject(t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["both", "stock", "lora"], default="both",
                        help="Run only the stock pass, only the lora pass, or both "
                             "(default 'both' runs them in one process — on a 32GB "
                             "machine with a ~34.6GB FP32 model, prefer running "
                             "--mode stock and --mode lora as two separate commands "
                             "so Windows fully reclaims memory between them).")
    args = parser.parse_args()

    log_mem("startup")

    # Auto-find latest checkpoint if not set
    global LORA_CKPT, PROJ_PATH
    if LORA_CKPT is None:
        ckpts = sorted(Path("C:/ideogram4/lora_output").glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        finals = sorted(Path("C:/ideogram4/lora_output").glob("lora_final_step*"),
                        key=lambda p: int(p.name.replace("lora_final_step", "")))
        # BUGFIX: previously did `all_ckpts = ckpts + finals; LORA_CKPT = all_ckpts[-1]`,
        # which always picked a lora_final_step* folder if one existed, regardless of
        # whether its step count was actually higher than the latest checkpoint-N.
        # Compare true step numbers across both naming patterns instead.
        candidates = []
        for p in ckpts:
            candidates.append((int(p.name.split("-")[1]), p))
        for p in finals:
            candidates.append((int(p.name.replace("lora_final_step", "")), p))
        if candidates:
            best_step, best_path = max(candidates, key=lambda x: x[0])
            LORA_CKPT = str(best_path)
            print(f"Auto-detected checkpoint: {LORA_CKPT} (step {best_step})")
        else:
            print("No checkpoint found. Run training first.")
            return

    proj_candidates = [
        os.path.join(LORA_CKPT, "projection.pt"),
    ]
    for p in proj_candidates:
        if os.path.exists(p):
            PROJ_PATH = p
            break

    print(f"Prompt: '{PROMPT}'")
    print(f"Checkpoint: {LORA_CKPT}")
    print(f"Projection: {PROJ_PATH}")

    # Load shared components
    print("\nLoading CLIP...")
    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip_enc = CLIPTextModel.from_pretrained(
        "openai/clip-vit-large-patch14", torch_dtype=torch.float32)
    clip_enc.eval()

    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        WEIGHTS_DIR + "/scheduler", local_files_only=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── 1. STOCK MODEL ──────────────────────────────────────────────
    if args.mode in ("both", "stock"):
        print("\n" + "="*50)
        print("STOCK IDEOGRAM 4 (no LoRA)")
        print("="*50)
        transformer_stock = load_transformer()
        transformer_stock.eval()
        log_mem("stock transformer loaded")

        enc_stock = encode_prompt(PROMPT, clip_tok, clip_enc, proj=None)
        latents_stock = run_inference(transformer_stock, enc_stock, scheduler, "stock")

        try:
            img_stock = decode_latents(latents_stock)
            stock_img_path = os.path.join(OUTPUT_DIR, f"stock_{ts}.png")
            img_stock.save(stock_img_path)
            print(f"Stock image saved: {stock_img_path}")
        except Exception as e:
            stock_lat_path = os.path.join(OUTPUT_DIR, f"stock_latent_{ts}.pt")
            torch.save(latents_stock, stock_lat_path)
            print(f"VAE decode failed ({e}), raw latent saved: {stock_lat_path}")

        stock_info = {
            "model": "Ideogram4 stock FP8 dequantized",
            "lora": None,
            "prompt": PROMPT,
            "steps": STEPS,
            "seed": SEED,
            "timestamp": ts,
        }
        with open(os.path.join(OUTPUT_DIR, f"stock_info_{ts}.json"), "w") as f:
            json.dump(stock_info, f, indent=2)

        del transformer_stock
        gc.collect()
        log_mem("after deleting stock transformer + gc.collect()")

        if args.mode == "stock":
            print(f"\nStock-only run complete. Now run:\n"
                  f"  python inference_compare.py --mode lora")
            return

    # ── 2. LORA-ADAPTED MODEL ───────────────────────────────────────
    if args.mode in ("both", "lora"):
        print("\n" + "="*50)
        print(f"LORA-ADAPTED MODEL ({Path(LORA_CKPT).name})")
        print("="*50)
        from peft import PeftModel
        transformer_base = load_transformer()
        transformer_lora = PeftModel.from_pretrained(transformer_base, LORA_CKPT)
        transformer_lora.eval()
        log_mem("lora transformer loaded")

        proj = nn.Linear(CLIP_DIM, TRANSFORMER_DIM, bias=True)
        if PROJ_PATH and os.path.exists(PROJ_PATH):
            proj.load_state_dict(torch.load(PROJ_PATH, map_location="cpu"))
            print(f"Projection loaded from {PROJ_PATH}")
        else:
            print("Warning: no projection checkpoint found, using random init")
        proj.eval()

        enc_lora = encode_prompt(PROMPT, clip_tok, clip_enc, proj=proj)
        latents_lora = run_inference(transformer_lora, enc_lora, scheduler, "lora")

        try:
            img_lora = decode_latents(latents_lora)
            lora_img_path = os.path.join(OUTPUT_DIR, f"lora_{ts}.png")
            img_lora.save(lora_img_path)
            print(f"LoRA image saved: {lora_img_path}")
        except Exception as e:
            lora_lat_path = os.path.join(OUTPUT_DIR, f"lora_latent_{ts}.pt")
            torch.save(latents_lora, lora_lat_path)
            print(f"VAE decode failed ({e}), raw latent saved: {lora_lat_path}")

        lora_info = {
            "model": "Ideogram4 + LoRA",
            "lora_checkpoint": LORA_CKPT,
            "projection": PROJ_PATH,
            "prompt": PROMPT,
            "steps": STEPS,
            "seed": SEED,
            "timestamp": ts,
            "lora_rank": 2,
            "lora_targets": ["to_q", "to_v"],
            "training_steps": int(Path(LORA_CKPT).name.replace("checkpoint-", "").replace("lora_final_step", ""))
                if any(x in Path(LORA_CKPT).name for x in ["checkpoint-", "lora_final_step"]) else "unknown",
        }
        with open(os.path.join(OUTPUT_DIR, f"lora_info_{ts}.json"), "w") as f:
            json.dump(lora_info, f, indent=2)

        del transformer_lora, transformer_base
        gc.collect()
        log_mem("after deleting lora transformer + gc.collect()")

        print("\n" + "="*50)
        print(f"Done. Outputs in: {OUTPUT_DIR}")
        if args.mode == "both":
            print(f"  Stock:  stock_{ts}.png  +  stock_info_{ts}.json")
        print(f"  LoRA:   lora_{ts}.png   +  lora_info_{ts}.json")


if __name__ == "__main__":
    main()
