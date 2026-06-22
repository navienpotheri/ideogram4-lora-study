import os, time, logging, shutil, gc
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer
import safetensors.torch as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("C:/ideogram4/training.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

WEIGHTS_DIR     = "C:/ideogram4/weights_fp8"
LATENTS_DIR     = "C:/ideogram4/cache/latents"
OUTPUT_DIR      = "C:/ideogram4/lora_output"
LORA_RANK       = 2
LORA_ALPHA      = 4
LORA_DROPOUT    = 0.05
LEARNING_RATE   = 1e-4
PROJ_LR         = 1e-5
BATCH_SIZE      = 1
SAVE_EVERY       = 10
KEEP_LAST_N      = 3   # delete older checkpoint-* folders so frequent saves don't fill the disk
LOG_EVERY       = 50
CLIP_DIM        = 768
TRANSFORMER_DIM = 53248
PATCH_SIZE      = 2
PATCH_DIM       = 128
LLM_SEQ_LEN     = 77
LLM_TOKEN_INDICATOR   = 1
IMAGE_TOKEN_INDICATOR = 0
BASE_DTYPE = torch.float32  # REVERTED from bfloat16: measured ~0 progress in 86 min
                             # (vs ~190s/step baseline under fp32) -- bf16 on this CPU
                             # appears to lose thread parallelism or hit slow fallback
                             # matmul kernels. Memory savings weren't worth the cost.
os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.set_num_threads(16)


def dequantize_and_inject(model, weights_dir):
    log.info("Dequantizing FP8 weights...")
    path = os.path.join(weights_dir, "transformer", "diffusion_pytorch_model.safetensors")
    raw = st.load_file(path)

    fp8_keys   = {k: v for k, v in raw.items() if v.dtype == torch.float8_e4m3fn}
    scale_keys = {k: v for k, v in raw.items() if k.endswith("_scale")}
    bf16_keys  = {k: v for k, v in raw.items() if v.dtype == torch.bfloat16}

    def dequant(k, w):
        scale_k = k + "_scale"
        if scale_k in scale_keys:
            scale = scale_keys[scale_k].float()
            w_f32 = w.to(torch.float32)
            if scale.dim() == 1 and w_f32.dim() == 2:
                scale = scale.view(-1, 1)
            return w_f32 * scale
        return w.to(torch.float32)

    # Build remapped weight dict. Dequant math (scale multiply) runs in fp32 for
    # accuracy; the result is cast to BASE_DTYPE only at the point of storage, so
    # the frozen backbone occupies ~half the memory without losing precision in
    # the dequantization arithmetic itself.
    weights = {}
    for k, w in fp8_keys.items():
        w_f32 = dequant(k, w)
        if k.endswith("attention.qkv.weight"):
            prefix = k[:-len("attention.qkv.weight")]
            head = w_f32.shape[0] // 3
            weights[prefix + "attention.to_q.weight"] = w_f32[:head].to(BASE_DTYPE)
            weights[prefix + "attention.to_k.weight"] = w_f32[head:2*head].to(BASE_DTYPE)
            weights[prefix + "attention.to_v.weight"] = w_f32[2*head:].to(BASE_DTYPE)
        elif k.endswith("attention.o.weight"):
            prefix = k[:-len("attention.o.weight")]
            weights[prefix + "attention.to_out.0.weight"] = w_f32.to(BASE_DTYPE)
        else:
            weights[k] = w_f32.to(BASE_DTYPE)
    for k, w in bf16_keys.items():
        weights[k] = w.to(BASE_DTYPE)  # already bf16 source; no round-trip upcast needed

    # Directly replace parameters in module tree (avoids load_state_dict meta issue)
    injected = 0
    still_meta = []
    for module_name, module in model.named_modules():
        for param_name, param in list(module._parameters.items()):
            if param is None:
                continue
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if full_name in weights:
                new_data = weights[full_name]
                module._parameters[param_name] = nn.Parameter(
                    new_data, requires_grad=param.requires_grad)
                injected += 1
            elif param.is_meta:
                # Initialize remaining meta params with small random values
                module._parameters[param_name] = nn.Parameter(
                    (torch.randn(param.shape, dtype=torch.float32) * 0.02).to(BASE_DTYPE),
                    requires_grad=param.requires_grad)
                still_meta.append(full_name)

        for buf_name, buf in list(module._buffers.items()):
            if buf is not None and buf.is_meta:
                full_name = f"{module_name}.{buf_name}" if module_name else buf_name
                if full_name in weights:
                    module._buffers[buf_name] = weights[full_name]
                else:
                    module._buffers[buf_name] = torch.zeros(buf.shape, dtype=torch.float32)

    log.info(f"  Injected: {injected}, random-init fallback: {len(still_meta)}")
    # Free transient buffers explicitly -- raw/fp8_keys/scale_keys/bf16_keys held the
    # original ~9-10GB FP8 safetensors data, and weights dict tensors are now the SAME
    # objects as the model's parameters (not copies), so dropping the dict reference
    # only frees the bookkeeping dict itself, not the underlying tensors still in use.
    del raw, fp8_keys, scale_keys, bf16_keys, weights
    gc.collect()
    return model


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


class CachedDataset(Dataset):
    def __init__(self, latents_dir):
        self.files = sorted(Path(latents_dir).glob("*.pt"))
        log.info(f"Dataset: {len(self.files)} cached items")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        d = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        lat = d["latent"].float()
        if lat.dim() == 4 and lat.shape[0] == 1:
            lat = lat.squeeze(0)
        return {"latent": lat, "text": d["text"]}


def find_latest_checkpoint(output_dir):
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def prune_old_checkpoints(output_dir, keep_last_n):
    """Delete checkpoint-* folders beyond the most recent N. Saving every 10 steps
    is cheap in time but each checkpoint is ~500MB (mostly the projection layer's
    optimizer state), so without this a multi-day run would silently consume
    tens of GB. lora_final_step* folders (saved on Ctrl+C/exit) are left alone."""
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                    key=lambda p: int(p.name.split("-")[1]))
    if len(ckpts) <= keep_last_n:
        return
    for old in ckpts[:-keep_last_n]:
        try:
            shutil.rmtree(old)
            log.info(f"  Pruned old checkpoint: {old.name}")
        except Exception as e:
            log.warning(f"  Could not prune {old.name}: {e}")


def main():
    log.info("=" * 60)
    log.info(f"Ideogram 4 LoRA + CLIP Training -- {datetime.now()}")
    log.info("=" * 60)

    n = len(list(Path(LATENTS_DIR).glob("*.pt")))
    if n == 0:
        log.error("No cached latents.")
        return
    log.info(f"Cached latents: {n}")

    log.info("Loading CLIP...")
    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip_enc = CLIPTextModel.from_pretrained(
        "openai/clip-vit-large-patch14", torch_dtype=torch.float32)
    clip_enc.eval()
    clip_enc.requires_grad_(False)
    log.info("CLIP loaded.")

    proj = nn.Linear(CLIP_DIM, TRANSFORMER_DIM, bias=True)
    nn.init.normal_(proj.weight, std=0.002)
    nn.init.zeros_(proj.bias)

    log.info("Loading transformer...")
    from diffusers import Ideogram4Transformer2DModel
    transformer = Ideogram4Transformer2DModel.from_pretrained(
        WEIGHTS_DIR + "/transformer",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    transformer = dequantize_and_inject(transformer, WEIGHTS_DIR)
    log.info("Transformer ready.")
    backbone_gb = "~34.6GB" if BASE_DTYPE == torch.float32 else "~17.3GB"
    log.info(f"  Frozen backbone dtype: {BASE_DTYPE} ({backbone_gb}) | "
             f"trainable LoRA/projection dtype: float32 (~169MB)")

    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        WEIGHTS_DIR + "/scheduler", local_files_only=True)

    log.info("Applying LoRA...")
    lora_cfg = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=["to_q", "to_v"],
        lora_dropout=LORA_DROPOUT, bias="none",
    )

    resume = find_latest_checkpoint(OUTPUT_DIR)
    if resume:
        # BUGFIX: previously this resumed only optimizer.pt and projection.pt while
        # wrapping the base transformer fresh via get_peft_model() — meaning the
        # actual trained LoRA deltas were silently discarded and replaced with new
        # random init, even though the step counter kept incrementing as if training
        # had continued. PeftModel.from_pretrained loads the real adapter weights.
        log.info(f"Resuming LoRA adapter weights from {resume}")
        from peft import PeftModel
        transformer = PeftModel.from_pretrained(transformer, resume, is_trainable=True)
    else:
        transformer = get_peft_model(transformer, lora_cfg)
    transformer.print_trainable_parameters()

    # PEFT may create LoRA A/B matrices matching the bf16 base layer's dtype.
    # Force trainable params back to fp32 -- the backbone is bf16 for memory,
    # but gradient accumulation and Adam's moment buffers want fp32 precision.
    n_recast = 0
    for name, param in transformer.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
            n_recast += 1
    if n_recast:
        log.info(f"  Recast {n_recast} trainable parameter tensors to float32")

    dataset    = CachedDataset(LATENTS_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW([
        {"params": filter(lambda p: p.requires_grad, transformer.parameters()),
         "lr": LEARNING_RATE},
        {"params": proj.parameters(), "lr": PROJ_LR},
    ])

    global_step = 0
    if resume:
        log.info(f"Restoring optimizer + projection state from {resume}")
        try:
            optimizer.load_state_dict(
                torch.load(os.path.join(resume, "optimizer.pt"), map_location="cpu"))
            proj.load_state_dict(
                torch.load(os.path.join(resume, "projection.pt"), map_location="cpu"))
            global_step = int(Path(resume).name.split("-")[1])
            log.info(f"Resumed at step {global_step}")
        except Exception as e:
            log.warning(f"Could not fully resume optimizer/projection state: {e}")

    transformer.train()
    proj.train()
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
                B, C, H, W = latents.shape

                with torch.no_grad():
                    ci  = clip_tok(texts, return_tensors="pt",
                                   padding=True, truncation=True, max_length=77)
                    ce  = clip_enc(**ci).last_hidden_state
                enc_txt = proj(ce)

                noise = torch.randn_like(latents)
                u     = torch.rand(B)
                t_idx = (u * scheduler.config.num_train_timesteps).long().clamp(
                    0, scheduler.config.num_train_timesteps - 1)
                sigma = scheduler.sigmas.to(latents.device)[t_idx].view(-1, 1, 1, 1)
                noisy = (1.0 - sigma) * latents + sigma * noise

                img_tok = patchify(noisy, PATCH_SIZE)
                si      = img_tok.shape[1]
                st_len  = enc_txt.shape[1]
                grid_h  = H // PATCH_SIZE
                grid_w  = W // PATCH_SIZE

                hs_txt = torch.zeros(B, st_len, PATCH_DIM)
                hs     = torch.cat([img_tok, hs_txt], dim=1)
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

                pred = transformer(
                    hs, timestep=t_idx.float(),
                    encoder_hidden_states=enc_seq,
                    position_ids=pos_ids,
                    segment_ids=seg_ids,
                    indicator=ind,
                ).sample

                pred_img = pred[:, :si, :]
                pred_4d  = unpatchify(pred_img, PATCH_SIZE, H=H, W=W, C=C)
                loss     = nn.functional.mse_loss(pred_4d.float(), noise.float())

                if torch.isnan(loss) or torch.isinf(loss):
                    log.warning(f"NaN/Inf at step {global_step}, skipping")
                    optimizer.zero_grad()
                    continue

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(transformer.parameters()) + list(proj.parameters()), 1.0)
                optimizer.step()

                global_step += 1
                total_loss  += loss.item()
                step_times.append(time.time() - t0)

                if global_step % LOG_EVERY == 0:
                    al  = total_loss / LOG_EVERY
                    at  = sum(step_times[-LOG_EVERY:]) / min(len(step_times), LOG_EVERY)
                    rem = (len(dataset) - global_step % len(dataset)) * at
                    log.info(f"Step {global_step} | loss={al:.4f} | {at:.1f}s/step | ~{rem/3600:.1f}h left this epoch")
                    total_loss = 0.0

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    os.makedirs(ckpt, exist_ok=True)
                    transformer.save_pretrained(ckpt)
                    torch.save(proj.state_dict(), os.path.join(ckpt, "projection.pt"))
                    torch.save(optimizer.state_dict(), os.path.join(ckpt, "optimizer.pt"))
                    log.info(f"Checkpoint saved: {ckpt}")
                    prune_old_checkpoints(OUTPUT_DIR, KEEP_LAST_N)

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
