"""
Isolated bf16 vs fp32 CPU matmul benchmark.
Run this in a SEPARATE terminal from train_clip.py -- it doesn't touch the model,
dataset, or checkpoints. Pure synthetic tensors, safe to run alongside training
(though for cleanest timing, run it when training isn't mid-step, since they'll
compete for CPU cores otherwise).

Goal: confirm whether bf16 matmul is genuinely slow on this CPU (likely missing
AVX512_BF16 / falling back to an unoptimized kernel), independent of anything in
the Ideogram4 architecture, dequant logic, or PEFT/LoRA wrapping.
"""

import time
import torch
import torch.nn as nn

NUM_THREADS = 16
torch.set_num_threads(NUM_THREADS)

print("=" * 60)
print(f"torch version: {torch.__version__}")
print(f"threads set:   {NUM_THREADS}")
print("=" * 60)
print(torch.__config__.show())
print("=" * 60)

# Shapes matching the real model:
#   attention.qkv.weight (fused)         -> [13824, 4608]
#   attention.to_q/to_k/to_v (split)     -> [4608, 4608] each
#   typical sequence: 333 tokens (256 image patches + 77 text), batch=1
B, SEQ, HIDDEN = 1, 333, 4608
QKV_OUT = HIDDEN * 3

configs = [
    ("to_q-style [4608x4608]",      HIDDEN, HIDDEN),
    ("fused qkv-style [13824x4608]", QKV_OUT, HIDDEN),
]

N_WARMUP = 2
N_TRIALS = 5


def bench_forward_backward(dtype, out_dim, in_dim):
    layer = nn.Linear(in_dim, out_dim, bias=False).to(dtype)
    x = torch.randn(B, SEQ, in_dim, dtype=dtype, requires_grad=True)

    times = []
    for i in range(N_WARMUP + N_TRIALS):
        t0 = time.time()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.zero_grad()
        x.grad = None
        dt = time.time() - t0
        if i >= N_WARMUP:
            times.append(dt)
    return sum(times) / len(times)


for label, out_dim, in_dim in configs:
    print(f"\n--- {label} ---")
    t_fp32 = bench_forward_backward(torch.float32, out_dim, in_dim)
    print(f"  fp32: {t_fp32*1000:.2f} ms/iter (fwd+bwd)")
    try:
        t_bf16 = bench_forward_backward(torch.bfloat16, out_dim, in_dim)
        print(f"  bf16: {t_bf16*1000:.2f} ms/iter (fwd+bwd)")
        ratio = t_bf16 / t_fp32
        if ratio > 1.5:
            print(f"  -> bf16 is {ratio:.1f}x SLOWER than fp32 (confirms the problem)")
        elif ratio < 0.7:
            print(f"  -> bf16 is {1/ratio:.1f}x FASTER than fp32 (unexpected given training result)")
        else:
            print(f"  -> roughly comparable ({ratio:.2f}x)")
    except Exception as e:
        print(f"  bf16: FAILED with error: {e}")

print("\n" + "=" * 60)
print("Done. If bf16 shows as several times slower above, that's a CPU/kernel")
print("limitation (likely missing AVX512_BF16 support on this chip), not a bug")
print("in the training script -- confirms fp32 is the right choice here.")
