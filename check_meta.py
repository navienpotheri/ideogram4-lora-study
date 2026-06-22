import torch
from diffusers import Ideogram4Transformer2DModel

print("Loading transformer...")
t = Ideogram4Transformer2DModel.from_pretrained(
    r"C:\ideogram4\weights_fp8\transformer",
    torch_dtype=torch.float32
)

meta_params = [(n, p.shape) for n, p in t.named_parameters() if p.is_meta]
real_params = [(n, p.shape) for n, p in t.named_parameters() if not p.is_meta]

print(f"\nTotal parameters: {sum(p.numel() for _, p in t.named_parameters() if not p.is_meta):,}")
print(f"Meta tensors: {len(meta_params)}")
print(f"Real tensors: {len(real_params)}")

if meta_params:
    print("\nFirst 20 meta tensors:")
    for n, s in meta_params[:20]:
        print(f"  {n}: {s}")
    print("\nMeta tensor name patterns:")
    patterns = set()
    for n, s in meta_params:
        parts = n.split('.')
        if len(parts) >= 3:
            patterns.add(parts[-1])
    for p in sorted(patterns):
        print(f"  .{p}")
