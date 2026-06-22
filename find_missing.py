import torch
import safetensors.torch as st
from diffusers import Ideogram4Transformer2DModel

print("Loading transformer...")
t = Ideogram4Transformer2DModel.from_pretrained(
    r"C:\ideogram4\weights_fp8\transformer",
    torch_dtype=torch.float32
)

print("Loading safetensors...")
raw = st.load_file(r"C:\ideogram4\weights_fp8\transformer\diffusion_pytorch_model.safetensors")
available = set(raw.keys())

print("\nMeta params NOT in safetensors:")
missing = []
for name, param in t.named_parameters():
    if param.is_meta and name not in available:
        missing.append((name, param.shape))

print(f"Count: {len(missing)}")
for n, s in missing[:30]:
    print(f"  {n}: {s}")

print("\nName patterns of missing:")
from collections import Counter
patterns = Counter()
for n, s in missing:
    parts = n.split('.')
    patterns[parts[-1]] += 1
for p, c in patterns.most_common():
    print(f"  .{p}: {c}")
