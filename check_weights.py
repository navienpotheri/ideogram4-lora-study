import safetensors.torch as st

f = r"C:\ideogram4\weights_fp8\transformer\diffusion_pytorch_model.safetensors"
print("Loading safetensors...")
t = st.load_file(f)

print(f"\nTotal keys: {len(t)}")
print("\nFirst 20 keys with dtype and shape:")
for k in list(t.keys())[:20]:
    print(f"  {k}: {t[k].dtype} {t[k].shape}")

print("\nDtype summary:")
from collections import Counter
dtypes = Counter(str(v.dtype) for v in t.values())
for dtype, count in dtypes.items():
    print(f"  {dtype}: {count} tensors")

print("\nAttention weight sample:")
attn_keys = [k for k in t.keys() if 'attention' in k and 'weight' in k][:5]
for k in attn_keys:
    print(f"  {k}: {t[k].dtype} {t[k].shape}")
