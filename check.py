import os, torch
from pathlib import Path

# Check latent shape
latents_dir = Path(r"C:\ideogram4\cache\latents")
first = sorted(latents_dir.glob("*.pt"))[0]
d = torch.load(first, map_location="cpu", weights_only=True)
print("latent shape:", d["latent"].shape)

# Check transformer forward source for llm_token_mask
import inspect
from diffusers import Ideogram4Transformer2DModel
t = Ideogram4Transformer2DModel.from_pretrained(
    r"C:\ideogram4\weights_fp8\transformer", torch_dtype=torch.float32)
src = inspect.getsource(t.forward)
for i, line in enumerate(src.split("\n")):
    if "llm_token_mask" in line or "token_mask" in line:
        print(i, line)
