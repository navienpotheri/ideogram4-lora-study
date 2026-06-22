src = open("C:/ideogram4/train_clip.py", encoding="utf-8").read()
old = "noisy = scheduler.add_noise(latents, noise, timesteps)"
new = """# Flow matching: interpolate between noise and data
                sigma = scheduler.sigmas[timesteps].view(-1, 1, 1, 1)
                noisy = (1 - sigma) * latents + sigma * noise"""
if old in src:
    src = src.replace(old, new)
    open("C:/ideogram4/train_clip.py", "w", encoding="utf-8").write(src)
    print("Fixed: add_noise -> flow matching interpolation")
else:
    print("NOT FOUND - printing context:")
    i = src.find("add_noise")
    print(repr(src[max(0,i-100):i+100]))
