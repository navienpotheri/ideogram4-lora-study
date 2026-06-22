# 🎨 Ideogram 4 Supervised LoRA Fine-Tuning Study

A research and training suite for parameter-efficient fine-tuning (LoRA) of the open-weight **Ideogram 4** text-to-image model. 

The primary goal of this project is to perform supervised fine-tuning against a custom multimodal dataset (52,419 image-text pairs) to understand empirically how the custom dataset influences the open-source model's weights. This serves as mechanistic interpretability research to guide the design and training of future frontier image generation models.

---

## 🔬 Project Overview & Motivation

Image generation models represent complex manifolds of visual data. By using Low-Rank Adaptation (LoRA), we freeze the base Ideogram 4 weights and inject trainable rank decomposition matrices. This allows us to:
1. **Analyze Weight Influence**: Empirically measure how weight distributions are altered when adapting the base model to the custom dataset.
2. **Mechanistic Interpretability**: Study the internal representation changes and activations inside the diffusion transformer and CLIP text encoders to extract design rules for future frontier model training.
3. **Optimize CPU Training Pipelines**: Pre-calculate text and image latents to run efficient local CPU fine-tuning iterations.

---

## 📂 Core Pipeline & Codebase

The codebase contains the following functional groups:

### 1. Data Preprocessing & Caching
- **[preprocess.py](file:///C:/ideogram4/preprocess.py)**: Speeds up training by pre-calculating VAE latents and CLIP text embeddings for the 52k dataset, saving them to a local `cache/` folder to eliminate on-the-fly CPU processing bottlenecks.
- **[write_preprocess.py](file:///C:/ideogram4/write_preprocess.py)** & **[write_preprocess_vae.py](file:///C:/ideogram4/write_preprocess_vae.py)**: Helper utilities for setting up VAE latent pre-computation loops.

### 2. LoRA Training Engines
- **[train_lora.py](file:///C:/ideogram4/train_lora.py)**: The main PEFT training script targeting the Ideogram 4 diffusion transformer. Designed for overnight CPU runs, logging progress to `training.log`.
- **[train_clip.py](file:///C:/ideogram4/train_clip.py)**: Fine-tunes the CLIP text encoder to align custom text captions with visual tokens.
- **[train_cached.py](file:///C:/ideogram4/train_cached.py)**: Runs training loops using the pre-computed VAE and text latents from the cache directory, maximizing iteration speeds.

### 3. Evaluation & Inference Comparison
- **[inference_compare.py](file:///C:/ideogram4/inference_compare.py)**: Loads the baseline Ideogram 4 pipeline side-by-side with the newly trained LoRA adapter. It runs a test suite of prompts and saves the comparison grids under `inference_output/`.
- **[bf16_bench.py](file:///C:/ideogram4/bf16_bench.py)**: Benchmarks the execution speed and RAM impact of `bfloat16` inference on local CPU.

### 4. Utilities & Diagnostics
- **[check_weights.py](file:///C:/ideogram4/check_weights.py)** & **[check_meta.py](file:///C:/ideogram4/check_meta.py)**: Verification tools to inspect FP8 weights tensor shapes, model layouts, and safetensor metadata.
- **[install_train.py](file:///C:/ideogram4/install_train.py)**: Setup script automating the installation of PEFT, Diffusers, and PyTorch dependencies.

---

## 🛠️ Step-by-Step Training Pipeline

### Step 1: Pre-calculate Latents
Generate cached latents for the 52k dataset to avoid feeding high-resolution images directly to the training loop:
```bash
python preprocess.py
```

### Step 2: Run LoRA Fine-Tuning
Execute the diffusion transformer fine-tuning. Adjust rank and alpha parameters in `train_lora.py` depending on the desired adaptation capacity (defaults: Rank=4, Alpha=8):
```bash
python train_lora.py
```

### Step 3: Run Comparative Inference
Generate side-by-side images using your test prompts to evaluate the style and alignment changes:
```bash
python inference_compare.py
```
Check the output grids in the `inference_output/` directory to inspect visual results.
