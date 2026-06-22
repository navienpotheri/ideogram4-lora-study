"""
Ideogram 4 LoRA Weight Analysis and Mechanistic Interpretability Tool
Calculates Frobenius norms, Singular Value Decomposition (SVD), and effective rank
of LoRA updates to understand how the multimodal dataset influences model weights.
"""

import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

import os
import json
import csv
import argparse
import torch
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Ideogram 4 LoRA weights for mechanistic interpretability.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=r"C:\ideogram4\lora_output\lora_final_step1040",
        help="Path to the LoRA checkpoint directory containing adapter_model.safetensors and adapter_config.json"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"C:\ideogram4",
        help="Path where the report and CSV data will be saved"
    )
    return parser.parse_args()

def ascii_bar(val, max_val, width=30):
    if max_val == 0:
        return ""
    bar_len = int(round((val / max_val) * width))
    return "█" * bar_len + "░" * (width - bar_len)

def main():
    args = parse_args()
    
    checkpoint_dir = args.checkpoint_dir
    output_dir = args.output_dir
    
    safetensors_path = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    config_path = os.path.join(checkpoint_dir, "adapter_config.json")
    
    if not os.path.exists(safetensors_path):
        print(f"Error: Could not find {safetensors_path}")
        return
        
    print("=" * 70)
    print(f"Analyzing LoRA checkpoint: {checkpoint_dir}")
    print("=" * 70)
    
    # 1. Load configuration and determine scale factor
    lora_alpha = 8.0
    r = 4.0
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                lora_alpha = float(cfg.get("lora_alpha", 8.0))
                r = float(cfg.get("r", 4.0))
                print(f"Loaded config: Rank (r) = {r}, Alpha = {lora_alpha}")
        except Exception as e:
            print(f"Warning: Failed to load config, using defaults r={r}, alpha={lora_alpha}. Error: {e}")
    else:
        print(f"Warning: Config file not found, using defaults r={r}, alpha={lora_alpha}")
        
    scale = lora_alpha / r
    print(f"LoRA scaling factor (alpha/r) = {scale:.4f}")
    
    # 2. Load adapter weights using safetensors
    import safetensors.torch as st
    print("Loading weights...")
    weights = st.load_file(safetensors_path)
    
    # Find all unique layers
    keys = list(weights.keys())
    layers = set()
    for k in keys:
        if "layers." in k:
            layer_num = int(k.split("layers.")[1].split(".")[0])
            layers.add(layer_num)
            
    sorted_layers = sorted(list(layers))
    num_layers = len(sorted_layers)
    print(f"Found {num_layers} transformer layers (0 to {sorted_layers[-1]}) with adapter weights.")
    
    # 3. Analyze each layer's weights
    analysis_data = []
    
    for layer in sorted_layers:
        for module in ["to_q", "to_v"]:
            key_a = f"base_model.model.layers.{layer}.attention.{module}.lora_A.weight"
            key_b = f"base_model.model.layers.{layer}.attention.{module}.lora_B.weight"
            
            if key_a in weights and key_b in weights:
                # Load matrices and cast to float64 for high-precision math
                A = weights[key_a].double()
                B = weights[key_b].double()
                
                # A shape is [r, d_in], B shape is [d_out, r]
                # Frobenius norm: ||scale * B A||_F = scale * sqrt(Tr((A A^T) (B^T B)))
                AA_T = A @ A.t()
                BT_B = B.t() @ B
                frob_norm = scale * torch.sqrt(torch.trace(AA_T @ BT_B)).item()
                
                # Singular Value Decomposition of small r x r matrix M = Rb Ra^T
                # to get exact singular values of B A
                qb, rb = torch.linalg.qr(B)
                qa, ra = torch.linalg.qr(A.t())
                M = rb @ ra.t()
                svs = scale * torch.linalg.svdvals(M)
                svs_list = svs.tolist()
                
                # Sort singular values descending
                svs_list = sorted(svs_list, reverse=True)
                
                # Pad singular values to rank length just in case
                int_r = int(r)
                if len(svs_list) < int_r:
                    svs_list += [0.0] * (int_r - len(svs_list))
                svs_list = svs_list[:int_r]
                
                # Calculate participation ratio (effective rank): (sum s_i)^2 / sum (s_i^2)
                sum_sv = sum(svs_list)
                sum_sv_sq = sum(s ** 2 for s in svs_list)
                eff_rank = (sum_sv ** 2) / sum_sv_sq if sum_sv_sq > 0 else 0.0
                
                # Dominant singular value ratio (s1 / sum s_i)
                dominant_ratio = svs_list[0] / sum_sv if sum_sv > 0 else 0.0
                
                analysis_data.append({
                    "layer": layer,
                    "module": module,
                    "frob_norm": frob_norm,
                    "singular_values": svs_list,
                    "effective_rank": eff_rank,
                    "dominant_ratio": dominant_ratio
                })
                
    # 4. Save results to CSV and JSON
    csv_path = os.path.join(output_dir, "lora_weight_analysis.csv")
    json_path = os.path.join(output_dir, "lora_weight_analysis.json")
    
    # Save CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["layer", "module", "frob_norm", "effective_rank", "dominant_ratio"]
        for i in range(int(r)):
            header.append(f"singular_value_{i+1}")
        writer.writerow(header)
        for d in analysis_data:
            row = [d["layer"], d["module"], f"{d['frob_norm']:.6f}", f"{d['effective_rank']:.4f}", f"{d['dominant_ratio']:.4f}"]
            for val in d["singular_values"]:
                row.append(f"{val:.6f}")
            writer.writerow(row)
            
    # Save JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis_data, f, indent=2)
        
    print(f"Raw data saved to:\n  - CSV: {csv_path}\n  - JSON: {json_path}")
    
    # 5. Compute aggregate statistics
    all_norms = [d["frob_norm"] for d in analysis_data]
    max_norm = max(all_norms) if all_norms else 1.0
    avg_norm = sum(all_norms) / len(all_norms) if all_norms else 0.0
    
    q_norms = [d["frob_norm"] for d in analysis_data if d["module"] == "to_q"]
    v_norms = [d["frob_norm"] for d in analysis_data if d["module"] == "to_v"]
    avg_q_norm = sum(q_norms) / len(q_norms) if q_norms else 0.0
    avg_v_norm = sum(v_norms) / len(v_norms) if v_norms else 0.0
    
    # Group by depth
    # Early layers (0 to 10), Mid layers (11 to 22), Late layers (23 to 33)
    early_norms = [d["frob_norm"] for d in analysis_data if d["layer"] <= 10]
    mid_norms = [d["frob_norm"] for d in analysis_data if 10 < d["layer"] <= 22]
    late_norms = [d["frob_norm"] for d in analysis_data if d["layer"] > 22]
    
    avg_early = sum(early_norms) / len(early_norms) if early_norms else 0.0
    avg_mid = sum(mid_norms) / len(mid_norms) if mid_norms else 0.0
    avg_late = sum(late_norms) / len(late_norms) if late_norms else 0.0
    
    # Sort layers by largest norm changes
    sorted_by_change = sorted(analysis_data, key=lambda x: x["frob_norm"], reverse=True)
    top_changed = sorted_by_change[:5]
    least_changed = sorted_by_change[-5:]
    
    # Average effective rank
    avg_eff_rank = sum(d["effective_rank"] for d in analysis_data) / len(analysis_data) if analysis_data else 0.0
    
    # 6. Print Terminal report
    print("\n" + "=" * 70)
    print("                      LORA WEIGHT UPDATE METRICS")
    print("=" * 70)
    print(f"Overall Average Weight Drift (Frobenius Norm): {avg_norm:.4f}")
    print(f"Attention Q-projections Average Drift:        {avg_q_norm:.4f}")
    print(f"Attention V-projections Average Drift:        {avg_v_norm:.4f}")
    print("-" * 70)
    print(f"Early Layers (0-10) Average Drift:            {avg_early:.4f}")
    print(f"Middle Layers (11-22) Average Drift:          {avg_mid:.4f}")
    print(f"Late Layers (23-33) Average Drift:            {avg_late:.4f}")
    print("-" * 70)
    print(f"Average Effective Rank (out of {int(r)}):            {avg_eff_rank:.2f}")
    print("=" * 70)
    
    print("\nFrobenius Norms of Updates by Layer (Average of Q and V):")
    layer_avgs = {}
    for d in analysis_data:
        layer_avgs.setdefault(d["layer"], []).append(d["frob_norm"])
        
    max_layer_avg = 0.0
    for l in sorted_layers:
        layer_avgs[l] = sum(layer_avgs[l]) / len(layer_avgs[l])
        max_layer_avg = max(max_layer_avg, layer_avgs[l])
        
    for l in sorted_layers:
        avg_l = layer_avgs[l]
        bar = ascii_bar(avg_l, max_layer_avg, width=30)
        print(f"Layer {l:2d}: [{bar}] {avg_l:.4f}")
        
    print("\nTop 5 Most Modified Layers/Modules:")
    for i, d in enumerate(top_changed):
        print(f"  {i+1}. Layer {d['layer']:2d} ({d['module']}): norm={d['frob_norm']:.4f}, effective rank={d['effective_rank']:.2f}")
        
    # 7. Write Markdown Report
    report_path = os.path.join(output_dir, "lora_interpretability_report.md")
    
    report_content = f"""# 🔬 Mechanistic Interpretability Report: LoRA Weight Updates
**Project**: Ideogram 4 Supervised Fine-Tuning Study  
**Dataset**: Custom Multimodal Dataset (52,419 image-text pairs)  
**Analyzed Checkpoint**: `{checkpoint_dir}`  
**LoRA Hyperparameters**: Rank (r) = {int(r)}, Alpha = {int(lora_alpha)} (Scaling factor = {scale})

---

## 📊 Summary of Empirical Findings

| Metric Category | Sub-Metric | Value | Interpretation |
| :--- | :--- | :--- | :--- |
| **Overall Weight Drift** | Mean Frobenius Norm | `{avg_norm:.4f}` | Overall adaptation magnitude. |
| **Projection Drift** | Q-Projections Mean | `{avg_q_norm:.4f}` | Shift in query spaces (attention routing). |
| | V-Projections Mean | `{avg_v_norm:.4f}` | Shift in value spaces (semantic feature representation). |
| **Depth Distribution** | Early Layers (0-10) Mean | `{avg_early:.4f}` | Low-level feature/structural adaptation. |
| | Middle Layers (11-22) Mean | `{avg_mid:.4f}` | Layout and semantic relational adaptation. |
| | Late Layers (23-33) Mean | `{avg_late:.4f}` | High-level style, textures, and detail adaptation. |
| **Subspace Complexity** | Average Effective Rank | `{avg_eff_rank:.2f}` / {int(r)} | Dimensional complexity of updates. |

---

## 📈 Layer-by-Layer Update Norms (Drift)

The chart below shows the magnitude of changes (Frobenius norms) across transformer layers. Higher values represent a larger structural shift in the model weights due to the influence of the dataset.

```
Layer     Update Magnitude (Frobenius Norm)
"""
    
    for l in sorted_layers:
        avg_l = layer_avgs[l]
        bar = ascii_bar(avg_l, max_layer_avg, width=40)
        report_content += f"Layer {l:02d}: |{bar}| {avg_l:.4f}\n"
        
    report_content += f"""```

---

## 🔍 Key Insights & Analysis

### 1. Layer Depth & Hierarchy Analysis
- **Early Layers (0-10)**: Average drift of `{avg_early:.4f}`.
- **Middle Layers (11-22)**: Average drift of `{avg_mid:.4f}`.
- **Late Layers (23-33)**: Average drift of `{avg_late:.4f}`.

*Insight*: 
"""
    
    if avg_early > avg_late * 1.1:
        report_content += f"The **early layers** experienced the most significant weight updates. This indicates that your custom dataset contains unique structural primitives, basic shapes, or low-level color distributions that differ significantly from the base model's pretraining data, forcing the model to re-learn early feature-extraction behaviors."
    elif avg_late > avg_early * 1.1:
        report_content += f"The **late layers** experienced the most significant weight updates. This indicates that the base model's structural and spatial understanding was already adequate, and the dataset's influence was primarily absorbed by late layers to adapt high-frequency textures, styling details, and complex aesthetic finishes specific to your dataset."
    else:
        report_content += f"The weight updates were **relatively uniform** across the early, middle, and late layers. This indicates a balanced adaptation where the dataset has influenced both the spatial layout/structure (early/mid) and the stylistic details/texture (mid/late) of the generated images."

    report_content += f"""

### 2. Query (`to_q`) vs. Value (`to_v`) Attention Projections
- **Query Projections (`to_q`)**: Average drift of `{avg_q_norm:.4f}`.
- **Value Projections (`to_v`)**: Average drift of `{avg_v_norm:.4f}`.

*Insight*: 
"""

    if avg_q_norm > avg_v_norm * 1.1:
        report_content += f"**Queries (`to_q`)** changed significantly more than **Values (`to_v`)**. This implies that the model did not need to construct new semantic feature representations, but rather learned to *re-route* existing pre-trained features (attention routing) to align with the prompts and visual distributions of your dataset."
    elif avg_v_norm > avg_q_norm * 1.1:
        report_content += f"**Values (`to_v`)** changed significantly more than **Queries (`to_q`)**. This means the model's dataset influence was centered on learning *new visual and semantic concepts* (updating the values mapping) rather than changing the attention routing mechanisms."
    else:
        report_content += f"The updates to **Queries** and **Values** were comparable, indicating that learning new concept representation and adjusting attention layouts were equally important during the adaptation process."

    report_content += f"""

### 3. Dimensionality of Adaptation (Effective Rank Analysis)
- **Mean Effective Rank**: `{avg_eff_rank:.2f}` (out of a max possible `{int(r)}`).
- A lower effective rank indicates that the updates are highly structured and lie mostly within a 1D line in the 2D subspace, which means rank 2 was more than sufficient.
- A higher effective rank (near `{int(r)}`) indicates that the model is fully utilizing all dimensions of the LoRA matrices to represent independent components of change.

*Top 3 Layers with Lowest Effective Rank (Highly Concentrated Updates)*:
"""
    
    sorted_by_low_rank = sorted(analysis_data, key=lambda x: x["effective_rank"])
    for i in range(min(3, len(sorted_by_low_rank))):
        d = sorted_by_low_rank[i]
        report_content += f"- Layer {d['layer']:2d} ({d['module']}): rank={d['effective_rank']:.2f}, S=[{', '.join(f'{s:.3f}' for s in d['singular_values'])}]\n"
        
    report_content += f"""
*Top 3 Layers with Highest Effective Rank (High Dimensionality Updates)*:
"""
    
    sorted_by_high_rank = sorted(analysis_data, key=lambda x: x["effective_rank"], reverse=True)
    for i in range(min(3, len(sorted_by_high_rank))):
        d = sorted_by_high_rank[i]
        report_content += f"- Layer {d['layer']:2d} ({d['module']}): rank={d['effective_rank']:.2f}, S=[{', '.join(f'{s:.3f}' for s in d['singular_values'])}]\n"

    report_content += f"""

---

## 🚀 Design Guidance for Future Frontier Models

Based on the empirical observations from fine-tuning Ideogram 4 on your 52k dataset, here are three actionable recommendations for designing future image generation architectures:

1. **Depth-Selective Training (Freeze/Unfreeze Strategies)**:
   - Since the average drift varies across layers (Early: `{avg_early:.4f}`, Mid: `{avg_mid:.4f}`, Late: `{avg_late:.4f}`), you can save GPU memory and computation during future training by freezing the least-modified layers and focusing fine-tuning parameters exclusively on the high-drift layers.
   
2. **Variable LoRA Rank Allocation**:
   - Instead of allocating a uniform rank across all layers, future training pipelines should allocate higher ranks (e.g., $r=8$ or $r=16$) to layers that exhibit high-dimensional updates (high effective rank) and lower ranks ($r=1$ or $r=2$) to layers that have collapsed to a 1D subspace, saving parameters without sacrificing adaptation quality.

3. **Separate Learning Rates for Attention Components**:
   - The discrepancy between Query (`{avg_q_norm:.4f}`) and Value (`{avg_v_norm:.4f}`) update norms suggests that the optimization landscapes of attention routing (Queries) and semantic mapping (Values) are distinct. Setting independent learning rates for `to_q`/`to_k` versus `to_v`/`to_out` can speed up convergence and stabilize training in future diffusion models.

---
*Report generated automatically by the Ideogram 4 Weight Analysis Tool.*
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content.strip())
        
    print(f"\nMechanistic interpretability report successfully written to:\n  - Markdown: {report_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
