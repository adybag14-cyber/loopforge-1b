"""Publish LoopForge-100M (100M Dense vs 20M×5 Looped) weights, research paper, figures, and benchmarks to HuggingFace."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "Tdamre/LoopForge-100M"

HF_MODEL_CARD = """---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- looped-transformer
- depth-recurrent
- triton-fp8
- muon-optimizer
- rtx-4090
- fineweb-edu
- small-lm
- test-time-compute
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/smollm-corpus
- HuggingFaceTB/finemath
---

# LoopForge-100M: 100M Dense vs. 20M×5 Looped Transformer (5-Hour RTX 4090 Triton FP8 Study)

This repository hosts the `bf16` Safetensors checkpoints, training trajectories, 9-benchmark evaluations, figures, and full research report from our **5-hour equal-compute RTX 4090 study** comparing a **101.06M Dense Transformer (`dense-100m`)** against a **5.08× smaller, 19.89M-unique-parameter 5× Looped Transformer (`chrono-20m-x5`, `39.8 MB`)**, trained from scratch using **Pure Autotuned Triton FP8 (`FP32`-acc)** and **Shape-Batched `bmm` Muon**.

- **GitHub Repository & Code:** [adybag14-cyber/loopforge-1b](https://github.com/adybag14-cyber/loopforge-1b)
- **Full Research Paper:** [`RESEARCH_100M_VS_20Mx5.md`](./RESEARCH_100M_VS_20Mx5.md)
- **Companion 1B Release:** [Tdamre/LoopForge-1B](https://huggingface.co/Tdamre/LoopForge-1B)
- **License:** Apache 2.0 (100% open-source weights, code, and datasets)

---

## Headline Results (2.20 Hours Each on 1× RTX 4090, Pure Triton FP8)

| Model | Unique / Eff. Params | BF16 Size | Tokens Seen (`0%` repeat) | Throughput (VRAM) | FineWeb Val PPL | WikiText-103 PPL | HellaSwag-500 (norm / raw) | ARC-Easy-500 (norm / raw) | ARC-Chal (299) | OpenBookQA (500) | PIQA (500) | WinoGrande (500) | LAMBADA (500) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense-100m`** (`15L×1`) | `101.06M / 101.06M` | `202.1 MB` | `1.089B` (`10.8×`) | `137.6k tok/s` (`8.9 GB`) | **32.96** | **59.64** | **37.8%** / 32.4% | **34.4%** / **45.8%** | 24.41% | **30.4%** | **60.8%** / **62.4%** | **52.8%** | **20.4%** |
| **`chrono-20m-x5`** (`3L×5`, `v2.1`, `2.21h`) | **`19.89M`** / `73.01M` | **`39.8 MB`** | **`1.292B`** (`64.9×`) | **`162.9k tok/s`** (`6.9 GB`) | 39.44 | 75.32 | 36.4% / **33.2%** | 31.6% / 42.0% | **25.08%** | 26.6% | 58.2% / 59.4% | 50.4% | 18.2% |
| **`chrono-20m-x5-v2`** (`OrthoAttnLoop`, `1.09h`, `K=5`/`K=7`) | **`19.92M`** / `73.11M` | **`39.8 MB`** | `0.525B` (`26.4×`) | `138.5k tok/s` (`6.0 GB`) | 43.17 / `43.19` *(K=12: 42.18!)* | 84.11 | 31.6% / 32.6% | 31.2% / **31.8%** *(K=7)* | 23.41% | **28.2%** *(K=7)* | 58.2% / 56.0% | 49.6% *(K=7)* | 17.0% |

### Key Scientific & Systems Highlights

1. **Autotuned Triton FP8 (`FP32`-acc) Beats Both `cuBLAS` and `cuBLASLt FP8`:** Achieves **`409.7 TFLOPS`** on FFN forward and **`363.4 TFLOPS`** on `dW` backward (**`2.07×–2.15×`** over `cuBLAS BF16`, **`+60.7%`** over `cuBLASLt FP8` on `dW`). Paired with **shape-batched `bmm` Muon** (`7.2×` faster optimizer), end-to-end training hits **`142.5k tok/s` (`1.87×`, `-11.4 GB` VRAM)** on `dense-100m` and **`165.4k tok/s` (`1.65×`, `-11.1 GB` VRAM)** on `chrono-20m-x5`.
2. **`39.8 MB` Looped Transformer Rivals `5.08×` Larger Dense Model:** `chrono-20m-x5` retains **94.7%** of `dense-100m`'s mean 7-task accuracy at **19.7%** of the weight footprint, outright beating `dense-100m` on **`ARC-Challenge` (`25.08%` vs `24.41%`)** and **`HellaSwag-500 raw` (`33.2%` vs `32.4%`)**.
3. **Test-Time Loop Extrapolation Boosts Zero-Shot Reasoning Beyond Trained Depth (`K = 5 → K = 7`):** Although trained exclusively at `K = 5` (`15L`), running `chrono-20m-x5` at **`K = 6` (`18L`) and `K = 7` (`21L`)** monotonically improves zero-shot **`ARC-Easy-200` (`35.0% → 36.0% → 39.0%` raw; `22.5% → 26.0%` norm)** and **`HellaSwag-200` (`39.0% → 39.5% → 40.5%` norm)** while the recurrent core continues contracting smoothly (`||Δh_k|| / ||h_{k-1}|| = 0.415 → 0.345 → 0.314`).
4. **NEW (`v2.2.0`) — Zero-Drift Banach Fixed-Point Convergence to `K = 12` (`36L`) in `chrono-20m-x5-v2`:** Synthesizing **Orthogonal Input Injection (`OrthoInj`, arXiv:2610.06833)** + **Loop-Level Attention Residuals (Kimi/Moonshot 2026)** + **Qwen Head-Gated Attention (NeurIPS 2025)** + **Value Residual** + **Stage-2 Elastic-Depth (`K ∈ {4..7}`)** (`+0.03M` params, `39.84 MB`) cuts controlled 16.4M-token PPL by **`-26.4` (`179.67` vs `206.11`)**, tightens Loop-8 contraction **`5.2×`** (`0.060` vs `0.314`), and **eliminates perplexity blow-up out to `K = 12` (`36L`: `42.14 → 42.18` PPL, `35.8×` better than `v2.1` at `K = 10`!)** while beating `v2.1` on `OpenBookQA-500` (`28.2%` vs `26.6%`) and `ARC-Easy-500` (`31.8%` vs `31.6%`) at `K = 7` in half the compute (`65.4 min`, `2.46×` fewer tokens).

| Triton FP8 vs cuBLAS Shootout | Iso-Compute & Iso-Token Curves |
|---|---|
| ![Triton vs cuBLAS](./figures/fig1_triton_vs_cublas_rtx4090.png) | ![Scaling Curves](./figures/fig2_scaling_trajectories.png) |

| 9-Benchmark Zero-Shot & Pareto Frontier | Test-Time Loop Extrapolation (`K=1..10`) |
|---|---|
| ![Zero-Shot Benchmarks](./figures/fig3_downstream_benchmarks.png) | ![Test-Time Loop Scaling](./figures/fig4_test_time_loop_scaling.png) |

![ChronoLoop v2.2 Ablations, Zero-Drift Fixed-Point Scaling to K=12, and Banach Contraction](./figures/fig5_v22_ortho_attnloop.png)

---

## Quickstart Inference

```bash
git clone https://github.com/adybag14-cyber/loopforge-1b.git
cd loopforge-1b && pip install -r requirements.txt && pip install -e .
hf download Tdamre/LoopForge-100M --local-dir runs/loopforge-100m
```

```python
from loopforge.trainer import load_checkpoint
from loopforge.generate import generate_text

# Load either the 202 MB Dense-100M or the 39.8 MB 20M×5 Looped Transformer:
model, cfg, meta = load_checkpoint("runs/loopforge-100m/chrono-20m-x5", device="cuda")

# Run at trained depth (K=5 -> 15L) or extrapolate test-time compute (e.g., K=7 -> 21L):
out = generate_text(
    model,
    "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,",
    max_new_tokens=160,
    n_loops_override=5,
)
print(out["full_text"])
```

## Repository Contents

```text
Tdamre/LoopForge-100M/
├── README.md                          # Model card & quickstart
├── RESEARCH_100M_VS_20Mx5.md          # Complete technical research paper
├── figures/                           # 4 high-DPI research figures (PNG)
├── benchmarks/                        # Raw JSON logs (GEMM shootout, arch probes, 9-benchmark results)
├── dense-100m/
│   ├── model.safetensors              # 101.06M BF16 weights (202.1 MB)
│   ├── config.json                    # Architecture & training config
│   ├── eval_results.json              # Full 9-benchmark + generation results
│   ├── metrics.json                   # Stage-2 cooldown loss history
│   ├── stage1_metrics.json            # Stage-1 872M-token loss history
│   └── campaign_summary.json          # Combined Stage 1 + Stage 2 summary
├── chrono-20m-x5/
│   ├── model.safetensors              # 19.89M unique / 73.01M eff BF16 weights (39.8 MB, v2.1)
│   ├── config.json                    # Architecture & training config
│   ├── eval_results.json              # Full 9-benchmark + K=1..10 loop scaling + dynamics
│   ├── metrics.json                   # Stage-2 cooldown loss history
│   ├── stage1_metrics.json            # Stage-1 1.036B-token loss history
│   └── campaign_summary.json          # Combined Stage 1 + Stage 2 summary
└── chrono-20m-x5-v2/
    ├── model.safetensors              # 19.92M unique / 73.11M eff BF16 weights (39.8 MB, v2.2 OrthoAttnLoop)
    ├── config.json                    # Architecture & training config (OrthoInj + Loop-AttnRes + Qwen Gate)
    ├── eval_results.json              # Full 9-benchmark (K=5 & K=7) + K=1..12 zero-drift scaling + dynamics
    ├── metrics.json                   # Stage-2 Elastic-K cooldown loss history
    ├── stage1_metrics.json            # Stage-1 407M-token loss history
    └── campaign_summary.json          # Combined Stage 1 + Stage 2 summary
```
"""


def main():
    api = HfApi()
    me = api.whoami()
    print(f"Authenticated on HuggingFace as: {me['name']}", flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "README.md").write_text(HF_MODEL_CARD, encoding="utf-8")

        # Adjust relative figure paths in standalone HF research paper copy
        paper_txt = (ROOT / "docs" / "RESEARCH_100M_VS_20Mx5.md").read_text(encoding="utf-8")
        paper_txt = paper_txt.replace("./figures_100m/", "./figures/")
        (stage / "RESEARCH_100M_VS_20Mx5.md").write_text(paper_txt, encoding="utf-8")

        shutil.copytree(ROOT / "docs" / "figures_100m", stage / "figures")

        b_dst = stage / "benchmarks"
        b_dst.mkdir()
        for fname in (
            "results_100m_vs_20mx5.json",
            "triton_100m_gemm.json",
            "arch_probe_100m.json",
            "ablation_v22_looper.json",
            "results_v22_looper.json",
        ):
            src = ROOT / "benchmarks" / fname
            if src.exists():
                shutil.copy2(src, b_dst / fname)

        for dst_name, run_name in (
            ("dense-100m", "exp5h-dense-100m"),
            ("chrono-20m-x5", "exp5h-chrono-20m-x5"),
            ("chrono-20m-x5-v2", "exp2h-chrono-20m-x5-v2"),
        ):
            r_src = ROOT / "runs" / run_name
            r_s1 = ROOT / "runs" / f"{run_name}-stage1"
            r_dst = stage / dst_name
            r_dst.mkdir()
            # Copy best.safetensors as model.safetensors (exact best checkpoint)
            best_sf = r_src / "best.safetensors"
            shutil.copy2(best_sf if best_sf.exists() else r_src / "model.safetensors", r_dst / "model.safetensors")
            for fn in ("config.json", "metrics.json", "eval_results.json", "campaign_summary.json"):
                if (r_src / fn).exists():
                    shutil.copy2(r_src / fn, r_dst / fn)
            if (r_s1 / "metrics.json").exists():
                shutil.copy2(r_s1 / "metrics.json", r_dst / "stage1_metrics.json")

        print(f"Uploading staged folder to https://huggingface.co/{REPO_ID} ...", flush=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Release LoopForge-100M v2.2.0: add chrono-20m-x5-v2 (OrthoInj + Loop-AttnRes + Qwen Gate + Zero-Drift K=1..12)",
        )
        print(f"PUBLISHED SUCCESSFULLY -> https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
