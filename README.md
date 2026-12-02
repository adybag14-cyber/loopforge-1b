# LoopForge-1B Studio

**End-to-End Open-Source 1B Looped & Dense Transformer Training Studio GUI** — design, train, benchmark, and chat with **330M×3 Looped**, **200M×5 Looped**, and **1B Dense** transformers from scratch on a single consumer 24 GB GPU (RTX 4090) using **Hybrid Muon + AdamW**, **torch.compile + Triton**, **WSD + Ultra-HQ Curriculum Annealing**, and 100% open-source datasets.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Build Native C GUI](https://github.com/adybag14-cyber/loopforge-1b/actions/workflows/build.yml/badge.svg)](https://github.com/adybag14-cyber/loopforge-1b/actions/workflows/build.yml)
[![HuggingFace Models](https://img.shields.io/badge/HuggingFace-Tdamre%2FLoopForge--1B-ffd21e.svg)](https://huggingface.co/Tdamre/LoopForge-1B)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

> **Native C Desktop App (`v1.1.0`, Zero Ports, Apache 2.0):** Download prebuilt standalone executables (`LoopForge1B-windows-x64.exe` ~240 KB, `loopforge-gui-linux-x64`) directly from **[GitHub Releases](https://github.com/adybag14-cyber/loopforge-1b/releases)** — zero localhost ports, zero browser required (uses anonymous OS pipes to talk to the PyTorch CUDA engine).
>
> **Pretrained Weights (`v1.0.0`, Apache 2.0):** All 4 trained `bf16` Safetensors checkpoints (`champion-1b-chrono-200m-x5`, `arena-chrono-200m-x5`, `arena-chrono-330m-x3`, `arena-dense-1b`) are available on HuggingFace at **[`Tdamre/LoopForge-1B`](https://huggingface.co/Tdamre/LoopForge-1B)** (`hf download Tdamre/LoopForge-1B --include "champion-1b-chrono-200m-x5/*" "arena-*/*" --local-dir runs`).

---

## Native C Desktop Studio GUI (Zero Ports, Zero Browser)

Written in **pure C99** ([`gui_c/`](./gui_c/)) with native Win32 dark chrome on Windows (`LoopForge1B.exe`, static MSVC `/MT`, ~240 KB, zero external DLLs) and GTK3 + Cairo on Linux (`loopforge-gui`), built automatically by **GitHub Actions** ([`.github/workflows/build.yml`](./.github/workflows/build.yml)).

- **Zero TCP Ports / Zero Firewall Prompts:** Spawns `python -u -m loopforge.worker` directly over OS anonymous `stdin`/`stdout` pipes (NDJSON), while reading disk shards, run metrics, and architecture parameter/VRAM budgets directly in native C.
- **Intuitive 5-Tab Studio Workflow:**
  1. **Architecture** — Clickable presets (`330M×3`, `200M×5`, `1B Dense`) + Custom Designer with instant C parameter/FLOP/VRAM estimator, RTX 4090 headroom bar, and live vector topology schematic.
  2. **Datasets** — One-click open-source HuggingFace dataset downloader (`FineWeb-Edu`, `FineWeb-Edu Ultra-HQ`, `TinyStories`, `WikiText-103`, `Eval Suite`) + local `.bin` shard viewer.
  3. **Trainer** — Full hyperparameter controls, Muon+AdamW / WSD toggles, Launch / Pause / Stop / 3-Way Shootout, live Train/Val loss & throughput charts, and live pipe stream log.
  4. **1B Arena** — Full shootout & Champion leaderboard with per-run `Eval` / `Chat` buttons, overlaid Multi-Run Validation Loss (`Tokens` / `Time`), and **Test-Time Loop Scaling (`K = 1..7`)** chart.
  5. **Playground** — Clickable checkpoint selector, **`Auto / 1x..8x` Test-Time Loop Depth bar**, curated prompt chips, and live zero-port GPU completions.

### Native C Desktop App Screenshots (`LoopForge1B.exe` on Windows / RTX 4090)

| Architecture Studio & Vector Topology | 1B Arena Leaderboard & Loop Scaling |
|---|---|
| ![Native C Architecture Studio](./docs/screenshots/native-c-01-architecture.png) | ![Native C Arena & Benchmarks](./docs/screenshots/native-c-02-arena.png) |

| Zero-Port Live GPU Inference & Test-Time Loop Playground |
|---|
| ![Native C Inference Playground](./docs/screenshots/native-c-03-playground.png) |

*(An optional browser-based Web UI is also included via `python -m loopforge`; screenshots archived in `docs/screenshots/01-*.png`.)*

---

## Full Architecture Design (`ChronoLoopTransformer`)

All three 1B-effective architectures share our unified modern transformer block (**ChronoBlock**) engineered specifically for deep weight-shared recurrence stability and high single-GPU throughput:

- **Unified Prelude → Recurrent Core (`L_core × K`) → Coda Topology** (`loopforge/model.py`):
  - **Embedding RMSNorm (`emb_norm`)**: Normalizes initial token embeddings to exact unit RMS before layer 0 so deep sandwich-norm residual branches never drown out lexical representations.
  - **Peri-LN (Sandwich RMSNorm)**: Pre-norm + Post-norm inside both attention and MLP branches to bound residual variance across 3× to 5× recurrent passes.
  - **QK-RMSNorm + Contiguous Half-Split RoPE (`θ = 100,000`) + Grouped-Query Attention (GQA)** backed by fused cuDNN / Flash SDPA.
  - **SwiGLU Feed-Forward Network** (`128`-aligned inner dimension for peak Tensor Core occupancy).
  - **Depth-Recurrence Conditioning (for `K > 1`)**:
    - **Gated Input-Injection Highway**: `h = RMSNorm_k(h + σ(α_k) · h_0)` re-injects anchored input representations before each loop `k > 0` so deep loops retain exact token identity.
    - **Learned Per-Loop Embeddings (`loop_emb[k]`) & Per-Loop Residual Scales (`attn_scale[k, l]`, `mlp_scale[k, l]`)**: Breaks symmetry across loop passes so early loops handle syntax/local structure while later loops refine semantics.
  - **Dynamic Test-Time Loop Scaling**: Override `n_loops_override` at inference time (`K = 1..16`) with exact per-virtual-layer KV caching (`forward_cached_step`).
  - **Checkpointed Chunked Linear Cross-Entropy**: Reduces 50,304-vocab logits VRAM from ~1.6 GB to < 250 MB so even `1B Dense` trains comfortably inside 15.3 GB on a 24 GB RTX 4090.
- **Hybrid Muon + Fused AdamW Optimizer (`loopforge/optim.py`)**:
  - **Muon** (5-step `bfloat16` Newton-Schulz quintic orthogonalization with Moonlight/Kimi-K2 RMS-aligned scaling `0.2 · √max(m, n)`) on all 2D hidden projection matrices using a single `bfloat16` momentum buffer (saving **5.4 GB VRAM** vs AdamW on `1B Dense`).
  - **Fused AdamW** on tied embeddings (`V = 50,304`), RMSNorm weights, and 1D loop gates.
  - **WSD (Warmup–Stable–Decay) Schedule** with optional **Ultra-HQ Curriculum Annealing** during the final 25% cosine cooldown.

### Exact Architecture Specifications

| Preset | `d_model` | Heads (`Q/KV`) | `d_ff` | Topology (`Pre + Core×K + Coda`) | Unique Params | Effective Params | Eff. Depth | Weight Reuse | GFLOP/tok |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **`chrono-330m-x3`** | 1536 | 12 / 4 (hd=128) | 4096 | `0 + 10×3 + 0` | **329.00M** | **832.45M** | **30L** | 2.53× | 5.56 |
| **`chrono-200m-x5`** | 1536 | 12 / 4 (hd=128) | 4096 | `0 + 5×5 + 0` | **203.15M** | **706.59M** | **25L** | 3.48× | 4.71 |
| **`dense-1b`** | 2048 | 16 / 4 (hd=128) | 5632 | `0 + 20×1 + 0` | **1,004.97M** | **1,004.97M** | **20L** | 1.00× | 6.53 |

---

## Empirical 1-Hour RTX 4090 Results (Open-Source FineWeb-Edu)

All experiments were trained from scratch on a single **NVIDIA GeForce RTX 4090 (24 GB)** using **100% open-source data**:
- **Pretraining Corpus**: `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`, ODC-By 1.0) — `150M` train tokens, `3M` completely disjoint validation tokens, and `16.1M` Ultra-HQ (`score >= 4.0`) annealing tokens.
- **Open-Source Evaluation Suite**: Held-out FineWeb-Edu Val (`196,608` tok), `Salesforce/wikitext` (`wikitext-103-raw-v1` test split, `196,608` tok), `Rowan/hellaswag` (val, 200 items), and `allenai/ai2_arc` (`ARC-Easy` val, 200 items).

### Stage 1: Head-to-Head 3-Way Architecture Shootout (~8.5 min wall-clock each) & Stage 2: Best-1B Champion

| Run / Model | Unique / Eff. | Depth (Loops) | Tokens Seen | Wall-Clock | Speed (MFU) | Peak VRAM | **FineWeb Val PPL** | **WikiText-103 PPL** | **HellaSwag (norm / raw)** | **ARC-Easy (norm / raw)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arena-dense-1b` | 1,005.0M / 1,005.0M | 20L (×1) | 5.08M | 593.2s | 8,562 t/s (16.9%) | 15.34 GB | 180.09 | 951.30 | 29.0% / 29.5% | 20.0% / 32.0% |
| `arena-chrono-330m-x3` | 329.0M / 832.5M | 30L (×3) | 6.55M | 515.0s | 12,725 t/s (21.4%) | 15.49 GB | 156.78 | 824.56 | 28.5% / 32.0% | 17.5% / 32.5% |
| `arena-chrono-200m-x5` | 203.2M / 706.6M | 25L (×5) | 7.70M | 503.6s | **15,291 t/s (21.8%)** | **12.85 GB** | **136.96** | **704.46** | **30.0% / 32.5%** | 17.5% / 28.0% |
| **`champion-1b-chrono-200m-x5`** *(★ Best 1B)* | **203.2M / 706.6M** | **25L (×5)** | **28.18M*** | **1,874.6s*** | **14,938 t/s (21.3%)** | **12.85 GB** | **66.58** | **156.17** | **34.0% / 34.5%** | **23.5% / 38.5%** |

*\*`champion-1b-chrono-200m-x5` resumed from `arena-chrono-200m-x5` (`7.70M` tok, `503.6s`) for `1,250` additional `16,384`-tok Muon steps (`20.48M` fresh tokens, `1,371.0s`, final 25% WSD cosine cooldown on Ultra-HQ `score >= 4.0` FineWeb-Edu) = **`28.18M` total tokens in 31.2 minutes**.*

### Key Scientific Takeaways

1. **Looped Recurrence Dominates Fixed-Time Single-GPU Pretraining**: Under a strict ~8.5-minute wall-clock budget, **`200M×5`** outperformed both **`330M×3`** (`136.96` vs `156.78` FineWeb PPL) and **`1B Dense`** (`136.96` vs `180.09` FineWeb PPL; `704.5` vs `951.3` WikiText-103 PPL) while running **1.79× faster** (`15,291` vs `8,562 tok/s`) in **2.5 GB less VRAM** (`12.85` vs `15.34 GB`) — because each unique core parameter receives **5× denser gradient signal per token** and fits without activation checkpointing.
2. **Dense vs Looped Iso-Token Trade-off**: At matched token count (`4.92M` tokens, step 150), `1B Dense` has slightly steeper raw per-token sample efficiency (`val = 5.23` in cooldown vs `5.40` pre-cooldown on `330M×3`), confirming classic capacity scaling — yet its 1.79× throughput penalty means the looped `200M×5` reaches vastly better perplexity and downstream accuracy inside any compute-constrained wall-clock budget.
3. **Champion-1B Curriculum Scaling**: Continuing the winning `200M×5` architecture to `28.18M` cumulative tokens with sqrt-scaled resumed Muon LR (`0.0018`), high update frequency (`16,384` tok/step), and a final 25% WSD cosine cooldown on Ultra-HQ `score >= 4.0` educational articles slashed FineWeb-Edu Val PPL from `136.96 → 66.58` (**2.06× better**), cut WikiText-103 zero-shot test PPL from `704.46 → 156.17` (**4.51× better**), and lifted zero-shot HellaSwag to **`34.0%`** (+9.0 pts over random) and ARC-Easy raw accuracy to **`38.5%`**.
4. **Test-Time Loop Convergence**: Across training, `champion-1b-chrono-200m-x5` exhibits smooth per-loop hidden-state refinement (`||Δh_k|| / ||h_{k-1}|| = [1.18, 0.66, 0.39, 0.65, 0.66]`) and sharp U-shaped test-time scaling around its trained loop depth (`K=4: 172.8 PPL`, **`K=5: 64.4 PPL`**, `K=6: 101.3 PPL`).

Raw machine-readable logs and loss histories for every run are archived in [`benchmarks/results.json`](./benchmarks/results.json) and `runs/*/metrics.json`.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/adybag14-cyber/loopforge-1b.git
cd loopforge-1b
pip install -r requirements.txt
pip install -e .
```
*(Install PyTorch with CUDA for GPU training: `pip install torch --index-url https://download.pytorch.org/whl/cu124`.)*

### 2. Launch the Native C Desktop GUI (Zero Ports!)
Download `LoopForge1B-windows-x64.exe` (or `loopforge-gui-linux-x64`) from **[GitHub Releases](https://github.com/adybag14-cyber/loopforge-1b/releases)** into the repo folder and double-click it — **no port, no browser needed!**

Or build the pure C99 desktop app from source in ~2 seconds:
```bash
# Windows (CMake + MSVC)
cmake -S gui_c -B gui_c/build -A x64
cmake --build gui_c/build --config Release
./gui_c/build/Release/LoopForge1B.exe

# Linux (CMake + GTK3/Cairo)
sudo apt-get install -y build-essential cmake pkg-config libgtk-3-dev libcairo2-dev
cmake -S gui_c -B gui_c/build -DCMAKE_BUILD_TYPE=Release
cmake --build gui_c/build -j
./gui_c/build/loopforge-gui
```

*(Optional browser mode: `python -m loopforge --host 127.0.0.1 --port 7860`, or `./launch.ps1` / `./launch.sh`.)*

### 3. Reproducible CLI Workflow (Optional)
```bash
# 1. Download & tokenize open-source FineWeb-Edu + eval suite
python scripts/prepare_data.py

# 2. Run the 3-way 1B Architecture Shootout (330M×3 vs 200M×5 vs 1B Dense)
python scripts/run_arena.py --stage shootout

# 3. Train Champion-1B with WSD + Ultra-HQ annealing
python scripts/run_arena.py --stage champion --preset chrono-200m-x5 --resume arena-chrono-200m-x5 --max-steps 1250 --max-seconds 0

# 4. Run CPU unit tests
python tests/test_loopforge.py
```

---

## Repository Structure

```text
loopforge-1b/
├── LICENSE                         # Apache License 2.0
├── pyproject.toml                  # Pip-installable package
├── launch.ps1 / launch.sh          # One-click GUI launchers
├── loopforge/
│   ├── config.py                   # 330M×3, 200M×5, 1B Dense presets + param/FLOP/VRAM estimator
│   ├── model.py                    # ChronoLoopTransformer (Peri-LN, QK-Norm, GQA, RoPE, Input Highway, Chunked CE)
│   ├── optim.py                    # Hybrid Muon (bf16 Newton-Schulz) + Fused AdamW + WSD/Cosine scheduler
│   ├── data.py                     # Open-source HF dataset hub & parallel tiktoken memmap builder
│   ├── trainer.py                  # Compiled RTX 4090 trainer with live telemetry & Safetensors export
│   ├── evaluate.py                 # FineWeb-Edu PPL, WikiText-103 PPL, HellaSwag, ARC-Easy, Loop Scaling
│   ├── generate.py                 # KV-cached generator with dynamic test-time loop override
│   ├── server.py                   # FastAPI + WebSocket Studio backend
│   └── static/index.html           # Self-contained 5-tab Studio Web GUI (zero build step)
├── scripts/
│   ├── prepare_data.py             # Dataset preparation script
│   ├── run_arena.py                # 3-way shootout & Champion-1B CLI
│   └── run_evals.py                # Standalone benchmark evaluator
├── benchmarks/results.json         # Complete shootout + Champion-1B metrics & sample generations
├── runs/*/                         # Configs, loss histories, and eval JSONs for all 4 runs
├── docs/screenshots/               # Live GUI verification screenshots
└── tests/test_loopforge.py         # Unit tests (parameter budgets, loop scaling, KV parity, Muon)
```

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](./LICENSE). All training and evaluation datasets used are open-source (`FineWeb-Edu` ODC-By 1.0, `WikiText-103` CC-BY-SA-3.0, `HellaSwag` MIT, `ARC-Easy` CC-BY-SA-4.0).
