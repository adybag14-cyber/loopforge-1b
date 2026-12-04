"""Generate publication-grade research figures for the 5-Hour RTX 4090 100M Dense vs 20M×5 Looped study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures_100m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
})

C_DENSE = "#58a6ff"
C_LOOP = "#f78166"
C_TRITON = "#3fb950"
C_CUBLAS = "#8b949e"
C_CUBLASLT = "#d29922"
C_REF1B = "#bc8cff"


def fig1_triton_vs_cublas():
    gemm_p = ROOT / "benchmarks" / "triton_100m_gemm.json"
    if not gemm_p.exists():
        return
    rows = json.loads(gemm_p.read_text(encoding="utf-8"))
    # Select 6 cleanest representative shapes
    keep = [r for r in rows if any(k in r["shape"] for k in ["100M FFN fwd", "100M FFN dW", "100M QKV fwd", "20M  FFN640f", "20M  FFN640dW", "LM head E768"])]
    labels = [r["shape"].split("(")[0].strip() for r in keep]
    cublas = [r["cublas_bf16_tflops"] for r in keep]
    clt_s = [r["cublaslt_fp8_strict_tflops"] for r in keep]
    clt_f = [r["cublaslt_fp8_fast_tflops"] for r in keep]
    trit = [r["triton_fp8_tflops"] for r in keep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    x = np.arange(len(labels))
    w = 0.20
    ax1.bar(x - 1.5*w, cublas, w, label="cuBLAS BF16 (FP32-acc)", color=C_CUBLAS)
    ax1.bar(x - 0.5*w, clt_s,  w, label="cuBLASLt FP8 (strict FP32-acc)", color="#a371f7")
    ax1.bar(x + 0.5*w, clt_f,  w, label="cuBLASLt FP8 (fast_accum)", color=C_CUBLASLT)
    bars_t = ax1.bar(x + 1.5*w, trit, w, label="Autotuned Triton FP8 (strict FP32-acc)", color=C_TRITON)
    for b, cb in zip(bars_t, cublas):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 7, f"{h:.0f}\n({h/cb:.2f}x)", ha="center", va="bottom", fontsize=8.5, color=C_TRITON, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Achieved Compute (TFLOPS)")
    ax1.set_title("(a) RTX 4090 GEMM Kernel Shootout on 100M / 20M×5 Shapes")
    ax1.set_ylim(0, 545)
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.3, framealpha=0.92)

    # Panel (b): Full-step end-to-end training tok/s (cuBLAS BF16 eager vs Triton FP8 + Batched Muon)
    models = ["dense-100m\n(101.1M, 15L×1)", "chrono-20m-x5\n(19.9M, 3L×5)"]
    e_cublas = [76.1, 100.1]   # k tok/s measured at mbs=16, ga=4
    e_triton = [142.5, 165.4]  # k tok/s measured at mbs=16, ga=4
    vram_cub = [19.22, 18.00]
    vram_tri = [7.84, 6.89]
    x2 = np.arange(len(models))
    w2 = 0.32
    b1 = ax2.bar(x2 - w2/2, e_cublas, w2, label="cuBLAS BF16 Eager", color=C_CUBLAS)
    b2 = ax2.bar(x2 + w2/2, e_triton, w2, label="Pure Triton FP8 + Batched Muon", color=C_TRITON)
    for bar, v in zip(b1, vram_cub):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 3, f"{h:.1f}k t/s\n({v:.1f} GB)", ha="center", va="bottom", fontsize=9, color="#c9d1d9")
    for bar, v, c in zip(b2, vram_tri, e_cublas):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 3, f"{h:.1f}k t/s ({h/c:.2f}x)\n({v:.1f} GB)", ha="center", va="bottom", fontsize=9, color=C_TRITON, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("End-to-End Training Throughput (k tok/s)")
    ax2.set_title("(b) Full-Step Training Speedup & VRAM (65,536 tok/step)")
    ax2.set_ylim(0, 205)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_triton_vs_cublas_rtx4090.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_triton_vs_cublas_rtx4090.png")


def _stitch_history(prefix: str):
    runs = ROOT / "runs"
    s1_p = runs / f"{prefix}-stage1" / "metrics.json"
    if not s1_p.exists():
        s1_p = runs / prefix / "stage1_metrics.json"
    s2_p = runs / prefix / "metrics.json"
    pts = []
    t_off = 0.0
    tok_off = 0.0
    split_time_m = None
    split_tok_m = None
    if s1_p.exists():
        d1 = json.loads(s1_p.read_text(encoding="utf-8"))
        for h in d1.get("history", []):
            if h.get("val_ppl") is not None and h["step"] > 0:
                pts.append((h["elapsed_s"] / 60.0, h["tokens_m"], h["val_ppl"], h["val_loss"], "stage1"))
        t_off = d1["summary"]["elapsed_s"] / 60.0
        tok_off = d1["summary"]["tokens_seen_m"]
        split_time_m = t_off
        split_tok_m = tok_off
    if s2_p.exists():
        d2 = json.loads(s2_p.read_text(encoding="utf-8"))
        for h in d2.get("history", []):
            if h.get("val_ppl") is not None and h["step"] > 0:
                pts.append((t_off + h["elapsed_s"] / 60.0, tok_off + h["tokens_m"], h["val_ppl"], h["val_loss"], "stage2"))
    return pts, split_time_m, split_tok_m


def fig2_scaling_trajectories():
    d_pts, d_st, d_stok = _stitch_history("exp5h-dense-100m")
    l_pts, l_st, l_stok = _stitch_history("exp5h-chrono-20m-x5")
    if not d_pts or not l_pts:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    # Panel (a): Iso-Wall-Clock
    ax1.plot([p[0] for p in d_pts], [p[2] for p in d_pts], color=C_DENSE, lw=2.3, marker="o", ms=3.5, label=f"dense-100m (101.1M, final {d_pts[-1][2]:.2f} PPL)")
    ax1.plot([p[0] for p in l_pts], [p[2] for p in l_pts], color=C_LOOP, lw=2.3, marker="s", ms=3.5, label=f"chrono-20m-x5 (19.9M uniq, final {l_pts[-1][2]:.2f} PPL)")
    ax1.axhline(27.07, color=C_REF1B, ls=":", lw=1.6, label="LoopForge-1B v2 Dense (1.005B, 7.36h, 413M tok): 27.07")
    if d_st:
        ax1.axvline(d_st, color="#8b949e", ls="--", lw=1.2, alpha=0.8)
        ax1.text(d_st + 1.5, max(d_pts[0][2], l_pts[0][2]) * 0.72, "Stage 2:\nFresh HQ\nCosine Cooldown", fontsize=8.5, color="#c9d1d9")
    ax1.set_yscale("log")
    ax1.set_xlabel("RTX 4090 Wall-Clock Time (Minutes)")
    ax1.set_ylabel("Held-Out FineWeb-Edu Validation PPL (log)")
    ax1.set_title("(a) Iso-Compute Learning Curve (2.20 Hours Each)")
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel (b): Iso-Tokens
    ax2.plot([p[1] for p in d_pts], [p[2] for p in d_pts], color=C_DENSE, lw=2.3, marker="o", ms=3.5, label=f"dense-100m ({d_pts[-1][1]:.0f}M tok, {d_pts[-1][1]/101.06:.1f} tok/param)")
    ax2.plot([p[1] for p in l_pts], [p[2] for p in l_pts], color=C_LOOP, lw=2.3, marker="s", ms=3.5, label=f"chrono-20m-x5 ({l_pts[-1][1]:.0f}M tok, {l_pts[-1][1]/19.89:.1f} tok/uniq-param)")
    ax2.axhline(27.07, color=C_REF1B, ls=":", lw=1.6, label="LoopForge-1B v2 Dense (413M tok): 27.07")
    ax2.set_yscale("log")
    ax2.set_xlabel("Unique Training Tokens Consumed (Millions, Zero Repetition)")
    ax2.set_ylabel("Held-Out FineWeb-Edu Validation PPL (log)")
    ax2.set_title("(b) Iso-Token Scaling Trajectory (Chinchilla+ Regime)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_scaling_trajectories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_scaling_trajectories.png")


def fig3_downstream_benchmarks():
    res_p = ROOT / "benchmarks" / "results_100m_vs_20mx5.json"
    if not res_p.exists():
        return
    data = json.loads(res_p.read_text(encoding="utf-8"))
    de = data.get("dense_100m_eval")
    le = data.get("chrono_20m_x5_eval")
    if not de or not le:
        return

    tasks = [
        ("HellaSwag\n(500)", de["hellaswag_500"]["acc_norm_pct"], le["hellaswag_500"]["acc_norm_pct"], 39.00, 25.0),
        ("ARC-Easy\n(500 norm)", de["arc_easy_500"]["acc_norm_pct"], le["arc_easy_500"]["acc_norm_pct"], 42.60, 25.0),
        ("ARC-Easy\n(500 raw)", de["arc_easy_500"]["acc_raw_pct"], le["arc_easy_500"]["acc_raw_pct"], 55.00, 25.0),
        ("ARC-Chal\n(299)", de["arc_challenge_299"]["acc_norm_pct"], le["arc_challenge_299"]["acc_norm_pct"], 28.43, 25.0),
        ("OpenBookQA\n(500)", de["openbookqa_500"]["acc_norm_pct"], le["openbookqa_500"]["acc_norm_pct"], 30.60, 25.0),
        ("PIQA\n(500)", de["piqa_500"]["acc_norm_pct"], le["piqa_500"]["acc_norm_pct"], None, 50.0),
        ("WinoGrande\n(500)", de["winogrande_500"]["acc_norm_pct"], le["winogrande_500"]["acc_norm_pct"], None, 50.0),
        ("LAMBADA\n(500)", de["lambada_500"]["acc_pct"], le["lambada_500"]["acc_pct"], None, 0.0),
    ]
    labels = [t[0] for t in tasks]
    d_vals = [t[1] for t in tasks]
    l_vals = [t[2] for t in tasks]
    r_vals = [t[3] if t[3] is not None else 0.0 for t in tasks]
    rand_vals = [t[4] for t in tasks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.65, 1.0]})
    x = np.arange(len(labels))
    w = 0.27
    bd = ax1.bar(x - w, d_vals, w, label="dense-100m (101.1M, 2.2h)", color=C_DENSE)
    bl = ax1.bar(x,     l_vals, w, label="chrono-20m-x5 (19.9M uniq, 2.2h)", color=C_LOOP)
    br = ax1.bar(x[:5] + w, r_vals[:5], w, label="LoopForge-1B v2 (1.005B, 7.4h)", color=C_REF1B, alpha=0.85)
    for idx, rv in enumerate(rand_vals):
        if rv > 0:
            ax1.plot([idx - 0.42, idx + 0.42], [rv, rv], color="#ff7b72", ls=":", lw=1.2)
    for bars, col in ((bd, C_DENSE), (bl, C_LOOP)):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Zero-Shot Accuracy (%)")
    ax1.set_title("(a) Comprehensive Zero-Shot Benchmark Suite (9 Benchmarks)")
    ax1.set_ylim(0, 72)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel (b): Perplexity vs Model Size (MB on disk, BF16 Safetensors) Pareto Frontier
    pts = [
        ("chrono-20m-x5\n(39.8 MB, 2.2h)", le["ckpt_size_mb"], le["fineweb_edu_val"]["ppl"], le["wikitext103_test"]["ppl"], C_LOOP, "s", (10, 6), "left"),
        ("dense-100m\n(202.1 MB, 2.2h)",   de["ckpt_size_mb"], de["fineweb_edu_val"]["ppl"], de["wikitext103_test"]["ppl"], C_DENSE, "o", (0, 14), "center"),
        ("v1 200M×5\n(406 MB, 0.5h)",      406.3, 66.58, 156.17, "#d29922", "^", (0, -38), "center"),
        ("v2 Dense-1B\n(2010 MB, 7.4h)",  2010.0, 27.07, 48.22, C_REF1B, "D", (-10, 10), "right"),
    ]
    for name, mb, fw, wt, col, mk, ofs, ha in pts:
        ax2.scatter([mb], [fw], s=140, color=col, marker=mk, zorder=5, edgecolors="#ffffff", lw=1.0)
        ax2.annotate(f"{name}\nFW {fw:.1f} | WT {wt:.1f}", (mb, fw), xytext=ofs, textcoords="offset points", ha=ha, fontsize=8.4, color=col, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(28, 3200)
    ax2.set_ylim(22, 74)
    ax2.set_xlabel("Checkpoint Footprint (MB, BF16 Safetensors, log)")
    ax2.set_ylabel("Held-Out FineWeb-Edu Val PPL (lower = better)")
    ax2.set_title("(b) Quality vs Footprint Pareto Frontier")
    ax2.grid(True, which="both", alpha=0.45)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_downstream_benchmarks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_downstream_benchmarks.png")


def fig4_test_time_loop_scaling():
    res_p = ROOT / "benchmarks" / "results_100m_vs_20mx5.json"
    if not res_p.exists():
        return
    data = json.loads(res_p.read_text(encoding="utf-8"))
    le = data.get("chrono_20m_x5_eval")
    de = data.get("dense_100m_eval")
    if not le or "test_time_loop_scaling" not in le:
        return

    tt = le["test_time_loop_scaling"]
    ks = [r["loops"] for r in tt]
    fw = [r["fineweb_ppl"] for r in tt]
    wt = [r["wikitext103_ppl"] for r in tt]
    arc = [r.get("arc_easy_200_raw") for r in tt if r.get("arc_easy_200_raw") is not None]
    ks_arc = [r["loops"] for r in tt if r.get("arc_easy_200_raw") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    ax1.plot(ks, fw, color=C_LOOP, lw=2.4, marker="o", ms=6, label="chrono-20m-x5 FineWeb-Edu Val PPL")
    ax1.plot(ks, wt, color="#d29922", lw=2.0, ls="--", marker="s", ms=5, label="chrono-20m-x5 WikiText-103 PPL")
    if de:
        ax1.axhline(de["fineweb_edu_val"]["ppl"], color=C_DENSE, ls=":", lw=1.6, label=f"dense-100m (15L) FineWeb PPL: {de['fineweb_edu_val']['ppl']:.2f}")
    ax1.axvline(5, color=C_TRITON, ls="--", lw=1.3, alpha=0.8)
    ax1.text(4.85, 58, "Trained K=5\n(15 eff. layers)", color=C_TRITON, fontsize=8.5, fontweight="bold", ha="right")
    ax1.set_yscale("log")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Test-Time Recurrent Loop Depth K (Effective Layers = 3×K)")
    ax1.set_ylabel("Perplexity (log scale, lower = better)")
    ax1.set_title("(a) Test-Time Loop Compute Scaling (K = 1..10)")
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="upper center", fontsize=8.3, framealpha=0.92)

    # Panel (b): Internal Loop Dynamics (Hidden-State Contraction & Downstream Acc vs K)
    dyn = le.get("loop_dynamics", {})
    dh8 = dyn.get("loop_deltas_k8", [])
    hs_k = [r.get("hellaswag_200_norm") for r in tt if r.get("hellaswag_200_norm") is not None]
    if dh8:
        ax2.bar(np.arange(1, len(dh8) + 1), dh8, color=C_LOOP, alpha=0.72, width=0.52, label="State Contraction ||Δh_k|| / ||h_{k-1}||")
        ax2.axvline(5.5, color=C_TRITON, ls="--", lw=1.2)
        ax2.set_ylim(0, 1.85)
        ax2.set_xlabel("Recurrent Loop Index k (k ≤ 5 trained, k > 5 extrapolated)")
        ax2.set_ylabel("Relative State Refinement ||Δh_k|| / ||h_{k-1}||", color=C_LOOP)
        ax2.set_title("(b) Loop Convergence & Zero-Shot Extrapolation (K = 1..8)")
        ax2.grid(axis="y")
        if arc:
            ax2b = ax2.twinx()
            ax2b.plot(ks_arc, arc, color=C_DENSE, lw=2.3, marker="D", ms=5.5, label="ARC-Easy-200 Raw Acc (%)")
            if hs_k:
                ax2b.plot(ks_arc, hs_k, color=C_TRITON, lw=2.2, ls="--", marker="o", ms=5.0, label="HellaSwag-200 Norm Acc (%)")
            ax2b.set_ylim(24, 46)
            ax2b.set_ylabel("Zero-Shot Accuracy (%)", color=C_DENSE)
            ax2b.tick_params(axis="y", labelcolor=C_DENSE)
            lines1, lab1 = ax2.get_legend_handles_labels()
            lines2, lab2 = ax2b.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper center", fontsize=8.0, framealpha=0.92)
        else:
            ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_test_time_loop_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_test_time_loop_scaling.png")


if __name__ == "__main__":
    fig1_triton_vs_cublas()
    fig2_scaling_trajectories()
    fig3_downstream_benchmarks()
    fig4_test_time_loop_scaling()
