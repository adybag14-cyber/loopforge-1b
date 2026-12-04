"""Generate Figure 5: ChronoLoop v2.2 (OrthoInj + Loop-AttnRes + Qwen Head-Gate + Elastic-K) Breakthrough."""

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
    "font.size": 10.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})

C_V21 = "#f78166"
C_V22 = "#3fb950"
C_BLUE = "#58a6ff"
C_GOLD = "#d29922"
C_MUTED = "#8b949e"
C_PURP = "#bc8cff"


def main():
    abl = json.loads((ROOT / "benchmarks" / "ablation_v22_looper.json").read_text(encoding="utf-8"))
    r21 = json.loads((ROOT / "benchmarks" / "results_100m_vs_20mx5.json").read_text(encoding="utf-8"))
    r22 = json.loads((ROOT / "benchmarks" / "results_v22_looper.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # --- Panel (a): 16.4M-token Controlled Ablation Shootout (K=5 vs K=7 PPL) ---
    order = [
        ("A0_v21_baseline", "v2.1 Baseline\n(19.89M)"),
        ("A2_elemgate_looplora", "ElemGate+LoRA\n(20.48M)"),
        ("F3_a1_looplora_r8_elastic", "v2.2+LoRA r=8\n+Elastic (20.36M)"),
        ("F2_a1_elastic_ds", "v2.2 + Elastic-K\n+DeepSup (19.92M)"),
        ("F1_a1_ortho_attnres_qgate", "v2.2 Core\n(19.92M)"),
    ]
    by_arm = {r["arm"]: r for r in abl}
    labels, k5s, k7s = [], [], []
    for key, lbl in order:
        if key in by_arm:
            labels.append(lbl)
            k5s.append(by_arm[key]["k_curve"]["K5_ppl"])
            k7s.append(by_arm[key]["k_curve"]["K7_ppl"])

    x = np.arange(len(labels))
    w = 0.36
    from matplotlib.patches import Patch
    b1 = ax1.bar(x - w / 2, k5s, w, color=C_BLUE)
    b2 = ax1.bar(x + w / 2, k7s, w, color=C_V22)
    b1[0].set_color(C_MUTED)
    b2[0].set_color(C_V21)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 - 0.03, h + 3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color="#e6edf3", fontweight="bold")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        col = C_V21 if idx_b == 0 else C_V22
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.03, h + 3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.4)
    ax1.set_ylabel("FineWeb-Edu Val PPL (lower is better)")
    ax1.set_title("(a) Controlled 2026 Ablations (16.4M tok)")
    ax1.set_ylim(140, 268)
    ax1.grid(axis="y")
    ax1.legend(
        handles=[
            Patch(facecolor=C_BLUE, label="Nominal K=5 (15L) — v2.2 arms"),
            Patch(facecolor=C_V22, label="Extrapolated K=7 (21L) — v2.2 arms"),
            Patch(facecolor=C_V21, label="v2.1 K=7 Blow-up (+35.0 PPL)"),
        ],
        loc="upper right",
        fontsize=7.8,
        framealpha=0.92,
    )

    # --- Panel (b): K = 1..12 Test-Time Extrapolation PPL (v2.1 explodes 39x vs v2.2 zero-drift!) ---
    s21 = r21["chrono_20m_x5_eval"]["test_time_loop_scaling"]
    s22 = r22["eval_results"]["test_time_loop_scaling"]
    k21 = [row["loops"] for row in s21]
    p21 = [row["fineweb_ppl"] for row in s21]
    k22 = [row["loops"] for row in s22]
    p22 = [row["fineweb_ppl"] for row in s22]

    ax2.plot(k21, p21, "o--", color=C_V21, lw=2.3, ms=6.5, label="v2.1 (1.29B tok, 132m) — diverges 39×")
    ax2.plot(k22, p22, "s-", color=C_V22, lw=2.6, ms=6.8, label="v2.2 OrthoAttnLoop (525M tok, 65m)")
    ax2.axvline(5, color=C_GOLD, ls=":", lw=1.6, alpha=0.85)
    ax2.text(3.35, 680, "Nominal\nK=5 (15L)", color=C_GOLD, fontsize=8.3, fontweight="bold")
    ax2.annotate("v2.1 K=10:\n1511.5 PPL\n(39× blow-up)", xy=(10, 1511.48), xytext=(5.55, 650),
                 arrowprops=dict(arrowstyle="->", color=C_V21, lw=1.4), fontsize=8.2, color=C_V21, fontweight="bold")
    ax2.annotate("v2.2 K=5..12 (15L→36L):\n42.14 → 42.18 PPL\n(<0.1% drift! 35.8× better @ K=10)",
                 xy=(10, 42.17), xytext=(7.25, 115),
                 arrowprops=dict(arrowstyle="->", color=C_V22, lw=1.4), fontsize=7.9, color=C_V22, fontweight="bold")
    ax2.annotate("K=3..4 early exit:\n2.0–2.5× lower PPL", xy=(3, 65.65), xytext=(1.0, 28),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_xlim(0.7, 12.6)
    ax2.set_ylim(23, 3200)
    ax2.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
    ax2.set_xlabel("Test-Time Loop Depth K (3K Effective Layers)")
    ax2.set_ylabel("FineWeb-Edu Val PPL (log scale)")
    ax2.set_title("(b) Zero-Drift Fixed-Point Scaling (K = 1..12)")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="upper center", fontsize=8.2, framealpha=0.92)

    # --- Panel (c): Banach Contraction ||Δh_k||/||h_{k-1}|| + ARC-Easy Climbing to K=12 ---
    d21 = r21["chrono_20m_x5_eval"]["loop_dynamics"]["loop_deltas_k8"]
    d22 = r22["eval_results"]["v22_dynamics"]["loop_deltas_k8"]
    ks_d = np.arange(1, len(d22) + 1)

    l1, = ax3.plot(ks_d, d21, "o--", color=C_V21, lw=2.2, ms=6, label="v2.1 ||Δh_k||/||h_{k-1}|| (limit cycle 0.314)")
    l2, = ax3.plot(ks_d, d22, "s-", color=C_V22, lw=2.5, ms=6.5, label="v2.2 ||Δh_k||/||h_{k-1}|| (Banach → 0.060)")
    ax3.axvline(5, color=C_GOLD, ls=":", lw=1.5, alpha=0.85)
    ax3.annotate("0.060\n(5.2× tighter)", xy=(8, 0.060), xytext=(6.1, 0.42),
                 arrowprops=dict(arrowstyle="->", color=C_V22, lw=1.4), fontsize=8.5, color=C_V22, fontweight="bold")
    ax3.set_xlabel("Loop Step k (k=1..8 contraction; K=1..12 ARC-Easy)")
    ax3.set_ylabel("Relative State Delta ||Δh_k|| / ||h_{k-1}||")
    ax3.set_ylim(0, 2.05)
    ax3.set_xlim(0.7, 12.4)
    ax3.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
    ax3.grid(True, alpha=0.4)

    ax3r = ax3.twinx()
    ae22 = [row["arc_easy_200_norm"] for row in s22]
    l3, = ax3r.plot(k22, ae22, "^-", color=C_PURP, lw=2.1, ms=5.8, label="v2.2 ARC-Easy-200 norm (%) K=1..12")
    ax3r.set_ylabel("ARC-Easy-200 Norm Acc (%)", color=C_PURP)
    ax3r.tick_params(axis="y", colors=C_PURP)
    ax3r.set_ylim(14, 27.5)
    ax3r.annotate("23.5% @ 36L", xy=(12, 23.5), xytext=(9.3, 25.4),
                  arrowprops=dict(arrowstyle="->", color=C_PURP, lw=1.3), fontsize=8.5, color=C_PURP, fontweight="bold")
    ax3.set_title("(c) Banach Contraction & Reasoning to 36L")

    lines = [l1, l2, l3]
    ax3.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.6, framealpha=0.92)

    plt.tight_layout()
    out_p = OUT_DIR / "fig5_v22_ortho_attnloop.png"
    plt.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
