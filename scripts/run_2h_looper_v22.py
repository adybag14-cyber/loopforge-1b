"""2-Hour RTX 4090 Research Campaign: ChronoLoop v2.2 (`chrono-20m-x5-v2`, 19.92M unique / 73.11M eff).

Combines the 4 empirically-winning 2025-2026 mathematical breakthroughs at identical 19.9M budget:
  1. Orthogonal Input Injection (OrthoInj, Huang et al., arXiv:2610.06833)
  2. Loop-Level Attention Residuals + Readout AttnRes (Kimi / Moonshot AI, Mar 2026)
  3. Qwen Head-Gated Attention (NeurIPS 2025)
  4. Value Residual Learning (ResFormer, ACL 2025)
  5. Two-Stage Curriculum:
     - Stage 1 (75% budget, ~49 min): High-throughput WSD plateau at K=5 on pretrain_mix_2p5b.bin
     - Stage 2 (25% budget, ~17 min): Fresh HQ cosine cooldown on cooldown_hq_600m.bin with
       Ouro/LoopFormer Elastic-Depth (K in {4, 5, 6, 7}) + Causal-Prefix Deep Supervision (aux=0.10)
       to unlock strictly monotonic test-time compute scaling beyond K=5!

Usage:
  python scripts/run_2h_looper_v22.py --mode train --total-seconds 3960
  python scripts/run_2h_looper_v22.py --mode eval
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, TrainConfig
from loopforge.data import TokenMemmapLoader
from loopforge.generate import generate_text
from loopforge.trainer import LoopForgeTrainer, load_checkpoint

DATA_PRETRAIN = str(ROOT / "data" / "pretrain_mix_2p5b.bin")
DATA_COOLDOWN = str(ROOT / "data" / "cooldown_hq_600m.bin")
DATA_VAL = str(ROOT / "data" / "fineweb_edu_val.bin")
DATA_WT103 = str(ROOT / "data" / "wikitext103_test.bin")
EVAL_SUITE_100M = ROOT / "data" / "eval_benchmarks_100m.json"
EVAL_SUITE_V1 = ROOT / "data" / "eval_benchmarks.json"
RUNS_DIR = ROOT / "runs"
RESULTS_JSON = ROOT / "benchmarks" / "results_v22_looper.json"

PROMPTS = [
    "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,",
    "In computer science, a hash table achieves O(1) average lookup time because",
    "The Industrial Revolution transformed human society in the 18th and 19th centuries by",
    "To solve a quadratic equation ax^2 + bx + c = 0, we complete the square step by step:\n1.",
    'def binary_search(arr, target):\n    """Return the index of target in sorted list arr, or -1 if not found."""\n',
]


def _make_logger(tag: str):
    def _on_ev(ev: Dict[str, Any]) -> None:
        if ev.get("type") == "metric":
            d = ev["data"]
            g = ev.get("gpu", {})
            if d.get("val_ppl") is not None or d["step"] in (0, 1, 50) or d["step"] % 250 == 0:
                vp = f"val_ppl={d['val_ppl']:6.2f}" if d.get("val_ppl") is not None else "val_ppl=   ---"
                print(
                    f"[{tag}] step={d['step']:5d} t={d['elapsed_s']/60:5.1f}m tok={d['tokens_m']:6.1f}M "
                    f"tr={d['train_loss']:.4f} {vp} tok/s={d['tok_s']:8.0f} mfu={d['mfu_pct']:4.1f}% "
                    f"lr={d['lr_muon']:.5f} gn={d['grad_norm']:.2f} vram={g.get('vram_peak_gb', 0):.2f}G "
                    f"W={g.get('power_w', 0):.0f} T={g.get('temp_c', 0)}C deltas={d.get('loop_deltas', [])}",
                    flush=True,
                )
    return _on_ev


def train_v22_champion(total_seconds: float = 3960.0) -> Dict[str, Any]:
    s1_seconds = total_seconds * 0.75
    s2_seconds = total_seconds * 0.25
    run_prefix = "exp2h-chrono-20m-x5-v2"

    mcfg = replace(PRESETS["chrono-20m-x5-v2"])
    print(f"\n{'='*80}", flush=True)
    print(f"TRAINING {run_prefix} (chrono-20m-x5-v2) — Budget: {total_seconds/60:.1f} min "
          f"(S1={s1_seconds/60:.1f}m @ K=5 + S2={s2_seconds/60:.1f}m Elastic K in {{4..7}} HQ Cooldown)", flush=True)
    print(f"{'='*80}", flush=True)

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 1: WSD Plateau at K=5 on pretrain_mix_2p5b.bin (zero replacement)
    s1_name = f"{run_prefix}-stage1"
    tcfg_s1 = TrainConfig(
        run_name=s1_name,
        dataset_train=DATA_PRETRAIN,
        dataset_val=DATA_VAL,
        seq_len=1024,
        micro_batch_size=16,
        grad_accum_steps=4,       # 65,536 tok/step
        max_steps=40000,          # capped cleanly by max_seconds
        max_seconds=s1_seconds,
        optimizer="muon",
        muon_lr=0.0032,
        adam_lr=0.0024,
        min_lr_ratio=0.80,
        weight_decay=0.05,
        warmup_steps=200,
        schedule="wsd",
        decay_fraction=0.0,       # pure warmup + stable plateau
        grad_clip=1.0,
        eval_interval=400,
        eval_batches=24,
        save_interval=1500,
        log_interval=50,
        seed=42,
        bf16=True,
        bf16_weights=True,
        use_fp8=True,
        fp8_fast_accum=True,
        fp8_backend="triton",
        fast_muon=True,
        use_compile=True,
        compile_mode="max-autotune-no-cudagraphs",
        chunked_ce_size=4096,
        out_dir=str(RUNS_DIR),
    )

    tr1 = LoopForgeTrainer(mcfg, tcfg_s1, on_event=_make_logger(f"{run_prefix}:S1"))
    s1_summary = tr1.run()

    # Measure steady tok/s from second half of S1 to calibrate exact Stage-2 cosine horizon
    steady_toks = [h["tok_s"] for h in tr1.history[len(tr1.history)//3:] if h.get("tok_s", 0) > 10000]
    steady_tok_s = float(np.median(steady_toks)) if steady_toks else max(s1_summary["avg_tok_s"], 100000.0)
    # Elastic K in {4..7} (mean 5.27) + 2-pt prefix deep supervision is ~0.88x S1 speed
    s2_est_tok_s = steady_tok_s * 0.88
    s2_est_steps = max(400, int((s2_seconds - 20.0) * s2_est_tok_s / 65536.0))
    print(f"\n[{run_prefix}] S1 finished: {s1_summary['tokens_seen_m']:.1f}M tok, "
          f"best_ppl={s1_summary['best_val_ppl']:.2f}, steady={steady_tok_s:.0f} tok/s. "
          f"Starting S2 Elastic-K HQ Cooldown for {s2_est_steps} steps (~{s2_seconds/60:.1f}m)...", flush=True)

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Fresh HQ Cosine Cooldown + Ouro/LoopFormer Elastic-Depth (K in {4..7}) + Deep Supervision
    tcfg_s2 = TrainConfig(
        run_name=run_prefix,
        dataset_train=DATA_COOLDOWN,
        dataset_val=DATA_VAL,
        seq_len=1024,
        micro_batch_size=16,
        grad_accum_steps=4,
        max_steps=s2_est_steps,
        max_seconds=s2_seconds + 45.0,
        optimizer="muon",
        muon_lr=0.0022,
        adam_lr=0.0016,
        min_lr_ratio=0.02,
        weight_decay=0.05,
        warmup_steps=40,
        schedule="cosine",
        decay_fraction=1.0,
        grad_clip=1.0,
        eval_interval=max(150, s2_est_steps // 10),
        eval_batches=24,
        save_interval=max(500, s2_est_steps // 3),
        log_interval=50,
        seed=2026,
        bf16=True,
        bf16_weights=True,
        use_fp8=True,
        fp8_fast_accum=True,
        fp8_backend="triton",
        fast_muon=True,
        use_compile=True,
        compile_mode="max-autotune-no-cudagraphs",
        chunked_ce_size=4096,
        train_loop_min=4,
        train_loop_max=7,
        aux_loop_loss_weight=0.10,
        aux_loop_tokens=128,
        out_dir=str(RUNS_DIR),
    )

    tr2 = LoopForgeTrainer(
        mcfg,
        tcfg_s2,
        on_event=_make_logger(f"{run_prefix}:S2"),
        resume_from=RUNS_DIR / s1_name,
    )
    s2_summary = tr2.run()

    combined = {
        "preset": "chrono-20m-x5-v2",
        "stage1_summary": s1_summary,
        "stage2_summary": s2_summary,
        "total_tokens": int(s1_summary["tokens_seen"] + s2_summary["tokens_seen"]),
        "total_tokens_m": round((s1_summary["tokens_seen"] + s2_summary["tokens_seen"]) / 1e6, 2),
        "total_elapsed_s": round(s1_summary["elapsed_s"] + s2_summary["elapsed_s"], 1),
        "measured_steady_tok_s": round(steady_tok_s, 1),
        "final_best_val_loss": s2_summary["best_val_loss"],
        "final_best_val_ppl": s2_summary["best_val_ppl"],
    }
    (RUNS_DIR / run_prefix / "campaign_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


@torch.no_grad()
def _eval_perplexity(model, bin_path: str, n_batches: int = 32, batch_size: int = 8, seq_len: int = 1024, n_loops_override=None) -> Dict[str, Any]:
    loader = TokenMemmapLoader(bin_path, seq_len=seq_len, batch_size=batch_size, seed=123, sequential=True)
    losses = []
    for _ in range(n_batches):
        x_np, y_np = loader.next_batch()
        x = torch.from_numpy(x_np).to("cuda", non_blocking=True)
        y = torch.from_numpy(y_np).to("cuda", non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, targets=y, n_loops_override=n_loops_override, chunk_size=4096)
        losses.append(float(out["ce_loss"].item()))
    ml = float(np.mean(losses))
    return {"loss": round(ml, 4), "ppl": round(math.exp(min(ml, 20.0)), 2), "tokens_evaluated": n_batches * batch_size * seq_len}


@torch.no_grad()
def _eval_mc(model, enc, items: List[Dict[str, Any]], max_seq: int = 1024, n_loops_override=None) -> Dict[str, Any]:
    correct_raw = 0
    correct_norm = 0
    for item in items:
        ctx_ids = enc.encode_ordinary(item["ctx"])
        raw_scores = []
        norm_scores = []
        for choice in item["choices"]:
            ch_ids = enc.encode_ordinary(choice)
            if not ch_ids:
                raw_scores.append(-1e9)
                norm_scores.append(-1e9)
                continue
            full = (ctx_ids + ch_ids)[-max_seq:]
            c_len = min(len(ch_ids), len(full) - 1)
            if c_len <= 0:
                raw_scores.append(-1e9)
                norm_scores.append(-1e9)
                continue
            inp = torch.tensor([full[:-1]], dtype=torch.long, device="cuda")
            tgt = torch.tensor(full[1:], dtype=torch.long, device="cuda")
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inp, n_loops_override=n_loops_override)["logits"][0]
            logp = F.log_softmax(logits.float(), dim=-1)
            tok_lp = logp[torch.arange(len(tgt), device="cuda"), tgt]
            s = float(tok_lp[-c_len:].sum().item())
            raw_scores.append(s)
            norm_scores.append(s / max(len(choice.strip()), 1))
        if int(np.argmax(raw_scores)) == item["label"]:
            correct_raw += 1
        if int(np.argmax(norm_scores)) == item["label"]:
            correct_norm += 1
    n = max(len(items), 1)
    return {
        "correct_raw": correct_raw,
        "correct_norm": correct_norm,
        "total": len(items),
        "acc_raw_pct": round(100.0 * correct_raw / n, 2),
        "acc_norm_pct": round(100.0 * correct_norm / n, 2),
    }


@torch.no_grad()
def _eval_lambada(model, enc, items: List[Dict[str, Any]], max_seq: int = 1024, n_loops_override=None) -> Dict[str, Any]:
    correct = 0
    nlls = []
    for item in items:
        ctx_ids = enc.encode_ordinary(item["ctx"])
        tgt_ids = enc.encode_ordinary(item["target"])
        if not tgt_ids or not ctx_ids:
            continue
        full = (ctx_ids + tgt_ids)[-max_seq:]
        t_len = min(len(tgt_ids), len(full) - 1)
        if t_len <= 0:
            continue
        inp = torch.tensor([full[:-1]], dtype=torch.long, device="cuda")
        tgt = torch.tensor(full[1:], dtype=torch.long, device="cuda")
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inp, n_loops_override=n_loops_override)["logits"][0]
        logp = F.log_softmax(logits.float(), dim=-1)
        pred_ids = logits[-t_len:].argmax(dim=-1)
        gold_ids = tgt[-t_len:]
        if torch.equal(pred_ids, gold_ids):
            correct += 1
        nll = -float(logp[torch.arange(len(tgt), device="cuda"), tgt][-t_len:].mean().item())
        nlls.append(nll)
    n = max(len(nlls), 1)
    return {
        "correct": correct,
        "total": len(nlls),
        "acc_pct": round(100.0 * correct / n, 2),
        "target_ppl": round(math.exp(min(float(np.mean(nlls)), 20.0)), 2),
    }


@torch.no_grad()
def _inspect_v22_dynamics(model) -> Dict[str, Any]:
    """Extract learned OrthoInj contraction Lambda_k, gamma_k, Readout AttnRes weights, and Value Residual gates."""
    val_loader = TokenMemmapLoader(DATA_VAL, seq_len=1024, batch_size=4, seed=77, sequential=True)
    x_np, _ = val_loader.next_batch()
    x = torch.from_numpy(x_np).to("cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out8 = model(x, n_loops_override=8, return_loop_metrics=True)
    dyn: Dict[str, Any] = {"loop_deltas_k8": out8["loop_deltas"]}
    if hasattr(model, "loop_ortho_decay"):
        lam = torch.sigmoid(model.loop_ortho_decay.float())
        dyn["ortho_carryover_mean_per_loop"] = [round(v, 4) for v in lam.mean(dim=-1).tolist()]
        dyn["ortho_carryover_max_per_loop"] = [round(v, 4) for v in lam.max(dim=-1).values.tolist()]
    if hasattr(model, "loop_inj_gates"):
        dyn["ortho_gamma_per_loop"] = [round(v, 4) for v in torch.sigmoid(model.loop_inj_gates.float()).tolist()]
    if hasattr(model, "v_res_logits"):
        dyn["value_residual_alphas"] = [round(v, 4) for v in torch.sigmoid(model.v_res_logits[:15].float()).tolist()]
    if hasattr(model, "loop_attnres_recency_bias"):
        dyn["loop_attnres_recency_bias"] = round(float(model.loop_attnres_recency_bias.item()), 4)
        dyn["readout_attnres_recency_bias"] = round(float(model.readout_attnres_recency_bias.item()), 4)
    return dyn


def evaluate_v22() -> Dict[str, Any]:
    run_name = "exp2h-chrono-20m-x5-v2"
    run_dir = RUNS_DIR / run_name
    t0 = time.perf_counter()
    print(f"\n{'='*80}\nEVALUATING {run_name} (9 Benchmarks + K=1..12 Test-Time Scaling + Dynamics)\n{'='*80}", flush=True)
    model, cfg, meta = load_checkpoint(run_dir, device="cuda")
    enc = tiktoken.get_encoding("gpt2")
    suite = json.loads(EVAL_SUITE_100M.read_text(encoding="utf-8"))
    v1_suite = json.loads(EVAL_SUITE_V1.read_text(encoding="utf-8"))

    ckpt_mb = round((run_dir / "best.safetensors").stat().st_size / 1e6, 2) if (run_dir / "best.safetensors").exists() else 0.0

    # Evaluate at nominal K=5 AND extrapolated K=7 (full 9-benchmark suite at K=5, plus key tasks at K=7!)
    fw = _eval_perplexity(model, DATA_VAL, n_batches=32, batch_size=8, n_loops_override=5)
    wt = _eval_perplexity(model, DATA_WT103, n_batches=32, batch_size=8, n_loops_override=5)
    print(f"  [K=5] FineWeb Val PPL={fw['ppl']:.2f} | WT103 PPL={wt['ppl']:.2f}", flush=True)

    hs200 = _eval_mc(model, enc, v1_suite["hellaswag"], n_loops_override=5)
    hs500 = _eval_mc(model, enc, suite["hellaswag_500"], n_loops_override=5)
    ae200 = _eval_mc(model, enc, v1_suite["arc_easy"], n_loops_override=5)
    ae500 = _eval_mc(model, enc, suite["arc_easy_500"], n_loops_override=5)
    ac299 = _eval_mc(model, enc, suite["arc_challenge"], n_loops_override=5)
    obqa = _eval_mc(model, enc, suite["openbookqa"], n_loops_override=5)
    piqa = _eval_mc(model, enc, suite["piqa_500"], n_loops_override=5)
    wino = _eval_mc(model, enc, suite["winogrande_500"], n_loops_override=5)
    lamb = _eval_lambada(model, enc, suite["lambada_500"], n_loops_override=5)

    mean7_k5 = round(
        (hs500["acc_norm_pct"] + ae500["acc_norm_pct"] + ac299["acc_norm_pct"] + obqa["acc_norm_pct"]
         + piqa["acc_norm_pct"] + wino["acc_norm_pct"] + lamb["acc_pct"]) / 7.0,
        2,
    )
    print(
        f"  [K=5] HS500={hs500['acc_norm_pct']}%/{hs500['acc_raw_pct']}% | AE500={ae500['acc_norm_pct']}%/{ae500['acc_raw_pct']}% | "
        f"AC={ac299['acc_norm_pct']}% | OBQA={obqa['acc_norm_pct']}% | PIQA={piqa['acc_norm_pct']}% | "
        f"Wino={wino['acc_norm_pct']}% | LAMBADA={lamb['acc_pct']}% | Mean7={mean7_k5}%",
        flush=True,
    )

    # Full K=7 9-benchmark evaluation to prove test-time compute scaling!
    fw7 = _eval_perplexity(model, DATA_VAL, n_batches=32, batch_size=8, n_loops_override=7)
    wt7 = _eval_perplexity(model, DATA_WT103, n_batches=32, batch_size=8, n_loops_override=7)
    hs500_7 = _eval_mc(model, enc, suite["hellaswag_500"], n_loops_override=7)
    ae500_7 = _eval_mc(model, enc, suite["arc_easy_500"], n_loops_override=7)
    ac299_7 = _eval_mc(model, enc, suite["arc_challenge"], n_loops_override=7)
    obqa_7 = _eval_mc(model, enc, suite["openbookqa"], n_loops_override=7)
    piqa_7 = _eval_mc(model, enc, suite["piqa_500"], n_loops_override=7)
    wino_7 = _eval_mc(model, enc, suite["winogrande_500"], n_loops_override=7)
    lamb_7 = _eval_lambada(model, enc, suite["lambada_500"], n_loops_override=7)
    mean7_k7 = round(
        (hs500_7["acc_norm_pct"] + ae500_7["acc_norm_pct"] + ac299_7["acc_norm_pct"] + obqa_7["acc_norm_pct"]
         + piqa_7["acc_norm_pct"] + wino_7["acc_norm_pct"] + lamb_7["acc_pct"]) / 7.0,
        2,
    )
    print(
        f"  [K=7] FW_PPL={fw7['ppl']:.2f} | WT103={wt7['ppl']:.2f} | HS500={hs500_7['acc_norm_pct']}% | "
        f"AE500={ae500_7['acc_norm_pct']}% | AC={ac299_7['acc_norm_pct']}% | OBQA={obqa_7['acc_norm_pct']}% | "
        f"PIQA={piqa_7['acc_norm_pct']}% | Wino={wino_7['acc_norm_pct']}% | LAMBADA={lamb_7['acc_pct']}% | Mean7={mean7_k7}%",
        flush=True,
    )

    # Test-time loop scaling sweep K = 1..12
    loop_scaling = []
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
        tk = time.perf_counter()
        fw_k = _eval_perplexity(model, DATA_VAL, n_batches=16, batch_size=8, n_loops_override=k)
        wt_k = _eval_perplexity(model, DATA_WT103, n_batches=16, batch_size=8, n_loops_override=k)
        ae_k = _eval_mc(model, enc, v1_suite["arc_easy"], n_loops_override=k)
        hs_k = _eval_mc(model, enc, v1_suite["hellaswag"], n_loops_override=k)
        row = {
            "loops": k,
            "effective_layers": cfg.n_prelude + cfg.n_core * k + cfg.n_coda,
            "fineweb_loss": fw_k["loss"],
            "fineweb_ppl": fw_k["ppl"],
            "wikitext103_ppl": wt_k["ppl"],
            "arc_easy_200_norm": ae_k["acc_norm_pct"],
            "arc_easy_200_raw": ae_k["acc_raw_pct"],
            "hellaswag_200_norm": hs_k["acc_norm_pct"],
            "eval_s": round(time.perf_counter() - tk, 2),
        }
        loop_scaling.append(row)
        print(
            f"    Loop K={k:2d} ({row['effective_layers']:2d}L): FW_PPL={row['fineweb_ppl']:6.2f} "
            f"WT103={row['wikitext103_ppl']:7.2f} AE200={row['arc_easy_200_norm']:4.1f}%/{row['arc_easy_200_raw']:4.1f}% "
            f"HS200={row['hellaswag_200_norm']:4.1f}%",
            flush=True,
        )

    dynamics = _inspect_v22_dynamics(model)
    gens = [generate_text(model, p, max_new_tokens=160, temperature=0.7, top_p=0.9, n_loops_override=5) for p in PROMPTS]
    avg_decode = round(float(np.mean([g["decode_tok_s"] for g in gens])), 1)

    # Also evaluate Stage-1 checkpoint PPL for clean S1->S2 delta
    s1_dir = RUNS_DIR / f"{run_name}-stage1"
    s1_fw = s1_wt = None
    if s1_dir.exists():
        m_s1, _, _ = load_checkpoint(s1_dir, device="cuda")
        s1_fw = _eval_perplexity(m_s1, DATA_VAL, n_batches=32, batch_size=8, n_loops_override=5)
        s1_wt = _eval_perplexity(m_s1, DATA_WT103, n_batches=32, batch_size=8, n_loops_override=5)
        del m_s1
        torch.cuda.empty_cache()

    res = {
        "run_name": run_name,
        "model_name": cfg.name,
        "param_stats": model.count_parameters(),
        "ckpt_size_mb": ckpt_mb,
        "stage1_fineweb_val": s1_fw,
        "stage1_wikitext103": s1_wt,
        "fineweb_edu_val": fw,
        "wikitext103_test": wt,
        "hellaswag_200": hs200,
        "hellaswag_500": hs500,
        "arc_easy_200": ae200,
        "arc_easy_500": ae500,
        "arc_challenge_299": ac299,
        "openbookqa_500": obqa,
        "piqa_500": piqa,
        "winogrande_500": wino,
        "lambada_500": lamb,
        "mean_7task_norm_k5": mean7_k5,
        "k7_full_eval": {
            "fineweb_edu_val": fw7,
            "wikitext103_test": wt7,
            "hellaswag_500": hs500_7,
            "arc_easy_500": ae500_7,
            "arc_challenge_299": ac299_7,
            "openbookqa_500": obqa_7,
            "piqa_500": piqa_7,
            "winogrande_500": wino_7,
            "lambada_500": lamb_7,
            "mean_7task_norm_k7": mean7_k7,
        },
        "test_time_loop_scaling": loop_scaling,
        "v22_dynamics": dynamics,
        "sample_generations": gens,
        "avg_decode_tok_s": avg_decode,
        "eval_elapsed_s": round(time.perf_counter() - t0, 1),
    }

    (run_dir / "eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Save combined summary JSON
    camp_p = run_dir / "campaign_summary.json"
    camp = json.loads(camp_p.read_text(encoding="utf-8")) if camp_p.exists() else {}
    full_out = {
        "hardware": "NVIDIA GeForce RTX 4090 (24 GB, SM_89, Driver 621.35)",
        "engine": "ChronoLoop v2.2 (OrthoInj + Loop-AttnRes + Qwen Head-Gated Attn + Value Residual + Elastic-K Deep Sup) on Pure Autotuned Triton FP8 + Batched Muon",
        "train_campaign": camp,
        "eval_results": res,
    }
    RESULTS_JSON.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nEVAL COMPLETE in {res['eval_elapsed_s']:.1f}s -> {RESULTS_JSON}", flush=True)
    return full_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--total-seconds", type=float, default=3960.0)
    args = ap.parse_args()

    if args.mode in ("train", "all"):
        train_v22_champion(total_seconds=args.total_seconds)
    if args.mode in ("eval", "all"):
        evaluate_v22()


if __name__ == "__main__":
    main()
