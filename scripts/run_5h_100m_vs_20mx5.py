"""5-Hour RTX 4090 Research Campaign: 100M Dense vs 20M×5 Looped Transformer (Pure Triton FP8 + Batched Muon).

Equal-compute (2.20h each = 4.40h pure training) head-to-head comparison:
  - dense-100m    (101.06M unique / 101.06M effective, d=768, 15L×1, E=128, 105 Triton FP8 layers)
  - chrono-20m-x5 ( 19.89M unique /  73.01M effective, d=640,  3L×5, E=128, exact 5.08x param compression)

Identical 2-stage zero-replacement curriculum:
  - Stage 1 (80% of budget = 1.76h = 6,336s): WSD stable plateau on pretrain_mix_2p5b.bin (2.5B unique tokens)
  - Stage 2 (20% of budget = 0.44h = 1,584s): Dynamic step-matched cosine cooldown (1.0x -> 0.02x LR) on
    cooldown_hq_600m.bin (600M unseen balanced FineWeb-Edu HQ + Cosmopedia-v2 + FineMath-3plus tokens)

Comprehensive evaluation suite:
  - Perplexity: FineWeb-Edu Held-Out Val (262K tok), WikiText-103 Test (262K tok)
  - Zero-shot MCQA: HellaSwag-500 (+200), ARC-Easy-500 (+200), ARC-Challenge-299, OpenBookQA-500,
    PIQA-500, WinoGrande-500
  - Zero-shot Cloze: LAMBADA-OpenAI-500 (exact last-word accuracy + target PPL)
  - Test-Time Loop Compute Scaling on chrono-20m-x5: K = 1..10 (PPL) & K = 1..8 (ARC-Easy-200 + HellaSwag-200)
  - Loop gate / residual scale & hidden-state contraction diagnostics + KV-cached decode benchmark + sample generations
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, TrainConfig
from loopforge.evaluate import eval_mcqa_benchmark, eval_perplexity
from loopforge.generate import generate_text
from loopforge.trainer import LoopForgeTrainer, load_checkpoint, query_gpu_telemetry


def make_printer(tag: str):
    def _cb(ev: Dict[str, Any]):
        t = ev.get("type")
        if t == "metric":
            d = ev["data"]
            if d["step"] <= 2 or d["step"] % 200 == 0 or d.get("val_loss") is not None:
                vl = d.get("val_loss")
                vp = d.get("val_ppl")
                v = f" | val={vl:.4f} (PPL {vp:.2f})" if vl is not None else ""
                gpu = ev.get("gpu") or {}
                tc = gpu.get("temp_c", 0)
                pw = gpu.get("power_w", 0.0)
                ld = d.get("loop_deltas") or []
                ld_s = f" | dh={[round(x,2) for x in ld]}" if len(ld) > 1 else ""
                print(
                    f"[{tag}] step {d['step']:5d} ({d['tokens_m']:7.2f}M tok, {d['elapsed_s']/60.0:5.1f}m) | "
                    f"tr={d['train_loss']:.4f}{v} | {d['tok_s']:7.0f} t/s | lr={d['lr_muon']:.5f} | gn={d['grad_norm']:.2f} | {tc}C {pw:.0f}W{ld_s}",
                    flush=True,
                )
        elif t == "done":
            s = ev["summary"]
            print(
                f"\n=== DONE [{tag}] {s['tokens_seen_m']:.2f}M tok in {s['elapsed_s']/60.0:.1f} min "
                f"({s['avg_tok_s']:.0f} t/s, VRAM {s['peak_vram_gb']:.2f}GB) | "
                f"best_val={s['best_val_loss']:.4f} (PPL {s['best_val_ppl']:.2f}) ===\n",
                flush=True,
            )
    return _cb


def train_two_stage(preset_name: str, total_seconds: float, stage1_frac: float = 0.80) -> Dict[str, Any]:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    s1_seconds = round(total_seconds * stage1_frac, 1)
    s2_seconds = round(total_seconds * (1.0 - stage1_frac), 1)

    mcfg = copy.deepcopy(PRESETS[preset_name])
    mcfg.grad_checkpointing = False
    s1_name = f"exp5h-{preset_name}-stage1"
    s2_name = f"exp5h-{preset_name}"

    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # Stage 1: WSD Stable Plateau on 2.5B unique multi-domain corpus
    tcfg1 = TrainConfig(
        run_name=s1_name,
        dataset_train=str(data_dir / "pretrain_mix_2p5b.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        seq_len=1024,
        micro_batch_size=16,
        grad_accum_steps=4,          # 65,536 tok/step
        max_steps=40000,             # Wall-clock capped by max_seconds
        max_seconds=s1_seconds,
        optimizer="muon",
        muon_lr=0.004,
        adam_lr=0.003,
        min_lr_ratio=0.05,
        weight_decay=0.05,
        warmup_steps=120,
        schedule="wsd",
        decay_fraction=0.0,          # Pure stable plateau in Stage 1
        grad_clip=1.0,
        eval_interval=400,           # Every 26.2M tokens
        eval_batches=24,
        save_interval=2000,
        log_interval=50,
        seed=20261204,
        bf16=True,
        bf16_weights=True,
        use_fp8=True,
        fp8_fast_accum=True,
        fp8_backend="triton",        # Pure autotuned Triton FP8 (FP32-acc)
        fast_muon=True,              # Shape-batched bmm Muon + fused Split-FP32 AdamW
        use_compile=True,
        compile_mode="max-autotune-no-cudagraphs",
        chunked_ce_size=16384,
        out_dir=str(runs_dir),
    )

    print(
        f"\n>>> [{preset_name}] LAUNCHING STAGE 1 PLATEAU ({s1_seconds/60:.1f} min) | "
        f"fp8=triton | fast_muon=True | 65,536 tok/step",
        flush=True,
    )
    tr1 = LoopForgeTrainer(mcfg, tcfg1, on_event=make_printer(s1_name))
    sum1 = tr1.run()

    # Compute exact Stage 2 step budget from Stage 1's live steady-state throughput so cosine cooldown hits exact min_lr!
    steady_ts = [h["tok_s"] for h in tr1.history if h["step"] >= 100 and h["tok_s"] > 0]
    measured_tok_s = float(np.median(steady_ts)) if steady_ts else float(sum1["avg_tok_s"])
    # Reserve ~15s for compile warmup & evals inside Stage 2
    s2_steps = max(200, int(max(s2_seconds - 18.0, 60.0) * measured_tok_s / 65536))
    # Cap so we never exceed cooldown_hq_600m.bin's 600M tokens (zero repetition!)
    s2_steps = min(s2_steps, int(595_000_000 // 65536))

    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # Stage 2: Fresh Balanced HQ Cosine Cooldown (1.0x -> 0.02x LR)
    tcfg2 = TrainConfig(
        run_name=s2_name,
        dataset_train=str(data_dir / "cooldown_hq_600m.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        seq_len=1024,
        micro_batch_size=16,
        grad_accum_steps=4,          # 65,536 tok/step
        max_steps=s2_steps,
        max_seconds=s2_seconds + 45.0,  # Hard safety guard; primary termination is exact cosine completion!
        optimizer="muon",
        muon_lr=0.004,
        adam_lr=0.003,
        min_lr_ratio=0.02,           # Smooth cosine down to 0.00008 / 0.00006
        weight_decay=0.05,
        warmup_steps=40,
        schedule="cosine",
        decay_fraction=1.0,
        grad_clip=1.0,
        eval_interval=max(100, s2_steps // 10),
        eval_batches=32,
        save_interval=max(500, s2_steps // 3),
        log_interval=50,
        seed=20261205,
        bf16=True,
        bf16_weights=True,
        use_fp8=True,
        fp8_fast_accum=True,
        fp8_backend="triton",
        fast_muon=True,
        use_compile=True,
        compile_mode="max-autotune-no-cudagraphs",
        chunked_ce_size=16384,
        out_dir=str(runs_dir),
    )

    print(
        f"\n>>> [{preset_name}] LAUNCHING STAGE 2 FRESH HQ COOLDOWN ({s2_steps} steps ≈ {s2_steps*65536/1e6:.1f}M tok, "
        f"est {s2_seconds/60:.1f} min at {measured_tok_s:.0f} t/s) | resume={s1_name}",
        flush=True,
    )
    tr2 = LoopForgeTrainer(mcfg, tcfg2, on_event=make_printer(s2_name), resume_from=runs_dir / s1_name)
    sum2 = tr2.run()

    combined = {
        "preset": preset_name,
        "stage1_summary": sum1,
        "stage2_summary": sum2,
        "total_tokens": int(sum1["tokens_seen"] + sum2["tokens_seen"]),
        "total_tokens_m": round((sum1["tokens_seen"] + sum2["tokens_seen"]) / 1e6, 2),
        "total_elapsed_s": round(sum1["elapsed_s"] + sum2["elapsed_s"], 1),
        "measured_steady_tok_s": round(measured_tok_s, 1),
        "final_best_val_loss": sum2["best_val_loss"],
        "final_best_val_ppl": sum2["best_val_ppl"],
    }
    (runs_dir / s2_name / "campaign_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


@torch.no_grad()
def eval_lambada(
    model,
    items: List[Dict[str, str]],
    n_loops_override: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Zero-shot LAMBADA exact last-word accuracy and target-word perplexity."""
    enc = tiktoken.get_encoding("gpt2")
    dev = torch.device(device)
    correct = 0
    total = 0
    nll_sum = 0.0
    tok_count = 0
    for it in items:
        ctx_ids = enc.encode_ordinary(it["ctx"])
        tgt_ids = enc.encode_ordinary(it["target"])
        if not ctx_ids or not tgt_ids:
            continue
        full = (ctx_ids + tgt_ids)[-model.cfg.max_seq_len :]
        tlen = min(len(tgt_ids), len(full) - 1)
        if tlen <= 0:
            continue
        x = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
        y = torch.tensor([full[1:]], dtype=torch.long, device=dev)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x, n_loops_override=n_loops_override)["logits"]
        t_logits = logits[0, -tlen:, :].float()
        t_targets = y[0, -tlen:]
        preds = t_logits.argmax(dim=-1)
        if torch.equal(preds, t_targets):
            correct += 1
        lp = F.log_softmax(t_logits, dim=-1).gather(-1, t_targets.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(-lp.sum().item())
        tok_count += tlen
        total += 1
    mean_nll = nll_sum / max(tok_count, 1)
    return {
        "correct": correct,
        "total": total,
        "acc_pct": round(100.0 * correct / max(total, 1), 2),
        "target_ppl": round(math.exp(min(mean_nll, 20.0)), 2),
    }


def evaluate_model_comprehensive(run_name: str) -> Dict[str, Any]:
    data_dir = ROOT / "data"
    run_dir = ROOT / "runs" / run_name
    t0 = time.perf_counter()
    model, mcfg, meta = load_checkpoint(run_dir, device="cuda")

    ev_path = data_dir / "eval_benchmarks_100m.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))

    print(f"\n=== COMPREHENSIVE EVAL: {run_name} ({mcfg.name}) ===", flush=True)
    res: Dict[str, Any] = {
        "run_name": run_name,
        "model_name": mcfg.name,
        "param_stats": model.count_parameters(),
        "ckpt_size_mb": round((run_dir / "best.safetensors").stat().st_size / 1e6, 2)
        if (run_dir / "best.safetensors").exists() else 0.0,
        "fineweb_edu_val": eval_perplexity(model, data_dir / "fineweb_edu_val.bin", batch_size=8, max_batches=32, device="cuda"),
        "wikitext103_test": eval_perplexity(model, data_dir / "wikitext103_test.bin", batch_size=8, max_batches=32, device="cuda"),
    }
    print(f"  FineWeb Val PPL: {res['fineweb_edu_val']['ppl']} | WikiText-103 PPL: {res['wikitext103_test']['ppl']}", flush=True)

    # Zero-shot MCQA benchmarks (both 200-item v1-parity slice & full 500-item sets!)
    if ev.get("hellaswag_500"):
        res["hellaswag_200"] = eval_mcqa_benchmark(model, ev["hellaswag_500"][:200], device="cuda")
        res["hellaswag_500"] = eval_mcqa_benchmark(model, ev["hellaswag_500"], device="cuda")
        print(f"  HellaSwag-500: norm={res['hellaswag_500']['acc_norm_pct']}% raw={res['hellaswag_500']['acc_raw_pct']}%", flush=True)
    if ev.get("arc_easy_500"):
        res["arc_easy_200"] = eval_mcqa_benchmark(model, ev["arc_easy_500"][:200], device="cuda")
        res["arc_easy_500"] = eval_mcqa_benchmark(model, ev["arc_easy_500"], device="cuda")
        print(f"  ARC-Easy-500:  norm={res['arc_easy_500']['acc_norm_pct']}% raw={res['arc_easy_500']['acc_raw_pct']}%", flush=True)
    if ev.get("arc_challenge"):
        res["arc_challenge_299"] = eval_mcqa_benchmark(model, ev["arc_challenge"], device="cuda")
        print(f"  ARC-Chal-299:  norm={res['arc_challenge_299']['acc_norm_pct']}% raw={res['arc_challenge_299']['acc_raw_pct']}%", flush=True)
    if ev.get("openbookqa"):
        res["openbookqa_500"] = eval_mcqa_benchmark(model, ev["openbookqa"], device="cuda")
        print(f"  OpenBookQA-500:norm={res['openbookqa_500']['acc_norm_pct']}% raw={res['openbookqa_500']['acc_raw_pct']}%", flush=True)
    if ev.get("piqa_500"):
        res["piqa_500"] = eval_mcqa_benchmark(model, ev["piqa_500"], device="cuda")
        print(f"  PIQA-500:      norm={res['piqa_500']['acc_norm_pct']}% raw={res['piqa_500']['acc_raw_pct']}%", flush=True)
    if ev.get("winogrande_500"):
        res["winogrande_500"] = eval_mcqa_benchmark(model, ev["winogrande_500"], device="cuda")
        print(f"  WinoGrande-500:norm={res['winogrande_500']['acc_norm_pct']}% raw={res['winogrande_500']['acc_raw_pct']}%", flush=True)
    if ev.get("lambada_500"):
        res["lambada_500"] = eval_lambada(model, ev["lambada_500"], device="cuda")
        print(f"  LAMBADA-500:   acc={res['lambada_500']['acc_pct']}% target_ppl={res['lambada_500']['target_ppl']}", flush=True)

    # Test-Time Compute / Loop Scaling + Internal Dynamics for looped models
    if mcfg.n_loops > 1:
        loop_grid = [1, 2, 3, 4, 5, 6, 7, 8, 10]
        tt_rows = []
        for k in loop_grid:
            tk0 = time.perf_counter()
            fw_k = eval_perplexity(model, data_dir / "fineweb_edu_val.bin", batch_size=8, max_batches=16, n_loops_override=k, device="cuda")
            wt_k = eval_perplexity(model, data_dir / "wikitext103_test.bin", batch_size=8, max_batches=16, n_loops_override=k, device="cuda")
            row = {
                "loops": k,
                "effective_layers": mcfg.n_prelude + k * mcfg.n_core + mcfg.n_coda,
                "fineweb_loss": fw_k["loss"],
                "fineweb_ppl": fw_k["ppl"],
                "wikitext103_ppl": wt_k["ppl"],
                "eval_s": round(time.perf_counter() - tk0, 2),
            }
            if k <= 8 and ev.get("arc_easy_500") and ev.get("hellaswag_500"):
                arc_k = eval_mcqa_benchmark(model, ev["arc_easy_500"][:200], n_loops_override=k, device="cuda")
                hs_k = eval_mcqa_benchmark(model, ev["hellaswag_500"][:200], n_loops_override=k, device="cuda")
                row["arc_easy_200_norm"] = arc_k["acc_norm_pct"]
                row["arc_easy_200_raw"] = arc_k["acc_raw_pct"]
                row["hellaswag_200_norm"] = hs_k["acc_norm_pct"]
            tt_rows.append(row)
            print(f"  [Test-Time K={k:2d} ({row['effective_layers']:2d}L)] FW_PPL={row['fineweb_ppl']:6.2f} | WT103_PPL={row['wikitext103_ppl']:6.2f} | ARC200={row.get('arc_easy_200_raw','-')}", flush=True)
        res["test_time_loop_scaling"] = tt_rows

        # Extract learned loop gates & per-loop residual scales
        dyn: Dict[str, Any] = {}
        if hasattr(model, "loop_inj_gates"):
            dyn["inj_gate_sigmoids"] = [round(float(torch.sigmoid(g).item()), 4) for g in model.loop_inj_gates.detach().float()]
        if hasattr(model, "loop_attn_scales"):
            dyn["attn_scales"] = [[round(float(v), 4) for v in row] for row in model.loop_attn_scales.detach().float().tolist()]
        if hasattr(model, "loop_mlp_scales"):
            dyn["mlp_scales"] = [[round(float(v), 4) for v in row] for row in model.loop_mlp_scales.detach().float().tolist()]
        # Measure exact per-loop hidden-state contraction on held-out FineWeb Val batch
        from loopforge.data import TokenMemmapLoader
        vl = TokenMemmapLoader(data_dir / "fineweb_edu_val.bin", seq_len=1024, batch_size=8, sequential=True)
        x_np, y_np = vl.next_batch()
        x = torch.from_numpy(x_np).to("cuda")
        y = torch.from_numpy(y_np).to("cuda")
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            o5 = model(x, targets=y, return_loop_metrics=True, chunk_size=4096)
            o8 = model(x, targets=y, n_loops_override=8, return_loop_metrics=True, chunk_size=4096)
        dyn["loop_deltas_k5"] = o5["loop_deltas"]
        dyn["loop_deltas_k8"] = o8["loop_deltas"]
        res["loop_dynamics"] = dyn

    # Sample generations & live KV decode throughput
    prompts = [
        "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,",
        "In computer science, a hash table achieves O(1) average lookup time because",
        "The Industrial Revolution transformed human society in the 18th and 19th centuries by",
        "To solve a quadratic equation ax^2 + bx + c = 0, we complete the square step by step:\n1.",
        "def binary_search(arr, target):\n    \"\"\"Return the index of target in sorted list arr, or -1 if not found.\"\"\"\n",
    ]
    res["sample_generations"] = [
        generate_text(model, p, max_new_tokens=160, temperature=0.65, top_p=0.9, repetition_penalty=1.08)
        for p in prompts
    ]
    res["avg_decode_tok_s"] = round(float(np.mean([g["decode_tok_s"] for g in res["sample_generations"]])), 1)
    res["eval_elapsed_s"] = round(time.perf_counter() - t0, 1)

    (run_dir / "eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["all", "dense", "looper", "eval"], default="all")
    p.add_argument("--per-model-seconds", type=float, default=7920.0, help="2.20h = 7,920s per model (4.40h total train)")
    args = p.parse_args()

    out_p = ROOT / "benchmarks" / "results_100m_vs_20mx5.json"
    t_all = time.perf_counter()
    summary_all: Dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    summary_all.update({
        "hardware": "NVIDIA GeForce RTX 4090 (24 GB, SM_89, Driver 621.35)",
        "engine": "Autotuned Triton FP8 (E4M3 fwd / E5M2 bwd, strict FP32-acc) + Shape-Batched Muon + Split-FP32 Kahan AdamW",
        "per_model_budget_s": args.per_model_seconds,
    })

    if args.mode in ("all", "dense"):
        summary_all["dense_100m_train"] = train_two_stage("dense-100m", args.per_model_seconds)
    if args.mode in ("all", "looper"):
        summary_all["chrono_20m_x5_train"] = train_two_stage("chrono-20m-x5", args.per_model_seconds)
    if args.mode in ("all", "eval"):
        summary_all["dense_100m_eval"] = evaluate_model_comprehensive("exp5h-dense-100m")
        summary_all["chrono_20m_x5_eval"] = evaluate_model_comprehensive("exp5h-chrono-20m-x5")
        # Also evaluate Stage-1 milestones on FineWeb Val + WikiText-103 to quantify Stage-2 HQ cooldown impact!
        for s1 in ("exp5h-dense-100m-stage1", "exp5h-chrono-20m-x5-stage1"):
            if (ROOT / "runs" / s1 / "best.safetensors").exists():
                m, mc, _ = load_checkpoint(ROOT / "runs" / s1, device="cuda")
                summary_all[f"{s1}_ppl"] = {
                    "fineweb_edu_val": eval_perplexity(m, ROOT / "data" / "fineweb_edu_val.bin", batch_size=8, max_batches=32, device="cuda"),
                    "wikitext103_test": eval_perplexity(m, ROOT / "data" / "wikitext103_test.bin", batch_size=8, max_batches=32, device="cuda"),
                }
                del m
                torch.cuda.empty_cache()

    summary_all[f"{args.mode}_wall_s"] = round(time.perf_counter() - t_all, 1)
    out_p.write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
    print(f"\n=== CAMPAIGN MODE [{args.mode}] RESULTS SAVED -> {out_p} ({summary_all[f'{args.mode}_wall_s']/3600:.2f} hr) ===", flush=True)


if __name__ == "__main__":
    main()
