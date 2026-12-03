"""8-Hour RTX 4090 Champion-v2-Dense-1B Campaign Runner (Stage 1 Pretrain, Stage 2 HQ Cooldown, Full Eval)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, TrainConfig
from loopforge.evaluate import eval_mcqa_benchmark, eval_perplexity
from loopforge.generate import generate_text
from loopforge.trainer import LoopForgeTrainer, load_checkpoint, query_gpu_telemetry


def make_printer(tag: str):
    def _cb(ev):
        t = ev.get("type")
        if t == "metric":
            d = ev["data"]
            if d["step"] <= 2 or d["step"] % 50 == 0 or d.get("val_loss") is not None:
                vl = d.get("val_loss")
                vp = d.get("val_ppl")
                v = f" | val={vl:.4f} (PPL {vp:.2f})" if vl is not None else ""
                gpu = ev.get("gpu") or {}
                tc = gpu.get("temp_c", 0)
                pw = gpu.get("power_w", 0.0)
                print(
                    f"[{tag}] step {d['step']:5d} ({d['tokens_m']:6.2f}M tok, {d['elapsed_s']/60.0:5.1f}m) | "
                    f"tr={d['train_loss']:.4f}{v} | {d['tok_s']:6.0f} t/s | lr={d['lr_muon']:.5f} | gn={d['grad_norm']:.2f} | {tc}C {pw:.0f}W",
                    flush=True,
                )
        elif t == "done":
            s = ev["summary"]
            print(
                f"\n=== DONE [{tag}] {s['tokens_seen_m']:.2f}M tok in {s['elapsed_s']/60.0:.1f} min "
                f"({s['avg_tok_s']:.0f} t/s, VRAM {s['peak_vram_gb']:.2f}GB) | "
                f"best_val={s['best_val_loss']:.4f} (PPL {s['best_val_ppl']:.2f}) ===",
                flush=True,
            )
    return _cb


def run_stage1(max_steps: int, max_seconds: float) -> None:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    mcfg = copy.deepcopy(PRESETS["dense-1b"])
    mcfg.grad_checkpointing = False

    run_name = "champion-v2-dense-1b-stage1"
    tcfg = TrainConfig(
        run_name=run_name,
        dataset_train=str(data_dir / "pretrain_mix_8h.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        seq_len=1024,
        micro_batch_size=4,
        grad_accum_steps=8,           # 32,768 tok/step
        max_steps=max_steps,
        max_seconds=max_seconds,
        optimizer="muon",
        muon_lr=0.0022,
        adam_lr=0.0012,
        min_lr_ratio=0.05,
        weight_decay=0.05,
        warmup_steps=60,
        schedule="wsd",
        decay_fraction=0.0,           # Pure WSD stable plateau in Stage 1
        grad_clip=1.0,
        eval_interval=250,
        eval_batches=24,
        save_interval=500,
        log_interval=25,
        seed=20261203,
        bf16=True,
        bf16_weights=True,
        use_compile=True,
        chunked_ce_size=4096,
        out_dir=str(runs_dir),
    )

    resume = runs_dir / "probe-dense-1b-splitfp32"
    print(f">>> LAUNCHING STAGE 1: {run_name} | steps={max_steps} ({max_steps*32768/1e6:.1f}M tok) | max_s={max_seconds} | resume={resume.name}", flush=True)
    trainer = LoopForgeTrainer(mcfg, tcfg, on_event=make_printer(run_name), resume_from=resume)
    trainer.run()


def run_stage2(max_steps: int, max_seconds: float, resume_name: str) -> None:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    mcfg = copy.deepcopy(PRESETS["dense-1b"])
    mcfg.grad_checkpointing = False

    run_name = "champion-v2-dense-1b"
    tcfg = TrainConfig(
        run_name=run_name,
        dataset_train=str(data_dir / "anneal_hq_8h.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        seq_len=1024,
        micro_batch_size=4,
        grad_accum_steps=8,           # 32,768 tok/step
        max_steps=max_steps,
        max_seconds=max_seconds,
        optimizer="muon",
        muon_lr=0.0020,
        adam_lr=0.0011,
        min_lr_ratio=0.02,            # Smooth cosine cooldown down to 0.02x peak LR!
        weight_decay=0.05,
        warmup_steps=40,
        schedule="cosine",
        decay_fraction=1.0,
        grad_clip=1.0,
        eval_interval=200,
        eval_batches=32,
        save_interval=500,
        log_interval=25,
        seed=20261204,
        bf16=True,
        bf16_weights=True,
        use_compile=True,
        chunked_ce_size=4096,
        out_dir=str(runs_dir),
    )

    resume = runs_dir / resume_name
    print(f">>> LAUNCHING STAGE 2 ULTRA-HQ ANNEALING: {run_name} | steps={max_steps} ({max_steps*32768/1e6:.1f}M tok) | max_s={max_seconds} | resume={resume.name}", flush=True)
    trainer = LoopForgeTrainer(mcfg, tcfg, on_event=make_printer(run_name), resume_from=resume)
    trainer.run()


def run_stage3(max_steps: int, resume_ckpt: str) -> None:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    mcfg = copy.deepcopy(PRESETS["dense-1b"])
    mcfg.grad_checkpointing = False

    run_name = "champion-v2-dense-1b"
    tcfg = TrainConfig(
        run_name=run_name,
        dataset_train=str(data_dir / "stage3_balanced_cooldown.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        seq_len=1024,
        micro_batch_size=4,
        grad_accum_steps=8,           # 32,768 tok/step
        max_steps=max_steps,
        max_seconds=0.0,
        optimizer="muon",
        muon_lr=0.00075,
        adam_lr=0.00045,
        min_lr_ratio=0.02,            # Smooth cosine cooldown down to 1.5e-5!
        weight_decay=0.05,
        warmup_steps=25,
        schedule="cosine",
        decay_fraction=1.0,
        grad_clip=1.0,
        eval_interval=130,
        eval_batches=32,
        save_interval=500,
        log_interval=25,
        seed=20261205,
        bf16=True,
        bf16_weights=True,
        use_compile=True,
        chunked_ce_size=4096,
        out_dir=str(runs_dir),
    )

    resume_dir = runs_dir / resume_ckpt
    print(f">>> LAUNCHING STAGE 3 FINAL BALANCED COOLDOWN: {run_name} | steps={max_steps} ({max_steps*32768/1e6:.1f}M tok) | resume={resume_dir.name}", flush=True)
    trainer = LoopForgeTrainer(mcfg, tcfg, on_event=make_printer(run_name), resume_from=resume_dir)
    trainer.run()


def run_eval(run_name: str) -> None:
    import torch

    data_dir = ROOT / "data"
    run_dir = ROOT / "runs" / run_name
    t0 = time.perf_counter()
    model, mcfg, meta = load_checkpoint(run_dir, device="cuda")

    res = {
        "run_name": run_name,
        "model_name": mcfg.name,
        "param_stats": model.count_parameters(),
        "fineweb_edu_val": eval_perplexity(model, data_dir / "fineweb_edu_val.bin", max_batches=64, device="cuda"),
        "wikitext103_test": eval_perplexity(model, data_dir / "wikitext103_test.bin", max_batches=64, device="cuda"),
    }

    ev8 = json.loads((data_dir / "eval_benchmarks_8h.json").read_text(encoding="utf-8"))
    # Evaluate both exact 200-item v1-parity slice AND full 500-item sets!
    hs500 = ev8["hellaswag_500"]
    arc500 = ev8["arc_easy_500"]
    res["hellaswag_200"] = eval_mcqa_benchmark(model, hs500[:200], device="cuda")
    res["hellaswag_500"] = eval_mcqa_benchmark(model, hs500, device="cuda")
    res["arc_easy_200"] = eval_mcqa_benchmark(model, arc500[:200], device="cuda")
    res["arc_easy_500"] = eval_mcqa_benchmark(model, arc500, device="cuda")
    res["arc_challenge_299"] = eval_mcqa_benchmark(model, ev8["arc_challenge"], device="cuda")
    if ev8.get("openbookqa"):
        res["openbookqa_500"] = eval_mcqa_benchmark(model, ev8["openbookqa"], device="cuda")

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
    res["eval_elapsed_s"] = round(time.perf_counter() - t0, 1)

    (run_dir / "eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "sample_generations"}, indent=2), flush=True)
    print("\n=== SAMPLE GENERATIONS ===", flush=True)
    for g in res["sample_generations"]:
        print("\n--- PROMPT ---\n" + g["full_text"] + f"\n[{g['decode_tok_s']} tok/s]", flush=True)

    del model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["1", "2", "3", "eval"], required=True)
    p.add_argument("--max-steps", type=int, default=8500)
    p.add_argument("--max-seconds", type=float, default=19200.0)
    p.add_argument("--resume", default="champion-v2-dense-1b-stage1")
    p.add_argument("--run-name", default="champion-v2-dense-1b")
    args = p.parse_args()
    if args.stage == "1":
        run_stage1(args.max_steps, args.max_seconds)
    elif args.stage == "2":
        run_stage2(args.max_steps, args.max_seconds, args.resume)
    elif args.stage == "3":
        run_stage3(args.max_steps, args.resume)
    else:
        run_eval(args.run_name)


if __name__ == "__main__":
    main()
