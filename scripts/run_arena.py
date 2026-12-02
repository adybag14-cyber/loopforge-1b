"""Reproducible CLI for the 3-way 1B Architecture Shootout & Champion-1B Training."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, ModelConfig, TrainConfig
from loopforge.evaluate import evaluate_run_full
from loopforge.generate import generate_text
from loopforge.trainer import LoopForgeTrainer, load_checkpoint


def make_printer(tag: str):
    def _on_event(ev):
        t = ev.get("type")
        if t == "metric":
            d = ev["data"]
            if d["step"] == 0 or d["step"] % 10 == 0 or d["val_loss"] is not None or d["step"] <= 3:
                v = f" | val={d['val_loss']:.4f} (PPL {d['val_ppl']:.2f})" if d["val_loss"] is not None else ""
                dl = f" | Δh={d['loop_deltas']}" if d.get("loop_deltas") else ""
                print(
                    f"[{tag}] step {d['step']:4d} ({d['tokens_m']:5.2f}M tok, {d['elapsed_s']:5.1f}s) | "
                    f"loss={d['train_loss']:.4f}{v} | {d['tok_s']:6.0f} t/s | MFU {d['mfu_pct']:4.1f}% | gn={d['grad_norm']:.2f}{dl}",
                    flush=True,
                )
        elif t == "done":
            s = ev["summary"]
            print(
                f"=== DONE [{tag}] {s['tokens_seen_m']:.2f}M tok in {s['elapsed_s']:.1f}s ({s['avg_tok_s']:.0f} t/s, "
                f"MFU {s['avg_mfu_pct']:.1f}%, VRAM {s['peak_vram_gb']:.2f}GB) | best_val={s['best_val_loss']:.4f} (PPL {s['best_val_ppl']:.2f}) ===",
                flush=True,
            )
    return _on_event


def run_shootout() -> None:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    # Matched ~8.5-minute wall-clock per model + exact iso-token checkpoints every 25 steps (step 150 = 4.92M tok for all 3!)
    specs = [
        ("arena-chrono-330m-x3", "chrono-330m-x3", 4, 8, False, 200),
        ("arena-chrono-200m-x5", "chrono-200m-x5", 4, 8, False, 235),
        ("arena-dense-1b",       "dense-1b",       8, 4, True,  155),
    ]

    results = []
    for run_name, preset_key, bs, ga, ckpt, max_steps in specs:
        mcfg = copy.deepcopy(PRESETS[preset_key])
        mcfg.grad_checkpointing = ckpt
        tcfg = TrainConfig(
            run_name=run_name,
            dataset_train=str(data_dir / "fineweb_edu_train.bin"),
            dataset_val=str(data_dir / "fineweb_edu_val.bin"),
            seq_len=1024,
            micro_batch_size=bs,
            grad_accum_steps=ga,
            max_steps=max_steps,
            optimizer="muon",
            muon_lr=0.003,
            adam_lr=0.002,
            min_lr_ratio=0.05,
            weight_decay=0.05,
            warmup_steps=20,
            schedule="wsd",
            decay_fraction=0.25,
            eval_interval=25,
            eval_batches=16,
            save_interval=200,
            log_interval=5,
            seed=42,
            bf16=True,
            use_compile=True,
            chunked_ce_size=4096,
            out_dir=str(runs_dir),
        )
        print(f"\n>>> STARTING SHOOTOUT RUN: {run_name} ({preset_key}, steps={max_steps}, {max_steps*32768/1e6:.2f}M tok)", flush=True)
        trainer = LoopForgeTrainer(mcfg, tcfg, on_event=make_printer(run_name))
        summary = trainer.run()
        print(f">>> EVALUATING {run_name} ON FULL OPEN-SOURCE SUITE...", flush=True)
        ev = evaluate_run_full(runs_dir / run_name, data_dir, device="cuda")
        print(f"EVAL [{run_name}]: FineWeb PPL={ev.get('fineweb_edu_val', {}).get('ppl')}, "
              f"WT103 PPL={ev.get('wikitext103_test', {}).get('ppl')}, "
              f"HellaSwag={ev.get('hellaswag_200', {}).get('acc_norm_pct')}%, "
              f"ARC-Easy={ev.get('arc_easy_200', {}).get('acc_norm_pct')}%", flush=True)
        if ev.get("test_time_loop_scaling"):
            print("  Loop scaling:", [(x["loops"], x["val_ppl"]) for x in ev["test_time_loop_scaling"]], flush=True)
        results.append({"summary": summary, "eval": ev})
        (bench_dir / "shootout.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary comparison
    print("\n================ 3-WAY SHOOTOUT SUMMARY ================", flush=True)
    for r in results:
        s = r["summary"]
        e = r["eval"]
        print(
            f"{s['run_name']:22s} | uniq={s['param_stats']['unique_params_m']:6.1f}M | eff={s['param_stats']['effective_params_m']:6.1f}M | "
            f"tok={s['tokens_seen_m']:5.2f}M | {s['avg_tok_s']:6.0f} t/s | "
            f"FW_PPL={e.get('fineweb_edu_val', {}).get('ppl')} | WT103_PPL={e.get('wikitext103_test', {}).get('ppl')} | "
            f"HS={e.get('hellaswag_200', {}).get('acc_norm_pct')}% | ARC={e.get('arc_easy_200', {}).get('acc_norm_pct')}%",
            flush=True,
        )


def run_champion(preset_key: str, resume_run: str | None, max_steps: int, max_seconds: float) -> None:
    data_dir = ROOT / "data"
    runs_dir = ROOT / "runs"
    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    mcfg = copy.deepcopy(PRESETS[preset_key])
    is_dense = (preset_key == "dense-1b")
    mcfg.grad_checkpointing = is_dense
    bs = 8 if is_dense else 4
    ga = 4 if is_dense else 4  # 16,384 tok/step on looped = 2x more Muon updates per wall-clock minute!

    run_name = f"champion-1b-{preset_key}"
    tcfg = TrainConfig(
        run_name=run_name,
        dataset_train=str(data_dir / "fineweb_edu_train.bin"),
        dataset_val=str(data_dir / "fineweb_edu_val.bin"),
        dataset_anneal=str(data_dir / "fineweb_edu_hq.bin"),
        anneal_fraction=0.25,
        seq_len=1024,
        micro_batch_size=bs,
        grad_accum_steps=ga,
        max_steps=max_steps,
        max_seconds=max_seconds,
        optimizer="muon",
        muon_lr=0.0018 if resume_run else 0.0030,
        adam_lr=0.0010 if resume_run else 0.0020,
        min_lr_ratio=0.04,
        weight_decay=0.05,
        warmup_steps=40,
        schedule="wsd",
        decay_fraction=0.25,
        eval_interval=75,
        eval_batches=20,
        save_interval=300,
        log_interval=15,
        seed=2026,
        bf16=True,
        use_compile=True,
        chunked_ce_size=4096,
        out_dir=str(runs_dir),
    )

    resume_path = (runs_dir / resume_run) if resume_run else None
    print(f"\n>>> STARTING CHAMPION-1B: {run_name} (preset={preset_key}, resume={resume_run}, max_steps={max_steps}, max_s={max_seconds})", flush=True)
    trainer = LoopForgeTrainer(mcfg, tcfg, on_event=make_printer(run_name), resume_from=resume_path)
    summary = trainer.run()

    print(f">>> EVALUATING {run_name} ON FULL OPEN-SOURCE SUITE...", flush=True)
    ev = evaluate_run_full(runs_dir / run_name, data_dir, device="cuda")

    # Generate sample completions for report
    model, _, _ = load_checkpoint(runs_dir / run_name, device="cuda")
    prompts = [
        "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,",
        "In computer science, a hash table achieves O(1) average lookup time because",
        "The Industrial Revolution transformed human society in the 18th and 19th centuries by",
    ]
    samples = [generate_text(model, p, max_new_tokens=110, temperature=0.65, top_p=0.9, repetition_penalty=1.1) for p in prompts]
    ev["sample_generations"] = samples
    (runs_dir / run_name / "eval_results.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    # Merge shootout + champion into final benchmarks/results.json
    shootout = []
    sp = bench_dir / "shootout.json"
    if sp.exists():
        shootout = json.loads(sp.read_text(encoding="utf-8"))
    final_report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": "NVIDIA GeForce RTX 4090 (24 GB)",
        "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, ODC-By 1.0) + Ultra-HQ score>=4.0 curriculum",
        "shootout": shootout,
        "champion": {"summary": summary, "eval": ev, "resumed_from": resume_run},
    }
    (bench_dir / "results.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\n=== CHAMPION-1B COMPLETE: FineWeb PPL={ev['fineweb_edu_val']['ppl']} | WT103 PPL={ev['wikitext103_test']['ppl']} | HS={ev['hellaswag_200']['acc_norm_pct']}% | ARC={ev['arc_easy_200']['acc_norm_pct']}% ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["shootout", "champion"], required=True)
    p.add_argument("--preset", default="chrono-330m-x3")
    p.add_argument("--resume", default=None)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--max-seconds", type=float, default=1620.0)
    args = p.parse_args()
    if args.stage == "shootout":
        run_shootout()
    else:
        run_champion(args.preset, args.resume, args.max_steps, args.max_seconds)


if __name__ == "__main__":
    main()
