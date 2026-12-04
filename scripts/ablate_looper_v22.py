"""Fast Finalist Ablation Shootout (post-BF16-fix, ~131k tok/s) on RTX 4090 (Pure Triton FP8).

Compares 4 finalists head-to-head on identical 16.38M tokens (250 steps x 65,536 tok/step),
preserving A0_v21_baseline from the initial run for direct apples-to-apples comparison:
  F1_a1_ortho_attnres_qgate : 19.92M (0+3x5+0, OrthoInj + Loop-AttnRes + Qwen Head-Gate + ValRes)
  F2_a1_elastic_ds          : 19.92M (F1 + Elastic-Depth K in {3..7} + 2-pt Causal-Prefix Deep Sup)
  F3_a1_looplora_r8_elastic : 20.41M (F2 + Per-Loop LoRA r=8 with full d_ff=1792)
  F4_warmstart_graft_v21    : 20.75M (Warm-start zero-init graft on exp5h-chrono-20m-x5 + unseen data + Elastic-K)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import ModelConfig, PRESETS, TrainConfig
from loopforge.data import TokenMemmapLoader
from loopforge.trainer import LoopForgeTrainer, load_checkpoint

DATA_TRAIN = str(ROOT / "data" / "pretrain_mix_2p5b.bin")
DATA_VAL = str(ROOT / "data" / "fineweb_edu_val.bin")
OUT_JSON = ROOT / "benchmarks" / "ablation_v22_looper.json"
PROBE_DIR = ROOT / "runs" / "_probes"


@torch.no_grad()
def eval_k_curve(run_dir: Path, ks: list[int], n_batches: int = 16) -> dict[str, float]:
    model, cfg, _ = load_checkpoint(run_dir, device="cuda")
    val_loader = TokenMemmapLoader(DATA_VAL, seq_len=1024, batch_size=16, seed=999, sequential=True)
    res: dict[str, float] = {}
    for k in ks:
        val_loader.pos = 0
        losses = []
        for _ in range(n_batches):
            x_np, y_np = val_loader.next_batch()
            x = torch.from_numpy(x_np).to("cuda", non_blocking=True)
            y = torch.from_numpy(y_np).to("cuda", non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x, targets=y, n_loops_override=k, chunk_size=4096)
            losses.append(float(out["ce_loss"].item()))
        ml = sum(losses) / len(losses)
        res[f"K{k}_ppl"] = round(math.exp(min(ml, 20.0)), 2)
    del model
    torch.cuda.empty_cache()
    return res


def build_arms() -> list[tuple[str, ModelConfig, TrainConfig, Path | None, list[int]]]:
    base_m = replace(PRESETS["chrono-20m-x5"])
    base_t = TrainConfig(
        run_name="probe",
        dataset_train=DATA_TRAIN,
        dataset_val=DATA_VAL,
        seq_len=1024,
        micro_batch_size=16,
        grad_accum_steps=4,      # 65,536 tok/step
        max_steps=250,           # 16.38M tokens per arm (~2.1 min)
        optimizer="muon",
        muon_lr=0.0030,
        adam_lr=0.0022,
        min_lr_ratio=0.10,
        weight_decay=0.05,
        warmup_steps=30,
        schedule="cosine",
        grad_clip=1.0,
        eval_interval=125,
        eval_batches=16,
        save_interval=99999,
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
        out_dir=str(PROBE_DIR),
    )

    f1_m = replace(
        base_m,
        name="F1_a1_ortho_attnres_qgate",
        ortho_input_injection=True,
        use_loop_attnres=True,
        gated_attn_mode="head",
        use_value_residual=True,
    )

    return [
        (
            "F1_a1_ortho_attnres_qgate",
            f1_m,
            replace(base_t, run_name="F1_a1_ortho_attnres_qgate"),
            None,
            [1, 3, 5, 7],
        ),
        (
            "F2_a1_elastic_ds",
            replace(f1_m, name="F2_a1_elastic_ds"),
            replace(
                base_t,
                run_name="F2_a1_elastic_ds",
                train_loop_min=3,
                train_loop_max=7,
                aux_loop_loss_weight=0.15,
                aux_loop_tokens=128,
            ),
            None,
            [1, 3, 5, 7],
        ),
        (
            "F3_a1_looplora_r8_elastic",
            replace(f1_m, name="F3_a1_looplora_r8_elastic", loop_lora_rank=8),
            replace(
                base_t,
                run_name="F3_a1_looplora_r8_elastic",
                train_loop_min=3,
                train_loop_max=7,
                aux_loop_loss_weight=0.15,
                aux_loop_tokens=128,
            ),
            None,
            [1, 3, 5, 7],
        ),
        (
            "F4_warmstart_graft_v21",
            replace(
                base_m,
                name="F4_warmstart_graft_v21",
                ortho_input_injection=False,
                use_loop_attnres=True,
                gated_attn_mode="head",
                use_value_residual=True,
                loop_lora_rank=16,
            ),
            replace(
                base_t,
                run_name="F4_warmstart_graft_v21",
                muon_lr=0.0010,
                adam_lr=0.0010,
                min_lr_ratio=0.10,
                warmup_steps=30,
                train_loop_min=4,
                train_loop_max=7,
                aux_loop_loss_weight=0.15,
                aux_loop_tokens=128,
                train_chunk_offset=1_012_160,
                graft_zero_init=True,
            ),
            ROOT / "runs" / "exp5h-chrono-20m-x5",
            [1, 3, 5, 7],
        ),
    ]


def main():
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    # Preserve A0_v21_baseline (and A2) from prior run
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else []
    results = [r for r in existing if r["arm"] in ("A0_v21_baseline", "A2_elemgate_looplora")]
    t_all = time.perf_counter()

    for name, mcfg, tcfg, resume_from, ks in build_arms():
        print(f"\n{'='*76}\nRunning Finalist Arm: {name}\n{'='*76}", flush=True)
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        def _on_ev(ev):
            if ev.get("type") == "metric":
                d = ev["data"]
                if d["step"] in (0, 1, 50, 125, 250) or d.get("val_ppl") is not None:
                    vp = f"val_ppl={d['val_ppl']:6.2f}" if d.get("val_ppl") is not None else "val_ppl=   ---"
                    print(
                        f"  [{name}] step={d['step']:3d} tok={d['tokens_m']:5.2f}M tr={d['train_loss']:.4f} "
                        f"{vp} tok/s={d['tok_s']:8.1f} deltas={d.get('loop_deltas', [])}",
                        flush=True,
                    )

        trainer = LoopForgeTrainer(mcfg, tcfg, on_event=_on_ev, resume_from=resume_from)
        summary = trainer.run()
        k_curve = eval_k_curve(PROBE_DIR / name, ks, n_batches=16)

        row = {
            "arm": name,
            "unique_params_m": summary["param_stats"]["unique_params_m"],
            "effective_params_m": summary["param_stats"]["effective_params_m"],
            "effective_layers": summary["param_stats"]["effective_layers"],
            "elapsed_s": summary["elapsed_s"],
            "avg_tok_s": summary["avg_tok_s"],
            "peak_vram_gb": summary["peak_vram_gb"],
            "final_val_loss": summary["final_val_loss"],
            "final_val_ppl": summary["final_val_ppl"],
            "best_val_ppl": summary["best_val_ppl"],
            "loop_deltas": summary["loop_deltas"],
            "k_curve": k_curve,
            "fp8_layers": summary["fp8_layers"],
        }
        results = [r for r in results if r["arm"] != name] + [row]
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  >>> {name} DONE: best_ppl={row['best_val_ppl']} tok/s={row['avg_tok_s']:.0f} vram={row['peak_vram_gb']:.2f}GB k_curve={k_curve}", flush=True)

    print(f"\nALL FINALIST ABLATIONS COMPLETE in {(time.perf_counter() - t_all)/60:.1f} min -> {OUT_JSON}", flush=True)
    print("\nSUMMARY TABLE:")
    for r in results:
        print(
            f"  {r['arm']:26s} | {r['unique_params_m']:5.2f}M/{r['effective_params_m']:5.1f}M "
            f"| {r['avg_tok_s']:7.0f} t/s | {r['peak_vram_gb']:4.2f} GB | best_ppl={r['best_val_ppl']:6.2f} | {r['k_curve']}"
        )


if __name__ == "__main__":
    main()
