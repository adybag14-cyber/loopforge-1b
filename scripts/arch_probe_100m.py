"""Fast, clean 4-way architecture quality probe (10.5M tokens each, zero-recompile Triton FP8 + Batched Muon).

Compares on identical seed, batch (65,536 tok/step), LR, and FineWeb-Edu Val:
  1. dense-100m-fullE   (d=768, 10L, full E=768, 101.58M params)
  2. dense-100m-E128    (d=768, 15L, factorized E=128, 101.06M params)
  3. chrono-20m-x5-d640 (d=640, 3Lx5=15L, factorized E=128, 19.89M unique / 73.01M eff)
  4. chrono-20m-x5-d512 (d=512, 4Lx5=20L, factorized E=128, 19.95M unique / 73.47M eff)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import ModelConfig, TrainConfig
from loopforge.trainer import LoopForgeTrainer, query_gpu_telemetry


def main():
    cands = [
        ModelConfig(
            name="dense-100m-fullE", vocab_size=50304, d_model=768, n_heads=12, n_kv_heads=4, d_ff=2048,
            n_core=10, n_loops=1, emb_dim=0, use_input_injection=False, use_loop_embed=False, grad_checkpointing=False,
        ),
        ModelConfig(
            name="dense-100m-E128", vocab_size=50304, d_model=768, n_heads=12, n_kv_heads=4, d_ff=2048,
            n_core=15, n_loops=1, emb_dim=128, use_input_injection=False, use_loop_embed=False, grad_checkpointing=False,
        ),
        ModelConfig(
            name="chrono-20m-x5-d640", vocab_size=50304, d_model=640, n_heads=10, n_kv_heads=2, d_ff=1792,
            n_core=3, n_loops=5, emb_dim=128, use_input_injection=True, use_loop_embed=True, grad_checkpointing=False,
        ),
        ModelConfig(
            name="chrono-20m-x5-d512", vocab_size=50304, d_model=512, n_heads=8, n_kv_heads=4, d_ff=1664,
            n_core=4, n_loops=5, emb_dim=128, use_input_injection=True, use_loop_embed=True, grad_checkpointing=False,
        ),
    ]

    data_dir = ROOT / "data"
    results = []
    for mcfg in cands:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        tcfg = TrainConfig(
            run_name=f"_archprobe_{mcfg.name}",
            dataset_train=str(data_dir / "pretrain_mix_8h.bin"),
            dataset_val=str(data_dir / "fineweb_edu_val.bin"),
            seq_len=1024,
            micro_batch_size=16,
            grad_accum_steps=4,          # 65,536 tok/step
            max_steps=160,               # 10.49M tokens (~70s each!)
            optimizer="muon",
            muon_lr=0.004,
            adam_lr=0.0025,
            min_lr_ratio=0.1,
            weight_decay=0.05,
            warmup_steps=20,
            schedule="wsd",
            decay_fraction=0.2,
            eval_interval=80,
            eval_batches=24,
            save_interval=999999,
            log_interval=40,
            seed=20261204,
            bf16=True,
            bf16_weights=True,
            use_fp8=True,
            fp8_fast_accum=True,
            fp8_backend="triton",
            fast_muon=True,
            use_compile=True,
            compile_mode="default",
            chunked_ce_size=16384 if mcfg.emb_dim > 0 else 4096,
            out_dir=str(ROOT / "runs" / "_probes"),
        )
        tr = LoopForgeTrainer(mcfg, tcfg)
        s = tr.run()
        steady = [h["tok_s"] for h in tr.history if h["step"] >= 20 and h["tok_s"] > 0]
        steady_ts = round(sum(steady) / max(len(steady), 1), 1)
        gpu = query_gpu_telemetry()
        row = {
            "name": mcfg.name,
            "unique_m": s["param_stats"]["unique_params_m"],
            "eff_m": s["param_stats"]["effective_params_m"],
            "tokens_m": s["tokens_seen_m"],
            "steady_tok_s": steady_ts,
            "avg_tok_s": s["avg_tok_s"],
            "peak_vram_gb": s["peak_vram_gb"],
            "val_loss": s["best_val_loss"],
            "val_ppl": s["best_val_ppl"],
            "loop_deltas": s["loop_deltas"],
            "power_w": gpu["power_w"],
            "temp_c": gpu["temp_c"],
        }
        results.append(row)
        print(
            f"[PROBE] {row['name']:20s} | uniq={row['unique_m']:6.2f}M eff={row['eff_m']:6.2f}M | "
            f"{row['steady_tok_s']:9.1f} tok/s | VRAM={row['peak_vram_gb']:5.2f}GB | "
            f"val={row['val_loss']:.4f} (PPL {row['val_ppl']:6.2f}) | {row['power_w']:.0f}W {row['temp_c']}C",
            flush=True,
        )

    out_p = ROOT / "benchmarks" / "arch_probe_100m.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved architecture probe -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
