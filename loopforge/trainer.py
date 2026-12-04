"""High-MFU RTX 4090 Trainer with live telemetry, pause/stop control, and Safetensors export."""

from __future__ import annotations

import json
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .config import ModelConfig, TrainConfig
from .data import TokenMemmapLoader
from .fp8 import convert_model_blocks_to_fp8, supports_fp8
from .model import ChronoLoopTransformer
from .optim import build_optimizer, get_lr_multiplier


RTX4090_BF16_TFLOPS = 330.3  # Dense BF16 Tensor Core peak (with FP32 accumulate: 165.2; FP16/BF16 peak: 330.3)


def query_gpu_telemetry() -> Dict[str, Any]:
    """Query live GPU stats (VRAM, util, temp, power) safely."""
    info: Dict[str, Any] = {
        "available": torch.cuda.is_available(),
        "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "gpu_util_pct": 0,
        "temp_c": 0,
        "power_w": 0.0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        info["gpu_util_pct"] = int(float(parts[0]))
        info["temp_c"] = int(float(parts[1]))
        info["power_w"] = round(float(parts[2]), 1)
        info["smi_vram_used_gb"] = round(float(parts[3]) / 1024.0, 2)
        info["smi_vram_total_gb"] = round(float(parts[4]) / 1024.0, 2)
    except Exception:
        pass
    return info


def save_checkpoint(
    model: ChronoLoopTransformer,
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    run_dir: Path,
    step: int,
    metrics: Dict[str, Any],
    filename: str = "model.safetensors",
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save weights in bf16 safetensors for compact portable 1B checkpoints (~2 GB dense, ~0.66 GB 330M, ~0.40 GB 200M)
    # Handle tied weights safely by cloning only non-aliased tensors
    state = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k in ("rope_cos", "rope_sin"):
            continue
        state[clean_k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    ckpt_path = run_dir / filename
    save_safetensors(state, str(ckpt_path))
    meta = {
        "model_config": mcfg.to_dict(),
        "train_config": tcfg.to_dict(),
        "param_stats": model.count_parameters(),
        "step": step,
        "metrics": metrics,
        "checkpoint": filename,
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_path


def load_checkpoint(run_dir: Path | str, device: str | torch.device = "cuda") -> tuple[ChronoLoopTransformer, ModelConfig, Dict[str, Any]]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    mcfg = ModelConfig.from_dict(meta["model_config"])
    model = ChronoLoopTransformer(mcfg)
    ckpt_name = meta.get("checkpoint", "model.safetensors")
    ckpt_path = run_dir / ckpt_name
    if not ckpt_path.exists():
        ckpt_path = run_dir / "best.safetensors"
    sd = load_safetensors(str(ckpt_path), device="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device=device, dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
    model.eval()
    return model, mcfg, meta


class LoopForgeTrainer:
    """End-to-end trainer with live callback streaming, pause/stop control, and WSD annealing."""

    def __init__(
        self,
        mcfg: ModelConfig,
        tcfg: TrainConfig,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
        pause_event: Optional[threading.Event] = None,
        resume_from: Optional[str | Path] = None,
    ):
        self.mcfg = mcfg
        self.tcfg = tcfg
        self.on_event = on_event
        self.stop_event = stop_event or threading.Event()
        self.pause_event = pause_event or threading.Event()
        self.resume_from = Path(resume_from) if resume_from else None
        self.run_dir = Path(tcfg.out_dir) / tcfg.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def _emit(self, payload: Dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(payload)
            except Exception:
                pass

    @torch.no_grad()
    def evaluate_val(
        self,
        model: ChronoLoopTransformer,
        val_loader: TokenMemmapLoader,
        device: torch.device,
        n_batches: int,
        use_bf16: bool,
    ) -> Dict[str, float]:
        model.eval()
        val_loader.pos = 0
        losses = []
        loop_deltas_acc: List[List[float]] = []
        amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        for bi in range(n_batches):
            x_np, y_np = val_loader.next_batch()
            x = torch.from_numpy(x_np).to(device, non_blocking=True)
            y = torch.from_numpy(y_np).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16 and device.type == "cuda"):
                out = model(
                    x,
                    targets=y,
                    chunk_size=self.tcfg.chunked_ce_size,
                    return_loop_metrics=(bi == 0),
                )
            losses.append(float(out["ce_loss"].item()))
            if out["loop_deltas"]:
                loop_deltas_acc.append(out["loop_deltas"])
        model.train()
        mean_loss = float(np.mean(losses))
        return {
            "val_loss": round(mean_loss, 4),
            "val_ppl": round(math.exp(min(mean_loss, 20.0)), 2),
            "loop_deltas": loop_deltas_acc[0] if loop_deltas_acc else [],
        }

    def run(self) -> Dict[str, Any]:
        torch.manual_seed(self.tcfg.seed)
        np.random.seed(self.tcfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.tcfg.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mcfg.max_seq_len = max(self.mcfg.max_seq_len, self.tcfg.seq_len)

        model = ChronoLoopTransformer(self.mcfg).to(device)
        if self.resume_from is not None and self.resume_from.exists():
            ckpt = self.resume_from / "best.safetensors"
            if not ckpt.exists():
                ckpt = self.resume_from / "model.safetensors"
            if ckpt.exists():
                sd = load_safetensors(str(ckpt), device="cpu")
                model.load_state_dict(sd, strict=False)
                if getattr(self.tcfg, "graft_zero_init", False):
                    model.apply_graft_zero_init(set(sd.keys()))
                model.to(device)

        if self.tcfg.bf16 and self.tcfg.bf16_weights and device.type == "cuda":
            model.to(dtype=torch.bfloat16)

        fp8_layers_converted = 0
        if getattr(self.tcfg, "use_fp8", False) and self.tcfg.bf16 and device.type == "cuda" and supports_fp8():
            fp8_layers_converted = convert_model_blocks_to_fp8(
                model,
                fast_accum=getattr(self.tcfg, "fp8_fast_accum", True),
                backend=getattr(self.tcfg, "fp8_backend", "auto"),
            )

        if self.tcfg.use_compile and device.type == "cuda":
            cmode = getattr(self.tcfg, "compile_mode", "max-autotune-no-cudagraphs") or "default"
            # When all block linears are already FP8 (_scaled_mm), default compile fuses casts/norms/SwiGLU
            # quickly in ~2s; use max-autotune-no-cudagraphs on BF16 blocks & lm_head to beat slow cuBLAS!
            blk_mode = "default" if fp8_layers_converted > 0 else cmode
            try:
                model.prelude = torch.nn.ModuleList([torch.compile(b, mode=blk_mode) for b in model.prelude])
                model.core = torch.nn.ModuleList([torch.compile(b, mode=blk_mode) for b in model.core])
                model.coda = torch.nn.ModuleList([torch.compile(b, mode=blk_mode) for b in model.coda])
                model.enable_compiled_ce(mode=cmode)
            except Exception:
                pass

        pstats = model.count_parameters()
        est = self.mcfg.estimate_stats(
            batch_size=self.tcfg.micro_batch_size,
            seq_len=self.tcfg.seq_len,
            optimizer=self.tcfg.optimizer,
        )
        opt = build_optimizer(model, self.tcfg)

        train_loader = TokenMemmapLoader(
            self.tcfg.dataset_train,
            seq_len=self.tcfg.seq_len,
            batch_size=self.tcfg.micro_batch_size,
            seed=self.tcfg.seed,
            sequential=False,
            chunk_offset=int(getattr(self.tcfg, "train_chunk_offset", 0)),
        )
        val_loader = TokenMemmapLoader(
            self.tcfg.dataset_val,
            seq_len=self.tcfg.seq_len,
            batch_size=self.tcfg.micro_batch_size,
            seed=self.tcfg.seed + 999,
            sequential=True,
        )
        anneal_loader = None
        if self.tcfg.dataset_anneal and Path(self.tcfg.dataset_anneal).exists() and self.tcfg.anneal_fraction > 0:
            anneal_loader = TokenMemmapLoader(
                self.tcfg.dataset_anneal,
                seq_len=self.tcfg.seq_len,
                batch_size=self.tcfg.micro_batch_size,
                seed=self.tcfg.seed + 1337,
                sequential=False,
            )

        self._emit({
            "type": "start",
            "run_name": self.tcfg.run_name,
            "model_config": self.mcfg.to_dict(),
            "train_config": self.tcfg.to_dict(),
            "param_stats": pstats,
            "est_stats": est,
        })

        amp_enabled = self.tcfg.bf16 and device.type == "cuda"
        amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
        tokens_per_step = self.tcfg.tokens_per_step
        flops_per_tok = est["gflops_per_tok"] * 1e9

        best_val = float("inf")
        best_step = 0
        total_tokens = 0
        t_start = time.perf_counter()
        last_val: Dict[str, Any] = {"val_loss": None, "val_ppl": None, "loop_deltas": []}

        # Step 0 initial validation
        init_val = self.evaluate_val(model, val_loader, device, self.tcfg.eval_batches, amp_enabled)
        last_val = init_val
        best_val = init_val["val_loss"]
        self.history.append({
            "step": 0,
            "tokens_m": 0.0,
            "elapsed_s": 0.0,
            "train_loss": init_val["val_loss"],
            "val_loss": init_val["val_loss"],
            "val_ppl": init_val["val_ppl"],
            "tok_s": 0.0,
            "mfu_pct": 0.0,
            "lr_muon": 0.0,
            "lr_adam": 0.0,
            "grad_norm": 0.0,
            "loop_deltas": init_val["loop_deltas"],
            "phase": "init",
        })
        self._emit({"type": "metric", "run_name": self.tcfg.run_name, "data": self.history[-1], "gpu": query_gpu_telemetry()})

        anneal_start_step = int(self.tcfg.max_steps * (1.0 - self.tcfg.anneal_fraction)) if anneal_loader else self.tcfg.max_steps + 1
        final_step = 0
        loop_rng = np.random.default_rng(self.tcfg.seed + 777)
        t_k_min = int(getattr(self.tcfg, "train_loop_min", 0))
        t_k_max = int(getattr(self.tcfg, "train_loop_max", 0))
        elastic_k_enabled = (self.mcfg.n_loops > 1 and t_k_min > 0 and t_k_max > t_k_min)
        if elastic_k_enabled:
            ks = np.arange(t_k_min, t_k_max + 1)
            # Peaked distribution centered on cfg.n_loops (gives ~45% weight to base K, explores +/-2)
            raw_w = np.exp(-0.55 * np.abs(ks - self.mcfg.n_loops))
            elastic_probs = raw_w / raw_w.sum()
        else:
            ks = None
            elastic_probs = None

        for step in range(1, self.tcfg.max_steps + 1):
            if self.stop_event.is_set():
                break
            while self.pause_event.is_set() and not self.stop_event.is_set():
                time.sleep(0.25)
            if self.stop_event.is_set():
                break

            elapsed_total = time.perf_counter() - t_start
            if self.tcfg.max_seconds > 0 and elapsed_total >= self.tcfg.max_seconds:
                break

            step_t0 = time.perf_counter()
            lr_mult = get_lr_multiplier(
                step - 1,
                self.tcfg.max_steps,
                self.tcfg.warmup_steps,
                self.tcfg.schedule,
                self.tcfg.decay_fraction,
                self.tcfg.min_lr_ratio,
            )
            lr_m, lr_a = opt.set_lr_multiplier(lr_mult)
            opt.zero_grad(set_to_none=True)

            active_loader = anneal_loader if (anneal_loader is not None and step >= anneal_start_step) else train_loader
            phase_name = "anneal_hq" if (anneal_loader is not None and step >= anneal_start_step) else "pretrain"

            step_k_override: Optional[int] = None
            if elastic_k_enabled and ks is not None and elastic_probs is not None:
                step_k_override = int(loop_rng.choice(ks, p=elastic_probs))

            loss_accum = 0.0
            loop_deltas: List[float] = []
            for micro in range(self.tcfg.grad_accum_steps):
                x_np, y_np = active_loader.next_batch()
                x = torch.from_numpy(x_np).to(device, non_blocking=True)
                y = torch.from_numpy(y_np).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(
                        x,
                        targets=y,
                        n_loops_override=step_k_override,
                        chunk_size=self.tcfg.chunked_ce_size,
                        return_loop_metrics=(micro == 0 and (step % self.tcfg.log_interval == 0 or step == 1)),
                        aux_loop_loss_weight=self.tcfg.aux_loop_loss_weight,
                        aux_loop_tokens=int(getattr(self.tcfg, "aux_loop_tokens", 256)),
                        ouro_entropy_beta=float(getattr(self.tcfg, "ouro_entropy_beta", 0.01)),
                    )
                    loss = out["loss"] / self.tcfg.grad_accum_steps
                loss.backward()
                loss_accum += float(out["ce_loss"].item()) / self.tcfg.grad_accum_steps
                if out["loop_deltas"]:
                    loop_deltas = out["loop_deltas"]

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), self.tcfg.grad_clip).item())
            opt.step()

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            step_dt = max(time.perf_counter() - step_t0, 1e-6)
            total_tokens += tokens_per_step
            tok_s = tokens_per_step / step_dt
            achieved_tflops = (tok_s * flops_per_tok) / 1e12
            mfu_pct = min(100.0, 100.0 * achieved_tflops / RTX4090_BF16_TFLOPS)
            final_step = step

            do_eval = (step % self.tcfg.eval_interval == 0) or (step == self.tcfg.max_steps)
            if self.tcfg.max_seconds > 0 and (time.perf_counter() - t_start) >= self.tcfg.max_seconds:
                do_eval = True

            if do_eval:
                last_val = self.evaluate_val(model, val_loader, device, self.tcfg.eval_batches, amp_enabled)
                if last_val["val_loss"] < best_val:
                    best_val = last_val["val_loss"]
                    best_step = step
                    save_checkpoint(model, self.mcfg, self.tcfg, self.run_dir, step, {
                        "best_val_loss": best_val,
                        "best_val_ppl": last_val["val_ppl"],
                        "tokens_seen": total_tokens,
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }, filename="best.safetensors")
                # Persist metrics history periodically during long multi-hour runs
                (self.run_dir / "metrics.json").write_text(
                    json.dumps({"summary": {"run_name": self.tcfg.run_name, "best_val_loss": round(best_val, 4), "best_val_ppl": round(math.exp(min(best_val, 20.0)), 2), "tokens_seen_m": round(total_tokens / 1e6, 2), "steps_completed": step}, "history": self.history}, indent=2),
                    encoding="utf-8",
                )

            if step % self.tcfg.log_interval == 0 or step == 1 or do_eval:
                rec = {
                    "step": step,
                    "tokens_m": round(total_tokens / 1e6, 3),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "train_loss": round(loss_accum, 4),
                    "val_loss": last_val["val_loss"] if do_eval else None,
                    "val_ppl": last_val["val_ppl"] if do_eval else None,
                    "tok_s": round(tok_s, 1),
                    "mfu_pct": round(mfu_pct, 1),
                    "lr_muon": round(lr_m, 6),
                    "lr_adam": round(lr_a, 6),
                    "grad_norm": round(grad_norm, 3),
                    "loop_deltas": loop_deltas or last_val.get("loop_deltas", []),
                    "phase": phase_name,
                }
                self.history.append(rec)
                self._emit({"type": "metric", "run_name": self.tcfg.run_name, "data": rec, "gpu": query_gpu_telemetry()})

            if step % self.tcfg.save_interval == 0:
                save_checkpoint(model, self.mcfg, self.tcfg, self.run_dir, step, {
                    "val_loss": last_val["val_loss"],
                    "best_val_loss": best_val,
                    "tokens_seen": total_tokens,
                }, filename="latest.safetensors")

        # Final validation if not evaluated on last step
        if self.history and self.history[-1]["val_loss"] is None:
            last_val = self.evaluate_val(model, val_loader, device, self.tcfg.eval_batches, amp_enabled)
            if last_val["val_loss"] < best_val:
                best_val = last_val["val_loss"]
                best_step = final_step

        elapsed_total = round(time.perf_counter() - t_start, 1)
        gpu = query_gpu_telemetry()
        avg_tok_s = round(total_tokens / max(elapsed_total, 1e-3), 1)
        avg_mfu = round(min(100.0, 100.0 * (avg_tok_s * flops_per_tok / 1e12) / RTX4090_BF16_TFLOPS), 1)

        summary = {
            "run_name": self.tcfg.run_name,
            "model_name": self.mcfg.name,
            "param_stats": pstats,
            "est_stats": est,
            "steps_completed": final_step,
            "tokens_seen": total_tokens,
            "tokens_seen_m": round(total_tokens / 1e6, 2),
            "elapsed_s": elapsed_total,
            "avg_tok_s": avg_tok_s,
            "avg_mfu_pct": avg_mfu,
            "peak_vram_gb": gpu["vram_peak_gb"],
            "final_val_loss": last_val["val_loss"],
            "final_val_ppl": last_val["val_ppl"],
            "best_val_loss": round(best_val, 4),
            "best_val_ppl": round(math.exp(min(best_val, 20.0)), 2),
            "best_step": best_step,
            "loop_deltas": last_val.get("loop_deltas", []),
            "optimizer": self.tcfg.optimizer,
            "fp8_layers": fp8_layers_converted,
            "fast_muon": bool(getattr(self.tcfg, "fast_muon", False)),
            "stopped_early": self.stop_event.is_set(),
            "run_dir": str(self.run_dir),
        }

        save_checkpoint(model, self.mcfg, self.tcfg, self.run_dir, final_step, summary, filename="model.safetensors")
        if not (self.run_dir / "best.safetensors").exists():
            save_checkpoint(model, self.mcfg, self.tcfg, self.run_dir, final_step, summary, filename="best.safetensors")

        (self.run_dir / "metrics.json").write_text(
            json.dumps({"summary": summary, "history": self.history}, indent=2),
            encoding="utf-8",
        )
        self._emit({"type": "done", "run_name": self.tcfg.run_name, "summary": summary, "gpu": gpu})

        # Clean GPU memory between runs
        del model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return summary
