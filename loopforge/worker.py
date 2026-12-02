"""Zero-port stdin/stdout NDJSON IPC worker for the native C LoopForge-1B Desktop GUI.

Runs without binding any TCP/HTTP/WebSocket port: reads one JSON command per line on stdin
and writes one JSON event per line to stdout.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .config import PRESETS, ModelConfig, TrainConfig
from .data import prepare_custom_dataset, prepare_eval_benchmarks
from .evaluate import evaluate_run_full
from .generate import generate_text
from .trainer import LoopForgeTrainer, load_checkpoint, query_gpu_telemetry

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RUNS_DIR = ROOT_DIR / "runs"

_OUT_LOCK = threading.Lock()


def emit(payload: Dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with _OUT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


class WorkerState:
    def __init__(self) -> None:
        self.train_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.status: str = "idle"
        self.active_run: Optional[str] = None
        self.loaded_infer_name: Optional[str] = None
        self.loaded_infer_model = None
        self.loaded_infer_cfg: Optional[ModelConfig] = None

    def unload_infer(self) -> None:
        if self.loaded_infer_model is not None:
            self.loaded_infer_model = None
            self.loaded_infer_name = None
            self.loaded_infer_cfg = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


STATE = WorkerState()


def _resolve(p: str) -> str:
    if not p:
        return ""
    pp = Path(p)
    return str(pp if pp.is_absolute() else (ROOT_DIR / pp))


def _handle_start_train(cmd: Dict[str, Any]) -> None:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        emit({"type": "error", "message": "Training run already active"})
        return

    mcfg = ModelConfig.from_dict(cmd.get("model_config", {}))
    tcfg = TrainConfig.from_dict(cmd.get("train_config", {}))
    tcfg.dataset_train = _resolve(tcfg.dataset_train)
    tcfg.dataset_val = _resolve(tcfg.dataset_val)
    if tcfg.dataset_anneal:
        tcfg.dataset_anneal = _resolve(tcfg.dataset_anneal)
    tcfg.out_dir = str(RUNS_DIR)

    if not Path(tcfg.dataset_train).exists():
        emit({"type": "error", "message": f"Missing train shard: {tcfg.dataset_train}"})
        return
    if not Path(tcfg.dataset_val).exists():
        emit({"type": "error", "message": f"Missing val shard: {tcfg.dataset_val}"})
        return

    resume = cmd.get("resume_from") or None
    resume_path = (RUNS_DIR / resume) if resume else None

    STATE.stop_event.clear()
    STATE.pause_event.clear()
    STATE.unload_infer()

    def _worker() -> None:
        STATE.status = "running"
        STATE.active_run = tcfg.run_name
        emit({"type": "status", "status": "running", "active_run": tcfg.run_name})
        emit({"type": "log", "line": f"Launching {tcfg.run_name} ({mcfg.name}, K={mcfg.n_loops}, opt={tcfg.optimizer})..."})
        try:
            def _cb(ev: Dict[str, Any]) -> None:
                if ev.get("type") == "metric":
                    d = ev["data"]
                    v = f" | val={d['val_loss']:.4f} (PPL {d['val_ppl']:.1f})" if d.get("val_loss") is not None else ""
                    emit({
                        "type": "metric",
                        "run_name": tcfg.run_name,
                        "step": d["step"],
                        "max_steps": tcfg.max_steps,
                        "tokens_m": d["tokens_m"],
                        "elapsed_s": d["elapsed_s"],
                        "train_loss": d["train_loss"],
                        "val_loss": d["val_loss"],
                        "val_ppl": d["val_ppl"],
                        "tok_s": d["tok_s"],
                        "mfu_pct": d["mfu_pct"],
                        "lr_muon": d["lr_muon"],
                        "grad_norm": d["grad_norm"],
                        "loop_deltas": d.get("loop_deltas", []),
                        "phase": d.get("phase", "pretrain"),
                    })
                    emit({"type": "log", "line": f"[{tcfg.run_name}] step {d['step']}/{tcfg.max_steps} | loss={d['train_loss']:.4f}{v} | {d['tok_s']:.0f} t/s | MFU {d['mfu_pct']:.1f}%"})
                elif ev.get("type") == "done":
                    s = ev["summary"]
                    emit({"type": "done", "run_name": tcfg.run_name, "best_val_loss": s["best_val_loss"], "best_val_ppl": s["best_val_ppl"], "tokens_m": s["tokens_seen_m"], "elapsed_s": s["elapsed_s"]})
                    emit({"type": "log", "line": f"[{tcfg.run_name}] DONE in {s['elapsed_s']}s | best_val={s['best_val_loss']:.4f} (PPL {s['best_val_ppl']:.1f})"})

            trainer = LoopForgeTrainer(
                mcfg,
                tcfg,
                on_event=_cb,
                stop_event=STATE.stop_event,
                pause_event=STATE.pause_event,
                resume_from=resume_path,
            )
            trainer.run()
        except Exception as e:
            emit({"type": "error", "message": f"Training failed: {e}"})
        finally:
            STATE.status = "idle"
            STATE.active_run = None
            emit({"type": "status", "status": "idle", "active_run": ""})

    STATE.train_thread = threading.Thread(target=_worker, daemon=True)
    STATE.train_thread.start()


def _handle_shootout(cmd: Dict[str, Any]) -> None:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        emit({"type": "error", "message": "Training run already active"})
        return

    STATE.stop_event.clear()
    STATE.pause_event.clear()
    STATE.unload_infer()
    max_steps = int(cmd.get("max_steps", 200))
    max_sec = float(cmd.get("max_seconds_per_model", 480.0))
    opt_name = str(cmd.get("optimizer", "muon"))
    tr_bin = _resolve(str(cmd.get("dataset_train", "data/fineweb_edu_train.bin")))
    va_bin = _resolve(str(cmd.get("dataset_val", "data/fineweb_edu_val.bin")))

    def _worker() -> None:
        for key in ("chrono-330m-x3", "chrono-200m-x5", "dense-1b"):
            if STATE.stop_event.is_set():
                break
            mcfg = ModelConfig.from_dict(PRESETS[key].to_dict())
            run_name = f"native-arena-{key}"
            is_dense = (key == "dense-1b")
            tcfg = TrainConfig(
                run_name=run_name,
                dataset_train=tr_bin,
                dataset_val=va_bin,
                micro_batch_size=8 if is_dense else 4,
                grad_accum_steps=4 if is_dense else 8,
                max_steps=max_steps,
                max_seconds=max_sec,
                optimizer=opt_name,
                eval_interval=25,
                out_dir=str(RUNS_DIR),
            )
            STATE.status = "running"
            STATE.active_run = run_name
            emit({"type": "status", "status": "running", "active_run": run_name})
            emit({"type": "log", "line": f"3-Way Shootout -> Starting {run_name}..."})
            try:
                def _cb(ev: Dict[str, Any]) -> None:
                    if ev.get("type") == "metric":
                        d = ev["data"]
                        emit({
                            "type": "metric",
                            "run_name": run_name,
                            "step": d["step"],
                            "max_steps": max_steps,
                            "tokens_m": d["tokens_m"],
                            "elapsed_s": d["elapsed_s"],
                            "train_loss": d["train_loss"],
                            "val_loss": d["val_loss"],
                            "val_ppl": d["val_ppl"],
                            "tok_s": d["tok_s"],
                            "mfu_pct": d["mfu_pct"],
                            "lr_muon": d["lr_muon"],
                            "grad_norm": d["grad_norm"],
                            "loop_deltas": d.get("loop_deltas", []),
                            "phase": d.get("phase", "pretrain"),
                        })
                    elif ev.get("type") == "done":
                        s = ev["summary"]
                        emit({"type": "done", "run_name": run_name, "best_val_loss": s["best_val_loss"], "best_val_ppl": s["best_val_ppl"]})

                LoopForgeTrainer(mcfg, tcfg, on_event=_cb, stop_event=STATE.stop_event, pause_event=STATE.pause_event).run()
            except Exception as e:
                emit({"type": "error", "message": f"Shootout error ({run_name}): {e}"})
        STATE.status = "idle"
        STATE.active_run = None
        emit({"type": "status", "status": "idle", "active_run": ""})

    STATE.train_thread = threading.Thread(target=_worker, daemon=True)
    STATE.train_thread.start()


def _handle_prepare_dataset(cmd: Dict[str, Any]) -> None:
    key = str(cmd.get("dataset_key", "fineweb-edu"))
    tr_tok = int(cmd.get("train_tokens", 40_000_000))
    va_tok = int(cmd.get("val_tokens", 2_000_000))

    def _worker() -> None:
        emit({"type": "data_progress", "running": True, "progress": 0.05, "message": f"Preparing {key}..."})
        emit({"type": "log", "line": f"Downloading & tokenizing open-source dataset: {key}"})
        try:
            def _cb(msg: str, frac: float) -> None:
                emit({"type": "data_progress", "running": True, "progress": round(frac, 3), "message": msg})

            if key == "eval-suite":
                prepare_eval_benchmarks(DATA_DIR, progress_cb=_cb)
            else:
                prepare_custom_dataset(key, DATA_DIR, train_tokens=tr_tok, val_tokens=va_tok, progress_cb=_cb)
            emit({"type": "data_progress", "running": False, "progress": 1.0, "message": f"Ready: {key}"})
            emit({"type": "log", "line": f"Dataset prepared: {key}"})
        except Exception as e:
            emit({"type": "data_progress", "running": False, "progress": 0.0, "message": f"Error: {e}"})
            emit({"type": "error", "message": f"Dataset error: {e}"})

    threading.Thread(target=_worker, daemon=True).start()


def _handle_eval(cmd: Dict[str, Any]) -> None:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        emit({"type": "error", "message": "Stop training before running evaluation"})
        return
    run_name = str(cmd.get("run_name", ""))
    run_dir = RUNS_DIR / run_name
    if not run_dir.exists():
        emit({"type": "error", "message": f"Run not found: {run_name}"})
        return
    STATE.unload_infer()

    def _worker() -> None:
        emit({"type": "status", "status": "evaluating", "active_run": run_name})
        emit({"type": "log", "line": f"Running full open-source eval suite on {run_name}..."})
        try:
            res = evaluate_run_full(run_dir, DATA_DIR, device="cuda" if torch.cuda.is_available() else "cpu")
            emit({"type": "eval_done", "run_name": run_name, "fineweb_ppl": res.get("fineweb_edu_val", {}).get("ppl", 0.0), "wt103_ppl": res.get("wikitext103_test", {}).get("ppl", 0.0)})
            emit({"type": "log", "line": f"Eval complete for {run_name}: FineWeb PPL={res.get('fineweb_edu_val', {}).get('ppl')}"})
        except Exception as e:
            emit({"type": "error", "message": f"Eval error: {e}"})
        finally:
            emit({"type": "status", "status": "idle", "active_run": ""})

    threading.Thread(target=_worker, daemon=True).start()


def _handle_generate(cmd: Dict[str, Any]) -> None:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        emit({"type": "error", "message": "GPU is busy training — pause or stop first"})
        return
    run_name = str(cmd.get("run_name", ""))
    run_dir = RUNS_DIR / run_name
    if not run_dir.exists():
        emit({"type": "error", "message": f"Checkpoint folder not found: {run_name}"})
        return

    def _worker() -> None:
        emit({"type": "gen_start", "run_name": run_name})
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if STATE.loaded_infer_name != run_name or STATE.loaded_infer_model is None:
                STATE.unload_infer()
                model, mcfg, _ = load_checkpoint(run_dir, device=device)
                STATE.loaded_infer_model = model
                STATE.loaded_infer_cfg = mcfg
                STATE.loaded_infer_name = run_name

            ov = cmd.get("n_loops_override")
            ov_int = int(ov) if (ov is not None and int(ov) > 0) else None
            out = generate_text(
                STATE.loaded_infer_model,
                prompt=str(cmd.get("prompt", "")),
                max_new_tokens=int(cmd.get("max_new_tokens", 140)),
                temperature=float(cmd.get("temperature", 0.7)),
                top_p=float(cmd.get("top_p", 0.9)),
                top_k=int(cmd.get("top_k", 50)),
                repetition_penalty=float(cmd.get("repetition_penalty", 1.1)),
                n_loops_override=ov_int,
            )
            emit({"type": "gen_done", "run_name": run_name, **out})
        except Exception as e:
            emit({"type": "error", "message": f"Generation failed: {e}"})

    threading.Thread(target=_worker, daemon=True).start()


def _telemetry_loop(stop_ev: threading.Event) -> None:
    while not stop_ev.is_set():
        gpu = query_gpu_telemetry()
        emit({
            "type": "telemetry",
            "status": STATE.status,
            "active_run": STATE.active_run or "",
            "gpu_name": gpu.get("name", "CPU"),
            "gpu_util_pct": gpu.get("gpu_util_pct", 0),
            "vram_used_gb": gpu.get("smi_vram_used_gb", gpu.get("vram_reserved_gb", 0.0)),
            "vram_total_gb": gpu.get("smi_vram_total_gb", gpu.get("vram_total_gb", 0.0)),
            "temp_c": gpu.get("temp_c", 0),
            "power_w": gpu.get("power_w", 0.0),
        })
        stop_ev.wait(2.5)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    emit({"type": "ready", "version": "1.1.0", "cuda": torch.cuda.is_available(), "root": str(ROOT_DIR)})

    telem_stop = threading.Event()
    threading.Thread(target=_telemetry_loop, args=(telem_stop,), daemon=True).start()

    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                cmd = json.loads(raw)
            except Exception as e:
                emit({"type": "error", "message": f"Invalid JSON command: {e}"})
                continue

            action = cmd.get("cmd", "")
            if action == "ping":
                emit({"type": "pong", "ts": time.time()})
            elif action == "start_train":
                _handle_start_train(cmd)
            elif action == "start_shootout":
                _handle_shootout(cmd)
            elif action == "pause_train":
                if STATE.pause_event.is_set():
                    STATE.pause_event.clear()
                    STATE.status = "running"
                else:
                    STATE.pause_event.set()
                    STATE.status = "paused"
                emit({"type": "status", "status": STATE.status, "active_run": STATE.active_run or ""})
            elif action == "stop_train":
                STATE.stop_event.set()
                STATE.pause_event.clear()
                emit({"type": "log", "line": "Stop requested — saving checkpoint after current step..."})
            elif action == "prepare_dataset":
                _handle_prepare_dataset(cmd)
            elif action == "eval_run":
                _handle_eval(cmd)
            elif action == "generate":
                _handle_generate(cmd)
            elif action == "quit":
                STATE.stop_event.set()
                break
            else:
                emit({"type": "error", "message": f"Unknown command: {action}"})
    finally:
        telem_stop.set()
        STATE.stop_event.set()


if __name__ == "__main__":
    main()
