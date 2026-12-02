"""FastAPI + WebSocket backend for the LoopForge-1B End-to-End Training & Inference Studio GUI."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import PRESETS, ModelConfig, TrainConfig
from .data import DATASET_CATALOG, list_local_datasets, prepare_custom_dataset, prepare_eval_benchmarks
from .evaluate import evaluate_run_full
from .generate import generate_text
from .trainer import LoopForgeTrainer, load_checkpoint, query_gpu_telemetry

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RUNS_DIR = ROOT_DIR / "runs"
BENCH_DIR = ROOT_DIR / "benchmarks"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="LoopForge-1B Studio", version="1.0.0")


class StudioState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.train_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.status: str = "idle"  # idle, running, paused, evaluating, preparing_data
        self.active_run: Optional[str] = None
        self.latest_metric: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.logs: List[str] = []
        self.data_job: Dict[str, Any] = {"running": False, "message": "", "progress": 0.0}
        self.eval_job: Dict[str, Any] = {"running": False, "run_name": "", "message": ""}
        self.loaded_infer_name: Optional[str] = None
        self.loaded_infer_model = None
        self.loaded_infer_cfg: Optional[ModelConfig] = None
        self.ws_clients: List[WebSocket] = []
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def broadcast_sync(self, payload: Dict[str, Any]) -> None:
        if self.loop is None:
            return
        coro = self._broadcast(payload)
        try:
            asyncio.run_coroutine_threadsafe(coro, self.loop)
        except Exception:
            pass

    async def _broadcast(self, payload: Dict[str, Any]) -> None:
        dead = []
        msg = json.dumps(payload)
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.ws_clients:
                self.ws_clients.remove(ws)

    def append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}] {line}"
        with self.lock:
            self.logs.append(entry)
            if len(self.logs) > 300:
                self.logs = self.logs[-300:]
        self.broadcast_sync({"type": "log", "line": entry})


STATE = StudioState()


@app.on_event("startup")
async def _on_startup() -> None:
    STATE.loop = asyncio.get_running_loop()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)


class EstimateRequest(BaseModel):
    model_config_data: Dict[str, Any]
    batch_size: int = 4
    seq_len: int = 1024
    optimizer: str = "muon"


class StartTrainRequest(BaseModel):
    model_config_data: Dict[str, Any]
    train_config_data: Dict[str, Any]
    resume_from: Optional[str] = None


class ArenaShootoutRequest(BaseModel):
    max_steps: int = 350
    max_seconds_per_model: float = 480.0
    optimizer: str = "muon"
    dataset_train: str = "data/fineweb_edu_train.bin"
    dataset_val: str = "data/fineweb_edu_val.bin"


class DatasetPrepareRequest(BaseModel):
    dataset_key: str
    train_tokens: int = 50_000_000
    val_tokens: int = 2_000_000


class GenerateRequest(BaseModel):
    run_name: str
    prompt: str
    max_new_tokens: int = 160
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.08
    n_loops_override: Optional[int] = None


class EvalRunRequest(BaseModel):
    run_name: str


def _scan_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return runs
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        cfg_p = d / "config.json"
        met_p = d / "metrics.json"
        ev_p = d / "eval_results.json"
        if not cfg_p.exists():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        item: Dict[str, Any] = {
            "run_name": d.name,
            "run_dir": str(d),
            "model_config": cfg.get("model_config", {}),
            "train_config": cfg.get("train_config", {}),
            "param_stats": cfg.get("param_stats", {}),
            "step": cfg.get("step", 0),
            "metrics": cfg.get("metrics", {}),
            "has_weights": (d / "model.safetensors").exists() or (d / "best.safetensors").exists(),
        }
        if met_p.exists():
            try:
                mdata = json.loads(met_p.read_text(encoding="utf-8"))
                item["summary"] = mdata.get("summary", {})
                item["history"] = mdata.get("history", [])
            except Exception:
                pass
        if ev_p.exists():
            try:
                item["eval_results"] = json.loads(ev_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        runs.append(item)
    return runs


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def get_status() -> Dict[str, Any]:
    with STATE.lock:
        return {
            "status": STATE.status,
            "active_run": STATE.active_run,
            "latest_metric": STATE.latest_metric,
            "history": STATE.history[-200:],
            "logs": STATE.logs[-80:],
            "data_job": STATE.data_job,
            "eval_job": STATE.eval_job,
            "gpu": query_gpu_telemetry(),
            "loaded_infer_name": STATE.loaded_infer_name,
        }


@app.get("/api/presets")
async def get_presets() -> Dict[str, Any]:
    out = {}
    for k, cfg in PRESETS.items():
        out[k] = {
            "config": cfg.to_dict(),
            "stats": cfg.estimate_stats(batch_size=4, seq_len=1024, optimizer="muon"),
        }
    return {"presets": out}


@app.post("/api/architecture/estimate")
async def estimate_architecture(req: EstimateRequest) -> Dict[str, Any]:
    cfg = ModelConfig.from_dict(req.model_config_data)
    if cfg.d_model % cfg.n_heads != 0:
        raise HTTPException(status_code=400, detail="d_model must be divisible by n_heads")
    if cfg.n_heads % cfg.n_kv_heads != 0:
        raise HTTPException(status_code=400, detail="n_heads must be divisible by n_kv_heads")
    return {"config": cfg.to_dict(), "stats": cfg.estimate_stats(req.batch_size, req.seq_len, req.optimizer)}


@app.get("/api/datasets")
async def get_datasets() -> Dict[str, Any]:
    eval_path = DATA_DIR / "eval_benchmarks.json"
    eval_info = None
    if eval_path.exists():
        try:
            d = json.loads(eval_path.read_text(encoding="utf-8"))
            eval_info = {
                "wikitext103_tokens": d.get("wikitext103_tokens", 0),
                "hellaswag_count": len(d.get("hellaswag", [])),
                "arc_easy_count": len(d.get("arc_easy", [])),
            }
        except Exception:
            pass
    return {
        "catalog": DATASET_CATALOG,
        "local": list_local_datasets(DATA_DIR),
        "eval_suite": eval_info,
        "job": STATE.data_job,
    }


@app.post("/api/datasets/prepare")
async def api_prepare_dataset(req: DatasetPrepareRequest) -> Dict[str, Any]:
    if STATE.data_job["running"]:
        raise HTTPException(status_code=409, detail="Dataset preparation already running")

    def _worker():
        STATE.data_job = {"running": True, "message": f"Starting {req.dataset_key}...", "progress": 0.02}
        STATE.append_log(f"Preparing open-source dataset: {req.dataset_key}")
        try:
            def _cb(msg: str, frac: float):
                STATE.data_job = {"running": True, "message": msg, "progress": round(frac, 3)}
                STATE.broadcast_sync({"type": "data_progress", "job": STATE.data_job})

            if req.dataset_key == "eval-suite":
                prepare_eval_benchmarks(DATA_DIR, progress_cb=_cb)
            else:
                prepare_custom_dataset(
                    req.dataset_key,
                    DATA_DIR,
                    train_tokens=req.train_tokens,
                    val_tokens=req.val_tokens,
                    progress_cb=_cb,
                )
            STATE.data_job = {"running": False, "message": f"Completed {req.dataset_key}", "progress": 1.0}
            STATE.append_log(f"Dataset ready: {req.dataset_key}")
            STATE.broadcast_sync({"type": "data_progress", "job": STATE.data_job})
        except Exception as e:
            STATE.data_job = {"running": False, "message": f"Error: {e}", "progress": 0.0}
            STATE.append_log(f"Dataset error: {e}")
            STATE.broadcast_sync({"type": "data_progress", "job": STATE.data_job})

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "dataset_key": req.dataset_key}


def _unload_infer_model() -> None:
    if STATE.loaded_infer_model is not None:
        STATE.loaded_infer_model = None
        STATE.loaded_infer_name = None
        STATE.loaded_infer_cfg = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _resolve_path(p: str) -> str:
    if not p:
        return ""
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str(ROOT_DIR / pp)


@app.post("/api/train/start")
async def api_train_start(req: StartTrainRequest) -> Dict[str, Any]:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        raise HTTPException(status_code=409, detail="A training run is already active")

    mcfg = ModelConfig.from_dict(req.model_config_data)
    tcfg = TrainConfig.from_dict(req.train_config_data)
    tcfg.dataset_train = _resolve_path(tcfg.dataset_train)
    tcfg.dataset_val = _resolve_path(tcfg.dataset_val)
    if tcfg.dataset_anneal:
        tcfg.dataset_anneal = _resolve_path(tcfg.dataset_anneal)
    tcfg.out_dir = str(RUNS_DIR)

    if not Path(tcfg.dataset_train).exists():
        raise HTTPException(status_code=400, detail=f"Train dataset not found: {tcfg.dataset_train}")
    if not Path(tcfg.dataset_val).exists():
        raise HTTPException(status_code=400, detail=f"Val dataset not found: {tcfg.dataset_val}")

    resume_path = (RUNS_DIR / req.resume_from) if req.resume_from else None

    STATE.stop_event.clear()
    STATE.pause_event.clear()
    _unload_infer_model()

    def _on_event(ev: Dict[str, Any]):
        if ev.get("type") == "metric":
            d = ev["data"]
            with STATE.lock:
                STATE.latest_metric = d
                STATE.history.append(d)
            if d["step"] % max(tcfg.log_interval, 1) == 0 or d["val_loss"] is not None:
                vtxt = f" | val={d['val_loss']:.4f} (PPL {d['val_ppl']:.1f})" if d["val_loss"] is not None else ""
                STATE.append_log(
                    f"[{tcfg.run_name}] step {d['step']}/{tcfg.max_steps} | loss={d['train_loss']:.4f}{vtxt} | {d['tok_s']:.0f} tok/s | MFU {d['mfu_pct']:.1f}%"
                )
        elif ev.get("type") == "done":
            s = ev["summary"]
            STATE.append_log(
                f"[{tcfg.run_name}] FINISHED in {s['elapsed_s']}s | best_val={s['best_val_loss']:.4f} (PPL {s['best_val_ppl']:.1f}) | {s['tokens_seen_m']:.2f}M tok"
            )
        STATE.broadcast_sync(ev)

    def _worker():
        with STATE.lock:
            STATE.status = "running"
            STATE.active_run = tcfg.run_name
            STATE.history = []
            STATE.latest_metric = None
        STATE.append_log(f"Launching training run '{tcfg.run_name}' ({mcfg.name}, loops={mcfg.n_loops}, opt={tcfg.optimizer})")
        try:
            trainer = LoopForgeTrainer(
                mcfg,
                tcfg,
                on_event=_on_event,
                stop_event=STATE.stop_event,
                pause_event=STATE.pause_event,
                resume_from=resume_path,
            )
            trainer.run()
        except Exception as e:
            STATE.append_log(f"Training error in '{tcfg.run_name}': {e}")
            STATE.broadcast_sync({"type": "error", "message": str(e)})
        finally:
            with STATE.lock:
                STATE.status = "idle"
                STATE.active_run = None
            STATE.broadcast_sync({"type": "status", "status": "idle", "gpu": query_gpu_telemetry()})

    STATE.train_thread = threading.Thread(target=_worker, daemon=True)
    STATE.train_thread.start()
    return {"started": True, "run_name": tcfg.run_name}


@app.post("/api/train/shootout")
async def api_train_shootout(req: ArenaShootoutRequest) -> Dict[str, Any]:
    """Run all 3 architectures (330M×3, 200M×5, 1B Dense) back-to-back from the GUI."""
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        raise HTTPException(status_code=409, detail="A training run is already active")

    STATE.stop_event.clear()
    STATE.pause_event.clear()
    _unload_infer_model()

    def _worker():
        order = ["chrono-330m-x3", "chrono-200m-x5", "dense-1b"]
        for key in order:
            if STATE.stop_event.is_set():
                break
            mcfg = ModelConfig.from_dict(PRESETS[key].to_dict())
            run_name = f"gui-arena-{key}"
            tcfg = TrainConfig(
                run_name=run_name,
                dataset_train=_resolve_path(req.dataset_train),
                dataset_val=_resolve_path(req.dataset_val),
                max_steps=req.max_steps,
                max_seconds=req.max_seconds_per_model,
                optimizer=req.optimizer,
                out_dir=str(RUNS_DIR),
            )
            with STATE.lock:
                STATE.status = "running"
                STATE.active_run = run_name
                STATE.history = []
            STATE.append_log(f"Arena Shootout -> Starting {run_name}...")
            try:
                def _cb(ev: Dict[str, Any]):
                    if ev.get("type") == "metric":
                        with STATE.lock:
                            STATE.latest_metric = ev["data"]
                            STATE.history.append(ev["data"])
                    STATE.broadcast_sync(ev)

                trainer = LoopForgeTrainer(mcfg, tcfg, on_event=_cb, stop_event=STATE.stop_event, pause_event=STATE.pause_event)
                trainer.run()
            except Exception as e:
                STATE.append_log(f"Arena error ({run_name}): {e}")
        with STATE.lock:
            STATE.status = "idle"
            STATE.active_run = None
        STATE.broadcast_sync({"type": "status", "status": "idle", "gpu": query_gpu_telemetry()})

    STATE.train_thread = threading.Thread(target=_worker, daemon=True)
    STATE.train_thread.start()
    return {"started": True, "models": ["chrono-330m-x3", "chrono-200m-x5", "dense-1b"]}


@app.post("/api/train/pause")
async def api_train_pause() -> Dict[str, Any]:
    if STATE.pause_event.is_set():
        STATE.pause_event.clear()
        STATE.status = "running"
        STATE.append_log("Resumed training.")
    else:
        STATE.pause_event.set()
        STATE.status = "paused"
        STATE.append_log("Paused training.")
    STATE.broadcast_sync({"type": "status", "status": STATE.status})
    return {"status": STATE.status}


@app.post("/api/train/stop")
async def api_train_stop() -> Dict[str, Any]:
    STATE.stop_event.set()
    STATE.pause_event.clear()
    STATE.append_log("Stop requested — finishing current step and saving checkpoint...")
    return {"stopping": True}


@app.get("/api/runs")
async def api_list_runs() -> Dict[str, Any]:
    bench_file = BENCH_DIR / "results.json"
    bench = None
    if bench_file.exists():
        try:
            bench = json.loads(bench_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"runs": _scan_runs(), "benchmark_report": bench}


@app.post("/api/eval")
async def api_eval_run(req: EvalRunRequest) -> Dict[str, Any]:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        raise HTTPException(status_code=409, detail="Stop active training before running GPU evaluation")
    if STATE.eval_job["running"]:
        raise HTTPException(status_code=409, detail="Evaluation already running")
    run_dir = RUNS_DIR / req.run_name
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {req.run_name}")

    _unload_infer_model()

    def _worker():
        STATE.eval_job = {"running": True, "run_name": req.run_name, "message": "Running PPL, WikiText-103, HellaSwag, ARC-Easy..."}
        STATE.append_log(f"Evaluating checkpoint '{req.run_name}' on full open-source suite...")
        try:
            res = evaluate_run_full(run_dir, DATA_DIR, device="cuda" if torch.cuda.is_available() else "cpu")
            STATE.eval_job = {"running": False, "run_name": req.run_name, "message": f"Done in {res['eval_elapsed_s']}s"}
            STATE.append_log(f"Eval complete for '{req.run_name}': FineWeb PPL={res.get('fineweb_edu_val', {}).get('ppl')}, HS={res.get('hellaswag_200', {}).get('acc_norm_pct')}%")
            STATE.broadcast_sync({"type": "eval_done", "run_name": req.run_name, "results": res})
        except Exception as e:
            STATE.eval_job = {"running": False, "run_name": req.run_name, "message": f"Error: {e}"}
            STATE.append_log(f"Eval error: {e}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "run_name": req.run_name}


@app.post("/api/generate")
async def api_generate(req: GenerateRequest) -> Dict[str, Any]:
    if STATE.train_thread is not None and STATE.train_thread.is_alive():
        raise HTTPException(status_code=409, detail="GPU is currently training — pause or wait before inference")
    run_dir = RUNS_DIR / req.run_name
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {req.run_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if STATE.loaded_infer_name != req.run_name or STATE.loaded_infer_model is None:
        _unload_infer_model()
        model, mcfg, _ = load_checkpoint(run_dir, device=device)
        STATE.loaded_infer_model = model
        STATE.loaded_infer_cfg = mcfg
        STATE.loaded_infer_name = req.run_name

    result = generate_text(
        STATE.loaded_infer_model,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        n_loops_override=req.n_loops_override,
    )
    result["run_name"] = req.run_name
    result["model_name"] = STATE.loaded_infer_cfg.name if STATE.loaded_infer_cfg else req.run_name
    result["trained_loops"] = STATE.loaded_infer_cfg.n_loops if STATE.loaded_infer_cfg else 1
    return result


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    STATE.ws_clients.append(ws)
    try:
        while True:
            await asyncio.sleep(2.0)
            await ws.send_text(json.dumps({
                "type": "telemetry",
                "status": STATE.status,
                "active_run": STATE.active_run,
                "gpu": query_gpu_telemetry(),
            }))
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if ws in STATE.ws_clients:
            STATE.ws_clients.remove(ws)
