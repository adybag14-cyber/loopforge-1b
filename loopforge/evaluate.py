"""Comprehensive open-source evaluation suite: FineWeb-Edu PPL, WikiText-103 PPL, HellaSwag, ARC-Easy, and Test-Time Loop Scaling."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from .data import TokenMemmapLoader
from .model import ChronoLoopTransformer
from .trainer import load_checkpoint


@torch.no_grad()
def eval_perplexity(
    model: ChronoLoopTransformer,
    bin_path: str | Path,
    seq_len: int = 1024,
    batch_size: int = 4,
    max_batches: int = 40,
    n_loops_override: Optional[int] = None,
    device: str | torch.device = "cuda",
) -> Dict[str, float]:
    loader = TokenMemmapLoader(bin_path, seq_len=seq_len, batch_size=batch_size, sequential=True)
    total_batches = min(max_batches, max(1, (loader.n_tokens - 1) // (seq_len * batch_size)))
    losses = []
    dev = torch.device(device)
    amp_ok = dev.type == "cuda"
    for _ in range(total_batches):
        x_np, y_np = loader.next_batch()
        x = torch.from_numpy(x_np).to(dev)
        y = torch.from_numpy(y_np).to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok):
            out = model(x, targets=y, n_loops_override=n_loops_override, chunk_size=1024)
        losses.append(float(out["ce_loss"].item()))
    mean_loss = float(np.mean(losses))
    return {
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 2),
        "tokens_evaluated": int(total_batches * batch_size * seq_len),
    }


@torch.no_grad()
def eval_mcqa_benchmark(
    model: ChronoLoopTransformer,
    items: List[Dict[str, Any]],
    n_loops_override: Optional[int] = None,
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:
    """Zero-shot length-normalized log-likelihood evaluation for HellaSwag / ARC-Easy."""
    enc = tiktoken.get_encoding("gpt2")
    dev = torch.device(device)
    amp_ok = dev.type == "cuda"
    correct_raw = 0
    correct_norm = 0
    total = 0

    for item in items:
        ctx_ids = enc.encode_ordinary(item["ctx"])
        raw_scores = []
        norm_scores = []
        for choice in item["choices"]:
            ch_text = choice if choice.startswith(" ") else (" " + choice)
            ch_ids = enc.encode_ordinary(ch_text)
            if not ch_ids:
                raw_scores.append(-1e9)
                norm_scores.append(-1e9)
                continue
            full = (ctx_ids + ch_ids)[-model.cfg.max_seq_len :]
            ch_len = min(len(ch_ids), len(full) - 1)
            if ch_len <= 0:
                raw_scores.append(-1e9)
                norm_scores.append(-1e9)
                continue
            x = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([full[1:]], dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok):
                logits = model(x, n_loops_override=n_loops_override)["logits"]
            # Score only the choice completion tokens
            ch_logits = logits[0, -ch_len:, :].float()
            ch_targets = y[0, -ch_len:]
            log_probs = F.log_softmax(ch_logits, dim=-1)
            tok_lp = log_probs.gather(-1, ch_targets.unsqueeze(-1)).squeeze(-1)
            s_raw = float(tok_lp.sum().item())
            s_norm = s_raw / max(len(choice.strip()), 1)
            raw_scores.append(s_raw)
            norm_scores.append(s_norm)

        pred_raw = int(np.argmax(raw_scores))
        pred_norm = int(np.argmax(norm_scores))
        if pred_raw == item["label"]:
            correct_raw += 1
        if pred_norm == item["label"]:
            correct_norm += 1
        total += 1

    return {
        "correct_raw": correct_raw,
        "correct_norm": correct_norm,
        "total": total,
        "acc_raw_pct": round(100.0 * correct_raw / max(total, 1), 2),
        "acc_norm_pct": round(100.0 * correct_norm / max(total, 1), 2),
    }


@torch.no_grad()
def eval_test_time_loop_scaling(
    model: ChronoLoopTransformer,
    val_bin: str | Path,
    loop_counts: List[int],
    device: str | torch.device = "cuda",
) -> List[Dict[str, Any]]:
    """Evaluate perplexity as a function of inference loop count K (test-time compute scaling)."""
    results = []
    for k in loop_counts:
        t0 = time.perf_counter()
        res = eval_perplexity(model, val_bin, seq_len=1024, batch_size=4, max_batches=16, n_loops_override=k, device=device)
        dt = time.perf_counter() - t0
        results.append({
            "loops": k,
            "effective_layers": model.cfg.n_prelude + k * model.cfg.n_core + model.cfg.n_coda,
            "val_loss": res["loss"],
            "val_ppl": res["ppl"],
            "eval_tok_s": round(res["tokens_evaluated"] / max(dt, 1e-4), 1),
        })
    return results


def evaluate_run_full(run_dir: str | Path, data_dir: str | Path, device: str = "cuda") -> Dict[str, Any]:
    """Run complete benchmark suite on a saved checkpoint directory and persist results."""
    run_dir = Path(run_dir)
    data_dir = Path(data_dir)
    t0 = time.perf_counter()
    model, mcfg, meta = load_checkpoint(run_dir, device=device)

    fw_val = data_dir / "fineweb_edu_val.bin"
    eval_json = data_dir / "eval_benchmarks.json"

    res: Dict[str, Any] = {
        "run_name": run_dir.name,
        "model_name": mcfg.name,
        "param_stats": model.count_parameters(),
    }

    if fw_val.exists():
        res["fineweb_edu_val"] = eval_perplexity(model, fw_val, max_batches=48, device=device)

    if eval_json.exists():
        bench = json.loads(eval_json.read_text(encoding="utf-8"))
        wt_bin = Path(bench["wikitext103_test_bin"])
        if wt_bin.exists():
            res["wikitext103_test"] = eval_perplexity(model, wt_bin, max_batches=48, device=device)
        if bench.get("hellaswag"):
            res["hellaswag_200"] = eval_mcqa_benchmark(model, bench["hellaswag"], device=device)
        if bench.get("arc_easy"):
            res["arc_easy_200"] = eval_mcqa_benchmark(model, bench["arc_easy"], device=device)

    if mcfg.n_loops > 1 and fw_val.exists():
        max_k = min(8, mcfg.n_loops + 2)
        loop_grid = list(range(1, max_k + 1))
        res["test_time_loop_scaling"] = eval_test_time_loop_scaling(model, fw_val, loop_grid, device=device)

    res["eval_elapsed_s"] = round(time.perf_counter() - t0, 1)
    (run_dir / "eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res
