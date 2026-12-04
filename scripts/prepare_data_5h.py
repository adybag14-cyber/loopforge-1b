"""Prepare ~3.1B-token zero-replacement open-source multi-domain corpus + expanded 7-benchmark eval suite
for the 5-Hour RTX 4090 100M Dense vs 20M×5 Looped Transformer Research Study.

Datasets (100% open-source, ungated, strictly disjoint from held-out validation):
  Stage 1 Pretraining (~2.5B unique tokens, pretrain_mix_2p5b.bin):
    - HuggingFaceFW/fineweb-edu (ODC-By 1.0): sample/10BT shards 000[:-5000], 001, 002 (~70%)
    - HuggingFaceTB/smollm-corpus cosmopedia-v2 (Apache 2.0): train-00000, 00001, 00002 (~22%)
    - HuggingFaceTB/finemath finemath-3plus (ODC-By 1.0): train-00000, 00001 (~8%)
  Stage 2 Fresh Balanced HQ Cooldown (~600M unique tokens, cooldown_hq_600m.bin):
    - HuggingFaceFW/fineweb-edu: sample/10BT shard 003 (score >= 3.3, ~68%)
    - HuggingFaceTB/smollm-corpus cosmopedia-v2: train-00003 (~22%)
    - HuggingFaceTB/finemath finemath-3plus: train-00002 (score >= 3.0, ~10%)
  Expanded Eval Suite (eval_benchmarks_100m.json):
    - FineWeb-Edu Held-Out Val (last 5,000 docs of shard 000, strictly disjoint)
    - WikiText-103 Test
    - HellaSwag (500 val), ARC-Easy (500 val), ARC-Challenge (299 val), OpenBookQA (500 test),
      PIQA (500 val), WinoGrande (500 val), LAMBADA-OpenAI (500 test)
"""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EOT_TOKEN = 50256

_ENC = None


def _encode_chunk(texts: List[str]) -> np.ndarray:
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("gpt2")
    out: List[int] = []
    enc = _ENC
    for t in texts:
        if t:
            out.extend(enc.encode_ordinary(t))
            out.append(EOT_TOKEN)
    return np.asarray(out, dtype=np.uint16)


def dl_retry(repo_id: str, filename: str) -> str:
    for attempt in range(1, 7):
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        except Exception as e:
            print(f"[download retry {attempt}/6] {repo_id}/{filename}: {e}", flush=True)
            if attempt == 6:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def tokenize_rounds_to_bin(
    rounds: List[Tuple[str, List[str]]],
    out_path: Path,
    max_tokens: int,
    workers: int = 16,
) -> int:
    """Tokenize pre-interleaved rounds of documents into a uint16 .bin file without holding all docs in RAM."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    t0 = time.time()
    n_workers = max(1, min(workers, os.cpu_count() or 8))
    with open(out_path, "wb") as f:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r_name, docs in rounds:
                if total >= max_tokens:
                    break
                batch_sz = 1024
                batches = [docs[i : i + batch_sz] for i in range(0, len(docs), batch_sz)]
                for idx, arr in enumerate(ex.map(_encode_chunk, batches)):
                    if total + len(arr) > max_tokens:
                        rem = max_tokens - total
                        if rem > 0:
                            f.write(arr[:rem].tobytes())
                            total += rem
                        break
                    f.write(arr.tobytes())
                    total += len(arr)
                    if idx % 40 == 0 or idx == len(batches) - 1:
                        dt = max(time.time() - t0, 1e-3)
                        print(
                            f"  [{out_path.name} | {r_name}] {total/1e6:7.1f}M / {max_tokens/1e6:.0f}M tok ({total/dt/1e6:5.1f}M tok/s)",
                            flush=True,
                        )
    return total


def build_stage1_2p5b() -> int:
    out_p = DATA_DIR / "pretrain_mix_2p5b.bin"
    if out_p.exists() and out_p.stat().st_size >= 2_400_000_000 * 2:
        n_tok = out_p.stat().st_size // 2
        print(f"Stage 1 shard already ready: {out_p} ({n_tok/1e6:.1f}M tokens)", flush=True)
        return n_tok

    print("\n=== STAGE 1 CORPUS: pretrain_mix_2p5b.bin (2.5B unique multi-domain tokens) ===", flush=True)
    p_fw = [
        dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet"),
        dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet"),
        dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/002_00000.parquet"),
    ]
    p_cm = [
        dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet"),
        dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00001-of-00104.parquet"),
        dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00002-of-00104.parquet"),
    ]
    p_fm = [
        dl_retry("HuggingFaceTB/finemath", "finemath-3plus/train-00000-of-00128.parquet"),
        dl_retry("HuggingFaceTB/finemath", "finemath-3plus/train-00001-of-00128.parquet"),
    ]

    # Process in 3 balanced interleaved rounds to keep peak RAM low while maintaining 70/22/8 mix throughout!
    total = 0
    max_tokens = 2_500_000_000
    t0 = time.time()
    n_workers = max(1, min(16, os.cpu_count() or 8))
    rng = random.Random(20261204)

    # Pre-split FineMath (2 shards -> 3 equal slices)
    fm_all: List[str] = []
    for pf in p_fm:
        fm_all.extend(pq.read_table(pf, columns=["text"])["text"].to_pylist())
    rng.shuffle(fm_all)
    fm_third = len(fm_all) // 3
    fm_slices = [fm_all[:fm_third], fm_all[fm_third : 2 * fm_third], fm_all[2 * fm_third :]]
    del fm_all

    with open(out_p, "wb") as f:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r_idx in range(3):
                if total >= max_tokens:
                    break
                print(f"Loading round {r_idx+1}/3 parquets...", flush=True)
                fw_texts = pq.read_table(p_fw[r_idx], columns=["text"])["text"].to_pylist()
                if r_idx == 0:
                    # Strictly exclude last 5,000 docs of shard 000 (reserved for fineweb_edu_val.bin!)
                    fw_texts = fw_texts[:-5000]
                cm_texts = pq.read_table(p_cm[r_idx], columns=["text"])["text"].to_pylist()
                fm_texts = fm_slices[r_idx]
                fm_slices[r_idx] = []

                docs = fw_texts + cm_texts + fm_texts
                rng.shuffle(docs)
                print(
                    f"  Round {r_idx+1}: {len(docs):,} docs (FW={len(fw_texts):,}, Cosmo={len(cm_texts):,}, FineMath={len(fm_texts):,})",
                    flush=True,
                )
                del fw_texts, cm_texts, fm_texts

                batch_sz = 1024
                batches = [docs[i : i + batch_sz] for i in range(0, len(docs), batch_sz)]
                del docs
                for b_idx, arr in enumerate(ex.map(_encode_chunk, batches)):
                    if total + len(arr) > max_tokens:
                        rem = max_tokens - total
                        if rem > 0:
                            f.write(arr[:rem].tobytes())
                            total += rem
                        break
                    f.write(arr.tobytes())
                    total += len(arr)
                    if b_idx % 80 == 0 or b_idx == len(batches) - 1:
                        dt = max(time.time() - t0, 1e-3)
                        print(
                            f"  [pretrain_mix_2p5b | R{r_idx+1}] {total/1e6:7.1f}M / {max_tokens/1e6:.0f}M tok ({total/dt/1e6:5.1f}M tok/s)",
                            flush=True,
                        )
    return total


def build_stage2_cooldown_600m() -> int:
    out_p = DATA_DIR / "cooldown_hq_600m.bin"
    if out_p.exists() and out_p.stat().st_size >= 550_000_000 * 2:
        n_tok = out_p.stat().st_size // 2
        print(f"Stage 2 cooldown shard already ready: {out_p} ({n_tok/1e6:.1f}M tokens)", flush=True)
        return n_tok

    print("\n=== STAGE 2 FRESH BALANCED HQ COOLDOWN: cooldown_hq_600m.bin (600M unseen HQ tokens) ===", flush=True)
    p_fw3 = dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/003_00000.parquet")
    p_cm3 = dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00003-of-00104.parquet")
    p_fm2 = dl_retry("HuggingFaceTB/finemath", "finemath-3plus/train-00002-of-00128.parquet")

    tb_fw = pq.read_table(p_fw3, columns=["text", "score"])
    fw_hq = [t for t, s in zip(tb_fw["text"].to_pylist(), tb_fw["score"].to_pylist()) if t and s is not None and s >= 3.3]
    del tb_fw
    cm_texts = pq.read_table(p_cm3, columns=["text"])["text"].to_pylist()
    tb_fm = pq.read_table(p_fm2, columns=["text", "score"])
    fm_hq = [t for t, s in zip(tb_fm["text"].to_pylist(), tb_fm["score"].to_pylist()) if t and s is not None and s >= 3.0]
    del tb_fm

    rng = random.Random(20261205)
    rng.shuffle(fw_hq)
    rng.shuffle(cm_texts)
    rng.shuffle(fm_hq)
    # Balanced ~68% FineWeb-Edu HQ (>=3.3), ~22% Cosmopedia-v2, ~10% FineMath HQ
    docs = fw_hq[:480000] + cm_texts[:160000] + fm_hq[:75000]
    rng.shuffle(docs)
    print(f"  Cooldown docs: {len(docs):,} (FW_HQ={min(len(fw_hq),480000):,}, Cosmo={min(len(cm_texts),160000):,}, FineMath={min(len(fm_hq),75000):,})", flush=True)
    del fw_hq, cm_texts, fm_hq
    return tokenize_rounds_to_bin([("cooldown", docs)], out_p, max_tokens=600_000_000, workers=16)


def build_expanded_eval_suite() -> dict:
    out_p = DATA_DIR / "eval_benchmarks_100m.json"
    print("\n=== EXPANDED 7-BENCHMARK OPEN-SOURCE EVAL SUITE: eval_benchmarks_100m.json ===", flush=True)
    base_p = DATA_DIR / "eval_benchmarks_8h.json"
    payload = json.loads(base_p.read_text(encoding="utf-8")) if base_p.exists() else {}
    payload["wikitext103_test_bin"] = str(DATA_DIR / "wikitext103_test.bin")

    # Add PIQA (500 val)
    if "piqa_500" not in payload:
        try:
            ds = load_dataset("ybisk/piqa", split="validation[:500]")
            payload["piqa_500"] = [
                {
                    "ctx": f"Goal: {r['goal'].strip()}\nSolution:",
                    "choices": [f" {r['sol1'].strip()}", f" {r['sol2'].strip()}"],
                    "label": int(r["label"]),
                }
                for r in ds
            ]
        except Exception as e:
            print("PIQA fallback (baber/piqa):", e, flush=True)
            try:
                ds = load_dataset("baber/piqa", split="validation[:500]")
                payload["piqa_500"] = [
                    {
                        "ctx": f"Goal: {r['goal'].strip()}\nSolution:",
                        "choices": [f" {r['sol1'].strip()}", f" {r['sol2'].strip()}"],
                        "label": int(r["label"]),
                    }
                    for r in ds
                ]
            except Exception as e2:
                print("PIQA skipped:", e2, flush=True)

    # Add WinoGrande (500 val)
    if "winogrande_500" not in payload:
        try:
            ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation[:500]")
            wg_items = []
            for r in ds:
                sent = r["sentence"]
                idx = sent.find("_")
                if idx == -1:
                    continue
                prefix = sent[:idx].strip()
                suffix = sent[idx + 1 :]
                # Score full continuation after blank so both choices share identical prefix
                wg_items.append({
                    "ctx": prefix,
                    "choices": [f" {r['option1'].strip()}{suffix}", f" {r['option2'].strip()}{suffix}"],
                    "label": int(r["answer"]) - 1,
                })
            payload["winogrande_500"] = wg_items
        except Exception as e:
            print("WinoGrande skipped:", e, flush=True)

    # Add LAMBADA-OpenAI (500 test - exact last-word cloze prediction!)
    if "lambada_500" not in payload:
        try:
            ds = load_dataset("EleutherAI/lambada_openai", "en", split="test[:500]")
            lam_items = []
            for r in ds:
                txt = r["text"].strip()
                parts = txt.rsplit(" ", 1)
                if len(parts) == 2:
                    lam_items.append({"ctx": parts[0], "target": " " + parts[1]})
            payload["lambada_500"] = lam_items
        except Exception as e:
            print("LAMBADA skipped:", e, flush=True)

    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = {k: len(v) for k, v in payload.items() if isinstance(v, list)}
    print("Saved expanded eval suite:", summary, flush=True)
    return summary


def main() -> None:
    t0 = time.time()
    n1 = build_stage1_2p5b()
    n2 = build_stage2_cooldown_600m()
    ev = build_expanded_eval_suite()
    meta = {
        "pretrain_mix_2p5b_tokens": n1,
        "cooldown_hq_600m_tokens": n2,
        "total_unique_tokens": n1 + n2,
        "eval_suite": ev,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "curriculum_5h_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nALL 5-HOUR 100M/20Mx5 DATASETS READY:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
