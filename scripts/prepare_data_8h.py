"""Prepare ~720M-token zero-repetition open-source multi-domain curriculum + expanded zero-shot eval suite.

Datasets (100% open-source, ungated):
  - HuggingFaceFW/fineweb-edu (ODC-By 1.0) — sample/10BT shards 000, 001, 002
  - HuggingFaceTB/smollm-corpus cosmopedia-v2 (Apache 2.0) — textbooks, tutorials, Python/STEM
  - HuggingFaceTB/finemath finemath-3plus (ODC-By 1.0) — step-by-step mathematical reasoning
  - Evals: FineWeb-Edu Val (disjoint), WikiText-103 Test, HellaSwag-500, ARC-Easy-500,
           ARC-Challenge-299, OpenBookQA-500
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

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


def tokenize_to_bin(docs: List[str], out_path: Path, max_tokens: int, workers: int = 8) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batch_sz = 512
    batches = [docs[i : i + batch_sz] for i in range(0, len(docs), batch_sz)]
    total = 0
    t0 = time.time()
    with open(out_path, "wb") as f:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, os.cpu_count() or 4))) as ex:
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
                    print(f"  [{out_path.name}] {total/1e6:6.1f}M / {max_tokens/1e6:.0f}M tok ({total/dt/1e6:.1f}M tok/s)", flush=True)
    return total


def build_stage1_pretrain() -> int:
    print("\n=== STAGE 1 CORPUS: pretrain_mix_8h.bin (~560M unique tokens) ===", flush=True)
    p_fw0 = dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")
    p_cm0 = dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet")
    p_cm1 = dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00001-of-00104.parquet")
    p_fm0 = dl_retry("HuggingFaceTB/finemath", "finemath-3plus/train-00000-of-00128.parquet")

    print("Loading parquet text columns...", flush=True)
    # Exclude last 5,000 docs of fw0 (strictly reserved for fineweb_edu_val.bin!)
    fw_texts = pq.read_table(p_fw0, columns=["text"])["text"].to_pylist()[:-5000]
    cm_texts = pq.read_table(p_cm0, columns=["text"])["text"].to_pylist() + pq.read_table(p_cm1, columns=["text"])["text"].to_pylist()
    fm_texts = pq.read_table(p_fm0, columns=["text"])["text"].to_pylist()

    # Balanced ~72% FineWeb-Edu (~450k docs), ~20% Cosmopedia-v2 (~145k docs), ~8% FineMath (~55k docs)
    rng = random.Random(20261203)
    rng.shuffle(fw_texts)
    rng.shuffle(cm_texts)
    rng.shuffle(fm_texts)
    docs = fw_texts[:460000] + cm_texts[:150000] + fm_texts[:60000]
    rng.shuffle(docs)
    print(f"Interleaved {len(docs):,} unique Stage-1 docs (FW={min(len(fw_texts),460000):,}, Cosmo={min(len(cm_texts),150000):,}, FineMath={min(len(fm_texts),60000):,})", flush=True)
    del fw_texts, cm_texts, fm_texts

    out_p = DATA_DIR / "pretrain_mix_8h.bin"
    return tokenize_to_bin(docs, out_p, max_tokens=560_000_000)


def build_stage2_anneal() -> int:
    print("\n=== STAGE 2 ULTRA-HQ ANNEALING CORPUS: anneal_hq_8h.bin (~160M fresh HQ tokens) ===", flush=True)
    p_fw1 = dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet")
    p_fw2 = dl_retry("HuggingFaceFW/fineweb-edu", "sample/10BT/002_00000.parquet")
    p_cm2 = dl_retry("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00002-of-00104.parquet")
    p_fm1 = dl_retry("HuggingFaceTB/finemath", "finemath-3plus/train-00001-of-00128.parquet")

    hq_fw: List[str] = []
    for pf in (p_fw1, p_fw2):
        tb = pq.read_table(pf, columns=["text", "score"])
        for t, s in zip(tb["text"].to_pylist(), tb["score"].to_pylist()):
            if s is not None and s >= 4.0 and t:
                hq_fw.append(t)
    cm_texts = pq.read_table(p_cm2, columns=["text"])["text"].to_pylist()
    fm_tb = pq.read_table(p_fm1, columns=["text", "score"])
    hq_fm = [t for t, s in zip(fm_tb["text"].to_pylist(), fm_tb["score"].to_pylist()) if s is not None and s >= 3.5 and t]

    rng = random.Random(20261204)
    rng.shuffle(hq_fw)
    rng.shuffle(cm_texts)
    rng.shuffle(hq_fm)
    # Mix: ~55% FineWeb-Edu HQ >=4.0, ~30% Cosmopedia-v2 textbooks, ~15% FineMath HQ
    docs = hq_fw[:110000] + cm_texts[:65000] + hq_fm[:35000]
    rng.shuffle(docs)
    print(f"Interleaved {len(docs):,} fresh Stage-2 HQ docs (FW_HQ={min(len(hq_fw),110000):,}, Cosmo={min(len(cm_texts),65000):,}, FineMath_HQ={min(len(hq_fm),35000):,})", flush=True)
    del hq_fw, cm_texts, hq_fm

    out_p = DATA_DIR / "anneal_hq_8h.bin"
    return tokenize_to_bin(docs, out_p, max_tokens=160_000_000)


def build_expanded_evals() -> dict:
    print("\n=== EXPANDED OPEN-SOURCE EVAL SUITE: eval_benchmarks_8h.json ===", flush=True)
    hs = load_dataset("Rowan/hellaswag", split="validation[:500]")
    hs_items = [
        {"ctx": (r["ctx_a"].strip() + " " + r["ctx_b"].strip()).strip(), "choices": [e.strip() for e in r["endings"]], "label": int(r["label"])}
        for r in hs
    ]

    def _load_arc(cfg_name: str, split_name: str):
        ds = load_dataset("allenai/ai2_arc", cfg_name, split=split_name)
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            ak = r["answerKey"]
            if ak not in labels:
                continue
            items.append({
                "ctx": f"Question: {r['question'].strip()}\nAnswer:",
                "choices": [f" {t.strip()}" for t in texts],
                "label": labels.index(ak),
            })
        return items

    arc_e = _load_arc("ARC-Easy", "validation[:500]")
    arc_c = _load_arc("ARC-Challenge", "validation")

    obqa_items = []
    try:
        obqa = load_dataset("allenai/openbookqa", "main", split="test")
        for r in obqa:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            ak = r["answerKey"]
            if ak in labels:
                obqa_items.append({
                    "ctx": f"Question: {r['question_stem'].strip()}\nAnswer:",
                    "choices": [f" {t.strip()}" for t in texts],
                    "label": labels.index(ak),
                })
    except Exception as e:
        print("OpenBookQA skipped:", e, flush=True)

    payload = {
        "wikitext103_test_bin": str(DATA_DIR / "wikitext103_test.bin"),
        "hellaswag_500": hs_items,
        "arc_easy_500": arc_e,
        "arc_challenge": arc_c,
        "openbookqa": obqa_items,
    }
    out_p = DATA_DIR / "eval_benchmarks_8h.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = {
        "hellaswag_500": len(hs_items),
        "arc_easy_500": len(arc_e),
        "arc_challenge": len(arc_c),
        "openbookqa": len(obqa_items),
    }
    print("Expanded eval suite saved:", summary, flush=True)
    return summary


def main() -> None:
    t0 = time.time()
    n1 = build_stage1_pretrain()
    n2 = build_stage2_anneal()
    ev = build_expanded_evals()
    meta = {
        "pretrain_mix_8h_tokens": n1,
        "anneal_hq_8h_tokens": n2,
        "total_unique_tokens": n1 + n2,
        "eval_suite": ev,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "curriculum_8h_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nALL 8-HOUR DATASETS READY:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
