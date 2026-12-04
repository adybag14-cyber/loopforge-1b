"""Open-source dataset downloader, fast parallel tiktoken tokenizer, and memmap loader."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import tiktoken

EOT_TOKEN = 50256  # GPT-2 <|endoftext|>

DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "fineweb-edu": {
        "name": "FineWeb-Edu (sample-10BT)",
        "hf_repo": "HuggingFaceFW/fineweb-edu",
        "license": "ODC-By 1.0",
        "description": "High-quality educational web text scored >=3 by FineWeb-Edu classifier (STEM, history, coding, explanations).",
        "parquet_file": "sample/10BT/000_00000.parquet",
        "default_train_tokens": 120_000_000,
        "default_val_tokens": 3_000_000,
    },
    "fineweb-edu-hq": {
        "name": "FineWeb-Edu Ultra-HQ (score >= 4.0)",
        "hf_repo": "HuggingFaceFW/fineweb-edu",
        "license": "ODC-By 1.0",
        "description": "Curriculum annealing subset filtered to educational score >= 4.0 (textbook & tutorial quality).",
        "parquet_file": "sample/10BT/000_00000.parquet",
        "min_score": 4.0,
        "default_train_tokens": 45_000_000,
    },
    "tinystories": {
        "name": "TinyStories (Open Synthetic Fiction)",
        "hf_repo": "roneneldan/TinyStories",
        "license": "CDLA-Sharing-1.0",
        "description": "Clean short narratives for fast smoke tests and coherence checks.",
        "default_train_tokens": 25_000_000,
        "default_val_tokens": 1_000_000,
    },
    "wikitext-103": {
        "name": "WikiText-103 (Wikipedia Articles)",
        "hf_repo": "Salesforce/wikitext",
        "hf_config": "wikitext-103-raw-v1",
        "license": "CC-BY-SA-3.0",
        "description": "Standard open-source Wikipedia language modeling benchmark.",
        "default_train_tokens": 100_000_000,
        "default_val_tokens": 300_000,
    },
}


_WORKER_ENC = None


def _encode_batch(texts: List[str]) -> np.ndarray:
    global _WORKER_ENC
    if _WORKER_ENC is None:
        _WORKER_ENC = tiktoken.get_encoding("gpt2")
    out: List[int] = []
    enc = _WORKER_ENC
    for t in texts:
        if t:
            out.extend(enc.encode_ordinary(t))
            out.append(EOT_TOKEN)
    return np.asarray(out, dtype=np.uint16)


def _tokenize_texts_to_bin(
    texts: List[str],
    out_path: Path,
    max_tokens: Optional[int] = None,
    workers: int = 8,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = 512
    batches = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    total_written = 0
    with open(out_path, "wb") as f:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, os.cpu_count() or 4))) as ex:
            for idx, arr in enumerate(ex.map(_encode_batch, batches)):
                if max_tokens is not None and total_written + len(arr) > max_tokens:
                    rem = max_tokens - total_written
                    if rem > 0:
                        f.write(arr[:rem].tobytes())
                        total_written += rem
                    break
                f.write(arr.tobytes())
                total_written += len(arr)
                if progress_cb and (idx % 10 == 0 or idx == len(batches) - 1):
                    frac = min(1.0, total_written / max_tokens) if max_tokens else (idx + 1) / max(len(batches), 1)
                    progress_cb(f"Tokenized {total_written / 1e6:.2f}M tokens -> {out_path.name}", frac)
    return total_written


def prepare_fineweb_edu(
    data_dir: Path,
    train_tokens: int = 120_000_000,
    val_tokens: int = 3_000_000,
    hq_tokens: int = 45_000_000,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Download FineWeb-Edu sample-10BT shard 0 and build disjoint train, val, and HQ annealing uint16 bins."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if progress_cb:
        progress_cb("Downloading HuggingFaceFW/fineweb-edu (sample/10BT/000_00000.parquet)...", 0.05)

    parquet_path = hf_hub_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        filename="sample/10BT/000_00000.parquet",
        repo_type="dataset",
    )

    if progress_cb:
        progress_cb("Reading parquet columns (text, score)...", 0.20)

    table = pq.read_table(parquet_path, columns=["text", "score"])
    texts = table["text"].to_pylist()
    scores = table["score"].to_pylist()
    n_docs = len(texts)

    # Disjoint document splits:
    # - Last 5,000 docs -> held-out validation (never seen in train or HQ annealing!)
    # - First (n_docs - 5,000) docs -> general pretraining + HQ score>=4.0 annealing
    val_docs = texts[-5000:]
    train_pool_texts = texts[:-5000]
    train_pool_scores = scores[:-5000]

    val_path = data_dir / "fineweb_edu_val.bin"
    train_path = data_dir / "fineweb_edu_train.bin"
    hq_path = data_dir / "fineweb_edu_hq.bin"

    n_val = _tokenize_texts_to_bin(val_docs, val_path, max_tokens=val_tokens, progress_cb=progress_cb)

    # Cap doc slice so we don't needlessly tokenize 650M tokens if only 120M requested
    approx_docs_needed = min(len(train_pool_texts), int(train_tokens / 550) + 25000)
    n_train = _tokenize_texts_to_bin(
        train_pool_texts[:approx_docs_needed], train_path, max_tokens=train_tokens, progress_cb=progress_cb
    )

    # Build Ultra-HQ score >= 4.0 curriculum shard (drawn from second half of pool for diversity!)
    hq_docs = [t for t, s in zip(reversed(train_pool_texts), reversed(train_pool_scores)) if s is not None and s >= 4.0]
    approx_hq_docs = min(len(hq_docs), int(hq_tokens / 550) + 15000)
    n_hq = _tokenize_texts_to_bin(
        hq_docs[:approx_hq_docs], hq_path, max_tokens=hq_tokens, progress_cb=progress_cb
    )

    meta = {
        "source": "HuggingFaceFW/fineweb-edu (sample/10BT/000_00000.parquet)",
        "license": "ODC-By 1.0",
        "tokenizer": "tiktoken gpt2 (vocab 50257 -> padded 50304)",
        "total_docs_in_shard": n_docs,
        "val_docs_disjoint": len(val_docs),
        "files": {
            "train": {"path": str(train_path), "tokens": n_train, "mb": round(train_path.stat().st_size / 1e6, 2)},
            "val": {"path": str(val_path), "tokens": n_val, "mb": round(val_path.stat().st_size / 1e6, 2)},
            "hq_anneal": {"path": str(hq_path), "tokens": n_hq, "mb": round(hq_path.stat().st_size / 1e6, 2)},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (data_dir / "fineweb_edu_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(f"Prepared FineWeb-Edu ({n_train/1e6:.1f}M train, {n_val/1e6:.1f}M val, {n_hq/1e6:.1f}M HQ) in {meta['elapsed_s']}s", 1.0)
    return meta


def prepare_eval_benchmarks(data_dir: Path, progress_cb: Optional[Callable[[str, float], None]] = None) -> Dict[str, Any]:
    """Download open-source WikiText-103 test, HellaSwag val (200), and ARC-Easy val (200)."""
    from datasets import load_dataset

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")

    # 1. WikiText-103 test split
    if progress_cb:
        progress_cb("Preparing WikiText-103 test split...", 0.2)
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_text = "\n".join(x["text"] for x in wt if x["text"].strip())
    wt_ids = np.asarray(enc.encode_ordinary(wt_text), dtype=np.uint16)
    wt_path = data_dir / "wikitext103_test.bin"
    wt_ids.tofile(wt_path)

    # 2. HellaSwag validation (200 items)
    if progress_cb:
        progress_cb("Preparing HellaSwag validation subset (200 items)...", 0.55)
    hs = load_dataset("Rowan/hellaswag", split="validation[:200]")
    hs_items = []
    for row in hs:
        ctx = (row["ctx_a"].strip() + " " + row["ctx_b"].strip()).strip()
        endings = [e.strip() for e in row["endings"]]
        hs_items.append({"ctx": ctx, "choices": endings, "label": int(row["label"])})

    # 3. ARC-Easy validation (200 items)
    if progress_cb:
        progress_cb("Preparing ARC-Easy validation subset (200 items)...", 0.85)
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation[:200]")
    arc_items = []
    for row in arc:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        arc_items.append({
            "ctx": f"Question: {row['question'].strip()}\nAnswer:",
            "choices": [f" {t.strip()}" for t in texts],
            "label": labels.index(ans_key),
        })

    eval_path = data_dir / "eval_benchmarks.json"
    payload = {
        "wikitext103_test_bin": str(wt_path),
        "wikitext103_tokens": int(len(wt_ids)),
        "hellaswag": hs_items,
        "arc_easy": arc_items,
    }
    eval_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(f"Prepared eval suite: WikiText-103 ({len(wt_ids):,} tok), HellaSwag ({len(hs_items)}), ARC-Easy ({len(arc_items)})", 1.0)
    return {
        "wikitext103_tokens": int(len(wt_ids)),
        "hellaswag_count": len(hs_items),
        "arc_easy_count": len(arc_items),
        "path": str(eval_path),
    }


def prepare_custom_dataset(
    dataset_key: str,
    data_dir: Path,
    train_tokens: int = 25_000_000,
    val_tokens: int = 1_000_000,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Download and tokenize additional open-source datasets selectable in the GUI."""
    if dataset_key == "fineweb-edu":
        return prepare_fineweb_edu(data_dir, train_tokens=train_tokens, val_tokens=val_tokens, progress_cb=progress_cb)

    from datasets import load_dataset

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if dataset_key == "tinystories":
        if progress_cb:
            progress_cb("Downloading roneneldan/TinyStories...", 0.1)
        ds_tr = load_dataset("roneneldan/TinyStories", split="train[:120000]")
        ds_va = load_dataset("roneneldan/TinyStories", split="validation[:4000]")
        tr_path = data_dir / "tinystories_train.bin"
        va_path = data_dir / "tinystories_val.bin"
        ntr = _tokenize_texts_to_bin([r["text"] for r in ds_tr], tr_path, max_tokens=train_tokens, progress_cb=progress_cb)
        nva = _tokenize_texts_to_bin([r["text"] for r in ds_va], va_path, max_tokens=val_tokens, progress_cb=progress_cb)
        return {"train": str(tr_path), "train_tokens": ntr, "val": str(va_path), "val_tokens": nva}

    if dataset_key == "wikitext-103":
        if progress_cb:
            progress_cb("Downloading Salesforce/wikitext (wikitext-103-raw-v1)...", 0.1)
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        tr_path = data_dir / "wikitext103_train.bin"
        va_path = data_dir / "wikitext103_val.bin"
        ntr = _tokenize_texts_to_bin([r["text"] for r in ds_tr if r["text"].strip()], tr_path, max_tokens=train_tokens, progress_cb=progress_cb)
        nva = _tokenize_texts_to_bin([r["text"] for r in ds_va if r["text"].strip()], va_path, max_tokens=val_tokens, progress_cb=progress_cb)
        return {"train": str(tr_path), "train_tokens": ntr, "val": str(va_path), "val_tokens": nva}

    raise ValueError(f"Unknown dataset key: {dataset_key}")


def list_local_datasets(data_dir: Path) -> List[Dict[str, Any]]:
    """Inspect all tokenized .bin shards in data_dir with live decoded sample preview."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    enc = tiktoken.get_encoding("gpt2")
    out = []
    for p in sorted(data_dir.glob("*.bin")):
        sz = p.stat().st_size
        n_tokens = sz // 2
        preview = ""
        try:
            arr = np.memmap(p, dtype=np.uint16, mode="r")[:140]
            preview = enc.decode([int(x) for x in arr if int(x) < 50257])[:280]
        except Exception:
            preview = ""
        out.append({
            "name": p.name,
            "path": str(p),
            "tokens": int(n_tokens),
            "tokens_m": round(n_tokens / 1e6, 2),
            "size_mb": round(sz / 1e6, 2),
            "preview": preview,
        })
    return out


class TokenMemmapLoader:
    """Deterministic zero-copy uint16 memmap batch sampler for pretraining & validation."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        sequential: bool = False,
        chunk_offset: int = 0,
    ):
        self.path = Path(bin_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Token binary shard not found: {self.path}")
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.sequential = sequential
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        if self.n_tokens <= seq_len + 1:
            raise ValueError(f"Shard {self.path} too small ({self.n_tokens} tokens) for seq_len={seq_len}")
        # Exact zero-replacement shuffled chunk permutation for single-epoch pretraining diversity
        self.n_chunks = (self.n_tokens - 1) // seq_len
        self.perm = None if sequential else self.rng.permutation(self.n_chunks)
        self.chunk_cursor = int(chunk_offset) % max(self.n_chunks, 1) if chunk_offset > 0 else 0

    def next_batch(self) -> Tuple[np.ndarray, np.ndarray]:
        B, T = self.batch_size, self.seq_len
        if self.sequential:
            starts = []
            for _ in range(B):
                if self.pos + T + 1 >= self.n_tokens:
                    self.pos = 0
                starts.append(self.pos)
                self.pos += T
            ix = np.asarray(starts, dtype=np.int64)
        else:
            if self.chunk_cursor + B > self.n_chunks:
                self.perm = self.rng.permutation(self.n_chunks)
                self.chunk_cursor = 0
            cids = self.perm[self.chunk_cursor : self.chunk_cursor + B]
            self.chunk_cursor += B
            ix = cids.astype(np.int64) * T

        x = np.stack([self.data[i : i + T].astype(np.int64) for i in ix], axis=0)
        y = np.stack([self.data[i + 1 : i + T + 1].astype(np.int64) for i in ix], axis=0)
        return x, y
