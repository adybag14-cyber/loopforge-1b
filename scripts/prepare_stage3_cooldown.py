"""Build a 60M-token fresh balanced Stage-3 Final Cooldown shard (70% FineWeb-Edu 001/002 + 20% Cosmo + 10% FineMath)."""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EOT_TOKEN = 50256
_ENC = None


def _enc_batch(texts: List[str]) -> np.ndarray:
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


def main() -> None:
    t0 = time.time()
    # Reuse already-cached 001/002 FineWeb-Edu parquets (completely disjoint from Stage 1's 000 & Val!)
    p_fw1 = hf_hub_download("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet", repo_type="dataset")
    p_fw2 = hf_hub_download("HuggingFaceFW/fineweb-edu", "sample/10BT/002_00000.parquet", repo_type="dataset")
    p_cm3 = hf_hub_download("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00003-of-00104.parquet", repo_type="dataset")
    p_fm2 = hf_hub_download("HuggingFaceTB/finemath", "finemath-3plus/train-00002-of-00128.parquet", repo_type="dataset")

    # Prioritize score >= 3.2 educational web prose from fresh shards 001 & 002
    fw_docs: List[str] = []
    for pf in (p_fw1, p_fw2):
        tb = pq.read_table(pf, columns=["text", "score"])
        for t, s in zip(tb["text"].to_pylist(), tb["score"].to_pylist()):
            if t and s is not None and s >= 3.2:
                fw_docs.append(t)
    cm_docs = [t for t in pq.read_table(p_cm3, columns=["text"])["text"].to_pylist() if t]
    fm_docs = [t for t in pq.read_table(p_fm2, columns=["text"])["text"].to_pylist() if t]

    rng = random.Random(20261205)
    rng.shuffle(fw_docs)
    rng.shuffle(cm_docs)
    rng.shuffle(fm_docs)
    # 70% fresh FineWeb-Edu (>=3.2) + 20% fresh Cosmopedia-v2 + 10% fresh FineMath
    docs = fw_docs[:62000] + cm_docs[:18000] + fm_docs[:10000]
    rng.shuffle(docs)
    print(f"Stage 3 balanced docs: {len(docs):,} (FW={min(len(fw_docs),62000):,}, Cosmo={min(len(cm_docs),18000):,}, FineMath={min(len(fm_docs),10000):,})", flush=True)

    out_p = DATA_DIR / "stage3_balanced_cooldown.bin"
    max_tokens = 60_000_000
    batches = [docs[i : i + 512] for i in range(0, len(docs), 512)]
    total = 0
    with open(out_p, "wb") as f:
        with ProcessPoolExecutor(max_workers=4) as ex:
            for arr in ex.map(_enc_batch, batches):
                if total + len(arr) > max_tokens:
                    rem = max_tokens - total
                    if rem > 0:
                        f.write(arr[:rem].tobytes())
                        total += rem
                    break
                f.write(arr.tobytes())
                total += len(arr)
    print(f"READY: {out_p.name} = {total/1e6:.2f}M fresh balanced tokens in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
