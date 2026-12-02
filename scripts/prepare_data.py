"""Prepare open-source FineWeb-Edu (train, val, HQ anneal) and eval benchmarks."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.data import prepare_eval_benchmarks, prepare_fineweb_edu


def main():
    data_dir = ROOT / "data"

    def log(msg: str, frac: float):
        print(f"[{frac*100:5.1f}%] {msg}", flush=True)

    meta = prepare_fineweb_edu(
        data_dir=data_dir,
        train_tokens=150_000_000,
        val_tokens=3_000_000,
        hq_tokens=45_000_000,
        progress_cb=log,
    )
    print("FINEWEB_META:", meta, flush=True)

    ev = prepare_eval_benchmarks(data_dir=data_dir, progress_cb=log)
    print("EVAL_META:", ev, flush=True)


if __name__ == "__main__":
    main()
