"""Evaluate any saved LoopForge-1B checkpoint directory on the full open-source suite."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.evaluate import evaluate_run_full


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_name", help="Folder name inside runs/")
    args = p.parse_args()
    res = evaluate_run_full(ROOT / "runs" / args.run_name, ROOT / "data", device="cuda")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
