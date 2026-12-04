"""Strip absolute local workstation paths from JSON artifacts before publishing to GitHub."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PREFIX = str(ROOT).replace("\\", "\\\\")
LOCAL_PREFIX_FWD = str(ROOT).replace("\\", "/")


def sanitize_file(p: Path) -> None:
    txt = p.read_text(encoding="utf-8")
    new_txt = txt.replace(LOCAL_PREFIX + "\\\\", "").replace(LOCAL_PREFIX_FWD + "/", "").replace(LOCAL_PREFIX, ".").replace(LOCAL_PREFIX_FWD, ".")
    # Convert remaining Windows double-backslashes inside relative paths to forward slashes
    for key in ["data\\\\", "runs\\\\", "benchmarks\\\\"]:
        new_txt = new_txt.replace(key, key.replace("\\\\", "/"))
    if new_txt != txt:
        p.write_text(new_txt, encoding="utf-8")
        print(f"Sanitized: {p.relative_to(ROOT)}")


def main() -> None:
    targets = list((ROOT / "benchmarks").glob("*.json"))
    for run_dir in (ROOT / "runs").glob("*"):
        if run_dir.is_dir():
            for name in ("config.json", "metrics.json", "eval_results.json", "campaign_summary.json"):
                fp = run_dir / name
                if fp.exists():
                    targets.append(fp)
    for t in targets:
        sanitize_file(t)
        assert "adyba" not in t.read_text(encoding="utf-8").lower(), f"Leaked username in {t}"
    print(f"Verified {len(targets)} JSON artifacts clean for public GitHub release.")


if __name__ == "__main__":
    main()
