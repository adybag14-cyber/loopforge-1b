"""CLI entry point: `python -m loopforge` starts the Studio GUI server."""

from __future__ import annotations

import argparse
import webbrowser
import threading
import time
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="LoopForge-1B: End-to-End 1B Looped & Dense Transformer Training Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port to serve Studio GUI (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n  LoopForge-1B Studio GUI -> {url}\n  Apache 2.0 Open-Source 1B Looped & Dense Trainer\n")

    if not args.no_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("loopforge.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
