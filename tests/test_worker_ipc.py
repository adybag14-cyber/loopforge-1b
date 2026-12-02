"""Test zero-port stdin/stdout NDJSON IPC worker protocol."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_worker_pipe_ipc():
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "loopforge.worker"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready["type"] == "ready", ready

        proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        proc.stdin.flush()

        got_pong = False
        for _ in range(10):
            ev = json.loads(proc.stdout.readline())
            if ev.get("type") == "pong":
                got_pong = True
                break
        assert got_pong, "Did not receive pong over anonymous pipe"

        proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    test_worker_pipe_ipc()
    print("ZERO-PORT WORKER PIPE IPC TEST PASSED!")
