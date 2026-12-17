"""Keeps the SSH tunnel to the GPU server alive.

    .venv\\Scripts\\python.exe tunnel_keeper.py

Forwards ComfyUI (8188) and the chat model (8001) to this PC. Every 20 seconds
it checks that ComfyUI really answers through the tunnel. An SSH process can
stay "connected" while it has stopped passing traffic, so when four checks in a
row fail (about three minutes, to allow for a slow link that is busy with a
download) the tunnel is closed and opened again. Leave the window open.

Settings (environment variables): GPU_HOST, GPU_PORT, GPU_USER, GPU_KEY.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOST = os.environ.get("GPU_HOST", "121.158.120.139")
PORT = os.environ.get("GPU_PORT", "24197")
USER = os.environ.get("GPU_USER", "root")
KEY = os.environ.get("GPU_KEY", str(Path.home() / ".ssh" / "gpu_key"))
FORWARDS = [8188, 8001]
CHECK_URL = "http://127.0.0.1:8188/system_stats"
CHECK_EVERY = 20
CHECK_TIMEOUT = 25
FAILS_BEFORE_RESTART = 4

SSH = r"C:\Windows\System32\OpenSSH\ssh.exe" if os.name == "nt" and Path(r"C:\Windows\System32\OpenSSH\ssh.exe").exists() else "ssh"


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def start() -> subprocess.Popen:
    command = [
        SSH, "-N",
        "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=15", "-o", "IdentitiesOnly=yes",
        "-o", "LogLevel=ERROR",
        "-i", KEY, "-p", PORT,
    ]
    for port in FORWARDS:
        command += ["-L", f"127.0.0.1:{port}:127.0.0.1:{port}"]
    command.append(f"{USER}@{HOST}")
    # Output is discarded: a full output pipe must never be able to block ssh.
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def healthy() -> bool:
    try:
        with urllib.request.urlopen(CHECK_URL, timeout=CHECK_TIMEOUT) as response:
            return response.status == 200
    except Exception:
        return False


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def main() -> int:
    if os.name == "nt":  # keep the PC awake while the tunnel is needed
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    log(f"tunnel to {USER}@{HOST}:{PORT}, forwarding {FORWARDS}")
    process = None
    try:
        while True:
            process = start()
            # give it time to connect
            up = False
            for _ in range(15):
                time.sleep(2)
                if process.poll() is not None:
                    break
                if healthy():
                    up = True
                    break
            if not up:
                reason = f"ssh exited ({process.returncode})" if process.poll() is not None else "no answer through the tunnel"
                log(f"could not connect: {reason}; retrying in 5 s")
                stop(process)
                time.sleep(5)
                continue

            log("tunnel is up")
            fails = 0
            while True:
                time.sleep(CHECK_EVERY)
                if process.poll() is not None:
                    log(f"ssh exited ({process.returncode}); reconnecting")
                    break
                if healthy():
                    fails = 0
                    continue
                fails += 1
                if fails >= FAILS_BEFORE_RESTART:
                    log("tunnel stopped passing traffic; restarting it")
                    break
            stop(process)
            time.sleep(2)
    except KeyboardInterrupt:
        log("stopping")
        return 0
    finally:
        if process is not None:
            stop(process)


if __name__ == "__main__":
    sys.exit(main())
