r"""Stop every ViMax continuous run completely.

    .venv\Scripts\python.exe stop_runs.py

Ends the restart loops (run_continuous.sh), the runs themselves (main_continuous.py),
and removes this PC's ViMax jobs from the GPU server's queue. Leaves the tunnel,
the status page and other apps' GPU jobs alone.
"""
import json
import os
import subprocess
import urllib.request

ME = os.getpid()
TARGETS = ("run_continuous.sh scripts", "main_continuous.py", "main_film.py")  # loops first, so they cannot restart the runs


def processes():
    out = subprocess.run(["wmic", "process", "get", "CommandLine,ProcessId", "/format:csv"],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("Node,"):
            continue
        head, _, pid = line.rpartition(",")
        if pid.isdigit():
            cmd = head.split(",", 1)[1] if "," in head else head
            rows.append((int(pid), cmd))
    return rows


def main():
    killed = 0
    for target in TARGETS:
        for pid, cmd in processes():
            if pid != ME and target in cmd and "stop_runs.py" not in cmd:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
                killed += 1
    left = [cmd for _, cmd in processes() if any(t in cmd for t in TARGETS) and "stop_runs.py" not in cmd]
    print(f"stopped {killed} process(es); still running: {len(left)}")

    base = "http://127.0.0.1:8188"
    try:
        q = json.load(urllib.request.urlopen(base + "/queue", timeout=30))
    except Exception as exc:
        print("could not reach ComfyUI to clear GPU jobs:", type(exc).__name__)
        return

    def ours(job):
        return any(str(n.get("inputs", {}).get("filename_prefix", "")).startswith("ViMax/") for n in job[2].values())

    waiting = [j[1] for j in q["queue_pending"] if ours(j)]
    if waiting:
        req = urllib.request.Request(base + "/queue", data=json.dumps({"delete": waiting}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30)
    running = [j[1] for j in q["queue_running"] if ours(j)]
    for prompt_id in running:
        req = urllib.request.Request(base + "/interrupt", data=json.dumps({"prompt_id": prompt_id}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30)
    print(f"GPU: removed {len(waiting)} waiting and stopped {len(running)} running ViMax job(s)")


if __name__ == "__main__":
    main()
