#!/usr/bin/env bash
# Runs one script through the continuous pipeline, restarting after connection drops.
# Usage: bash run_continuous.sh scripts/bakery.txt [name]
cd "$(dirname "$0")"
SCRIPT="$1"; NAME="${2:-$(basename "${SCRIPT%.*}")}"; W=".working_dir/$NAME"; mkdir -p "$W"; L="$W/run.log"
for attempt in 1 2 3 4 5 6; do
  echo "=== attempt $attempt $(date +%H:%M:%S)" >> "$L"
  PYTHONUTF8=1 PYTHONUNBUFFERED=1 .venv/Scripts/python.exe main_continuous.py --script "$SCRIPT" --name "$NAME" >> "$L" 2>&1
  code=$?; echo "exit=$code" >> "$L"
  [ -f "$W/final_video.mp4" ] && break
  [ $code = 3 ] && { echo "quality stop: see $W/stopped.json" >> "$L"; break; }
  ok=0; for t in 1 2 3 4 5 6; do curl -s -m 20 -o /dev/null http://127.0.0.1:8001/health && { ok=1; break; }; sleep 20; done
  [ $ok = 1 ] || { echo "planner unreachable for 2 minutes, stopping retries" >> "$L"; break; }
  sleep 15
done
grep -nE "=== attempt|exit=|planner unreachable|Finished" "$L" | tail -6
