"""Live status page for ViMax runs.

    .venv\\Scripts\\python.exe status_server.py        then open http://127.0.0.1:4190

Reads a run folder under .working_dir (plan files, keyframes, clips), the GPU
queue from ComfyUI and the run log if there is one. Read-only: it never changes
or deletes anything.
"""
from __future__ import annotations

import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".working_dir"
PORT = int(os.environ.get("VIMAX_STATUS_PORT", "4190"))
COMFY = os.environ.get("VIMAX_COMFY_URL", "http://127.0.0.1:8188")
QWEN = os.environ.get("VIMAX_LLM_URL", "http://127.0.0.1:8001/v1")
LOG_CANDIDATES = [WORK / "inspect" / "render_v2.log"]
RUN_SCRIPTS = ("main_script2video", "main_idea2video", "main_continuous", "main_film", "main_agent", "main_mcp")
FILM_CONFIG = os.environ.get("VIMAX_FILM_CONFIG", "configs/film_h3.local.yaml")
DEFAULT_STYLE = "Premium 3D animated film for children, in the style of a modern studio feature: soft rounded shapes, warm light, rich colours"

_cache: dict[str, tuple[float, object]] = {}
_thumbs: dict[tuple[str, float, int], bytes] = {}
_lock = threading.Lock()


def cached(key: str, ttl: float, fn):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = fn()
    with _lock:
        _cache[key] = (now, value)
    return value


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def rel(path: Path, run_dir: Path) -> str:
    return path.relative_to(run_dir).as_posix()


def media(path: Path, run_dir: Path):
    if not path.exists():
        return None
    return {"path": rel(path, run_dir), "v": int(mtime(path))}


def list_runs() -> list[dict]:
    runs = []
    if WORK.exists():
        for d in WORK.iterdir():
            if d.is_dir() and ((d / "characters.json").exists() or (d / "storyboard.json").exists() or (d / "run.log").exists()):
                newest = max((mtime(p) for p in d.rglob("*") if p.is_file()), default=mtime(d))
                runs.append({"name": d.name, "updated": newest})
    return sorted(runs, key=lambda r: -r["updated"])


def gpu_state() -> dict:
    def fetch():
        try:
            with urllib.request.urlopen(COMFY + "/queue", timeout=4) as r:
                q = json.load(r)
        except Exception as exc:
            return {"reachable": False, "error": type(exc).__name__}

        def describe(job):
            prefixes = [n.get("inputs", {}).get("filename_prefix") for n in job[2].values() if isinstance(n, dict)]
            prefixes = [p for p in prefixes if p]
            p = prefixes[0] if prefixes else ""
            if p.startswith("ViMax/qwen_edit"):
                return {"mine": True, "what": "an edited keyframe (Qwen-Image-Edit)"}
            if p.startswith("ViMax/flux"):
                return {"mine": True, "what": "an image (Flux)"}
            if p.startswith("ViMax/minimax_h3"):
                return {"mine": True, "what": "a video clip (MiniMax H3)"}
            if p.startswith("ViMax/ltx_flf"):
                return {"mine": True, "what": "a video clip from start and end frames (LTX)"}
            if p.startswith("ViMax/ltx"):
                return {"mine": True, "what": "a video clip from a start frame (LTX)"}
            return {"mine": False, "what": f"a job from another app ({p or 'unknown'})"}

        return {
            "reachable": True,
            "running": [describe(j) for j in q.get("queue_running", [])],
            "pending": [describe(j) for j in q.get("queue_pending", [])],
        }

    return cached("gpu", 15.0, fetch)


def llm_state() -> dict:
    def fetch():
        try:
            req = urllib.request.Request(QWEN + "/models", headers={"Authorization": "Bearer choose-a-long-secret"})
            with urllib.request.urlopen(req, timeout=4) as r:
                return {"reachable": r.status == 200}
        except Exception as exc:
            return {"reachable": False, "error": type(exc).__name__}

    return cached("llm", 60.0, fetch)


def process_running() -> bool:
    def fetch():
        try:
            out = subprocess.run(
                ["wmic", "process", "where", "name='python.exe'", "get", "CommandLine"],
                capture_output=True, text=True, timeout=8,
            ).stdout
        except Exception:
            return None
        return any(s in out for s in RUN_SCRIPTS)

    return cached("proc", 5.0, fetch)


NOISE = ("ProactorBasePipe", "proactor_events", "asyncio\\events.py", "_context.run", "self._sock.shutdown",
         "ConnectionResetError", "handle: <Handle", "ERROR:asyncio")


def log_tail(run_dir: Path) -> dict:
    for path in [run_dir / "run.log", *LOG_CANDIDATES]:
        if path.exists() and mtime(path) >= mtime(run_dir / "characters.json") - 5:
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            keep, skip_tb = [], False
            for line in lines:
                if any(n in line for n in NOISE):
                    skip_tb = True
                    continue
                if skip_tb and (line.startswith("Traceback") or line.startswith("  ") or line.startswith("    ")):
                    continue
                skip_tb = False
                if line.strip():
                    keep.append(line[:260])
            error = next((l for l in reversed(keep[-12:]) if re.search(r"(Error|Exception):", l)), None)
            exited = next((l for l in reversed(keep[-3:]) if l.startswith("exit=")), None)
            return {"lines": keep[-45:], "error": error, "exit": exited, "updated": mtime(path)}
    return {"lines": [], "error": None, "exit": None, "updated": 0}


def start_film(name: str, script: str, style: str) -> str:
    """Start main_film.py on a script typed into the page. Its output goes to the run's run.log."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:40].strip("_")
    if not name:
        raise ValueError("Give the film a short name (letters and digits).")
    if len(script.strip()) < 40:
        raise ValueError("The script is empty or too short.")
    _cache.pop("proc", None)
    if process_running():
        raise ValueError("A run is already going. Wait for it to finish (or stop it with stop_runs.py) before starting another.")
    run_dir = WORK / name
    if (run_dir / "film.json").exists():
        raise ValueError(f"A film named '{name}' already exists. Choose another name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    script_path = ROOT / "scripts" / "user" / f"{name}.txt"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script, encoding="utf-8")
    log = open(run_dir / "run.log", "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", "main_film.py", "--script", str(script_path), "--name", name,
         "--style", style.strip() or DEFAULT_STYLE, "--config", FILM_CONFIG],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def finish():
        code = proc.wait()
        log.write(f"\nexit={code}\n")
        log.close()

    threading.Thread(target=finish, daemon=True).start()
    _cache.pop("proc", None)
    return name


def build_status(run_name: str | None) -> dict:
    runs = list_runs()
    if not runs:
        return {"runs": [], "run": None}
    names = [r["name"] for r in runs]
    if run_name not in names:
        run_name = names[0]
    run_dir = WORK / run_name

    characters = read_json(run_dir / "characters.json") or []
    storyboard = read_json(run_dir / "storyboard.json") or []
    camera_tree = read_json(run_dir / "camera_tree.json")

    portraits = []
    pdir = run_dir / "character_portraits"
    if pdir.exists():
        for cdir in sorted(pdir.iterdir()):
            if cdir.is_dir():
                views = {v: media(cdir / f"{v}.png", run_dir) for v in ("front", "side", "back")}
                portraits.append({"name": cdir.name.split("_", 1)[-1], "views": views})
    portraits_done = sum(1 for p in portraits for v in p["views"].values() if v)
    one_view = (run_dir / "plan.json").exists() or (run_dir / "film.json").exists()
    views_per_character = 1 if one_view else 3  # continuous and film runs make one portrait each
    portraits_total = max(len(characters), len(portraits)) * views_per_character

    # Runs made with always_last_frame give every shot an end frame.
    cfg = None
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "configs" / "script2video_comfyui.local.yaml").read_text(encoding="utf-8"))
    except Exception:
        pass
    all_end = bool(cfg and cfg.get("always_last_frame") and run_name == Path(str(cfg.get("working_dir", ""))).name)
    if not all_end:
        for sb in storyboard:
            sdir = run_dir / "shots" / str(sb.get("idx"))
            d = read_json(sdir / "shot_description.json") or {}
            if d.get("variation_type") == "small" and ((sdir / "last_frame_selector_output.json").exists() or (sdir / "last_frame.png").exists()):
                all_end = True
                break

    shots = []
    for sb in storyboard:
        idx = sb.get("idx")
        sdir = run_dir / "shots" / str(idx)
        desc = read_json(sdir / "shot_description.json") or {}
        wants_end = (sdir / "last_frame.png").exists() or (sdir / "last_frame_candidates").exists() \
            or (sdir / "last_frame_selector_output.json").exists() or desc.get("variation_type") in ("medium", "large") or all_end

        def frame(kind):
            cdir = sdir / f"{kind}_candidates"
            cands = sorted(cdir.glob("candidate_*.png")) if cdir.exists() else []
            return {
                "image": media(sdir / f"{kind}.png", run_dir),
                "candidates": [media(c, run_dir) for c in cands],
                "prompted": (sdir / f"{kind}_selector_output.json").exists(),
            }

        def reviews(folder, what):
            record = read_json(sdir / folder / "selection.json") or {}
            out = []
            for cand in sorted(record.get("candidates", []), key=lambda c: c.get("index", 0)):
                review = cand.get("review") or {}
                notes = review.get("critical") or review.get("minor") or []
                out.append({
                    "what": what, "attempt": cand.get("index", 0) + 1, "score": review.get("score"),
                    "passed": bool(cand.get("passed")), "chosen": cand.get("index") == record.get("selected_index"),
                    "notes": "; ".join(notes)[:300],
                })
            return out

        shot_reviews = reviews("first_frame_candidates", "Start frame") + reviews("last_frame_candidates", "End frame") + reviews("video_candidates", "Clip")
        text = re.sub(r"<([^<>]+)>", r"\1", sb.get("visual_desc", ""))
        shots.append({
            "idx": idx,
            "camera": sb.get("cam_idx"),
            "text": text,
            "motion": desc.get("motion_desc", ""),
            "audio": desc.get("audio_desc", sb.get("audio_desc", "")),
            "planned": bool(desc),
            "first": frame("first_frame"),
            "last": frame("last_frame"),
            "wants_end": bool(wants_end),
            "clip": media(sdir / "video.mp4", run_dir),
            "reviews": shot_reviews,
        })

    final = media(run_dir / "final_video.mp4", run_dir)
    n = len(shots)
    plans = sum(1 for s in shots if s["planned"])
    frames_total = sum(1 + (1 if s["wants_end"] else 0) for s in shots)
    frames_done = sum((1 if s["first"]["image"] else 0) + (1 if s["wants_end"] and s["last"]["image"] else 0) for s in shots)
    clips_done = sum(1 for s in shots if s["clip"])

    def state(done, total, started=True):
        if total and done >= total:
            return "done"
        return "active" if started and (done or total) else "waiting"

    stages = [
        {"name": "Characters", "detail": f"{len(characters)} found" if characters else "", "state": "done" if characters else "active"},
        {"name": "Portraits", "detail": f"{portraits_done} of {portraits_total}" if portraits_total else "", "state": state(portraits_done, portraits_total, bool(characters))},
        {"name": "Storyboard", "detail": f"{n} shots" if n else "", "state": "done" if n else ("active" if portraits_total and portraits_done >= portraits_total else "waiting")},
        {"name": "Shot plans", "detail": f"{plans} of {n}" if n else "", "state": state(plans, n, bool(n))},
        {"name": "Camera plan", "detail": f"{len(camera_tree)} cameras" if camera_tree else "", "state": "done" if camera_tree else ("active" if n and plans >= n else "waiting")},
        {"name": "Keyframes", "detail": f"{frames_done} of {frames_total}" if frames_total else "", "state": state(frames_done, frames_total, bool(camera_tree))},
        {"name": "Video clips", "detail": f"{clips_done} of {n}" if n else "", "state": state(clips_done, n, bool(camera_tree) and frames_done > 0)},
        {"name": "Final video", "detail": "", "state": "done" if final else ("active" if n and clips_done >= n else "waiting")},
    ]
    # only the first unfinished stage (plus clips, which overlap keyframes) reads as active
    seen_active = False
    for st in stages:
        if st["state"] == "active":
            if seen_active and st["name"] != "Video clips":
                st["state"] = "waiting"
            seen_active = True

    running = process_running()
    gpu = gpu_state()
    log = log_tail(run_dir)
    started = mtime(run_dir / "characters.json") or min((mtime(p) for p in run_dir.rglob("*") if p.is_file()), default=0)
    newest = max((mtime(p) for p in run_dir.rglob("*") if p.is_file()), default=0)

    if final:
        headline, tone = "Finished. The final video is ready.", "done"
    elif running is False:
        headline, tone = "Stopped. No ViMax run is active right now.", "stopped"
    else:
        current = next((st for st in stages if st["state"] == "active"), None)
        mine = [j for j in gpu.get("running", []) if j.get("mine")] if gpu.get("reachable") else []
        others = [j for j in gpu.get("running", []) if not j.get("mine")] if gpu.get("reachable") else []
        ready_for_clip = any(not s["clip"] and s["first"]["image"] and (not s["wants_end"] or s["last"]["image"]) for s in shots)
        if mine and "video clip" in mine[0]["what"] and not ready_for_clip:
            headline = "The GPU is making a short camera-move clip to set up the next shot's start frame."
        elif mine:
            headline = f"The GPU is making {mine[0]['what']}."
        elif others:
            headline = "Waiting for the GPU: it is busy with " + others[0]["what"] + "."
        elif current:
            headline = {
                "Characters": "Reading the script and finding the characters.",
                "Portraits": "Making character portraits.",
                "Storyboard": "Writing the storyboard.",
                "Shot plans": "Planning each shot in detail.",
                "Camera plan": "Working out the camera plan.",
                "Keyframes": "Choosing references and writing prompts for the keyframes.",
                "Video clips": "Preparing the next video clip.",
                "Final video": "Joining the clips into the final video.",
            }.get(current["name"], "Working.")
        else:
            headline = "Starting up."
        tone = "running"

    return {
        "runs": runs, "run": run_name, "headline": headline, "tone": tone, "running": running,
        "started": started, "updated": newest, "ended": final and mtime(run_dir / "final_video.mp4"),
        "now": time.time(), "stages": stages, "characters": characters, "portraits": portraits,
        "shots": shots, "final": final, "gpu": gpu, "llm": llm_state(), "log": log,
    }


def thumbnail(path: Path, width: int) -> bytes:
    key = (str(path), mtime(path), width)
    with _lock:
        if key in _thumbs:
            return _thumbs[key]
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((width, width * 2))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
    data = buf.getvalue()
    with _lock:
        if len(_thumbs) > 400:
            _thumbs.clear()
        _thumbs[key] = data
    return data


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if "json" in ctype or "html" in ctype else "max-age=3600")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _resolve(self, run: str, relpath: str) -> Path | None:
        base = (WORK / run).resolve()
        target = (base / relpath).resolve()
        if WORK.resolve() not in base.parents or base not in target.parents or not target.is_file():
            return None
        return target

    def do_GET(self):
        try:
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                return self._send(200, PAGE.replace("__STYLE__", DEFAULT_STYLE).encode("utf-8"), "text/html; charset=utf-8")
            if url.path == "/api/status":
                body = json.dumps(build_status(q.get("run", [None])[0])).encode("utf-8")
                return self._send(200, body, "application/json")
            if url.path.startswith(("/thumb/", "/media/")):
                _, kind, run, relpath = url.path.split("/", 3)
                target = self._resolve(unquote(run), unquote(relpath))
                if target is None:
                    return self._send(404, b"not found", "text/plain")
                if kind == "thumb":
                    width = max(120, min(1600, int(q.get("w", ["480"])[0])))
                    return self._send(200, thumbnail(target, width), "image/jpeg")
                return self._send_file(target)
            return self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:  # never take the server down for one bad request
            try:
                self._send(500, str(exc).encode("utf-8", "replace"), "text/plain")
            except Exception:
                pass

    do_HEAD = do_GET

    def do_POST(self):
        try:
            # only this page may start runs (a web page on another site must not be able to)
            if urlparse(self.path).path != "/api/start" or self.headers.get("Origin", "") not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
                return self._send(404, b"not found", "text/plain")
            data = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 200_000)) or b"{}")
            try:
                name = start_film(str(data.get("name", "")), str(data.get("script", "")), str(data.get("style", "")))
            except ValueError as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return self._send(200, json.dumps({"run": name}).encode("utf-8"), "application/json")
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    def _send_file(self, target: Path):
        size = target.stat().st_size
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
        with open(target, "rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        extra = {"Accept-Ranges": "bytes"}
        if m:
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._send(206 if m else 200, data, ctype, extra)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ViMax live status</title>
<style>
  :root {
    --table: #e6e9ee;      /* lightbox glass */
    --sheet: #f7f8fa;
    --ink: #14171c;
    --dim: #5b6472;
    --film: #17191d;       /* film base */
    --film-edge: #2a2e35;
    --rule: #cfd5de;
    --live: #0b57d0;       /* rendering now */
    --done: #1a7f4b;
    --stop: #b3261e;
    --display: "Bahnschrift", "DIN Alternate", "Segoe UI", system-ui, sans-serif;
    --body: "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--table); color: var(--ink); font: 15px/1.5 var(--body); }
  a { color: inherit; }
  button, select { font: inherit; }
  :focus-visible { outline: 3px solid var(--live); outline-offset: 2px; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 24px 64px; }

  header { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
  header .name { font: 600 15px var(--display); letter-spacing: .02em; color: var(--dim); }
  header select { background: var(--sheet); border: 1px solid var(--rule); border-radius: 6px; padding: 5px 8px; color: var(--ink); }

  .now { margin: 14px 0 6px; font: 600 clamp(28px, 4.2vw, 46px)/1.12 var(--display); font-stretch: 85%; letter-spacing: -.01em; max-width: 22ch; }
  .now.running { color: var(--live); }
  .now.done { color: var(--done); }
  .now.stopped { color: var(--stop); }
  .facts { display: flex; flex-wrap: wrap; gap: 6px 22px; color: var(--dim); margin-bottom: 22px; }
  .facts b { color: var(--ink); font-weight: 600; }
  .facts .bad b { color: var(--stop); }
  .alert { background: #fbe9e7; border-left: 4px solid var(--stop); padding: 10px 14px; margin: 0 0 20px; border-radius: 0 6px 6px 0; overflow-wrap: anywhere; }

  /* the stage rail is a real sequence, so it is numbered */
  ol.rail { list-style: none; margin: 0 0 30px; padding: 0; display: grid; grid-template-columns: repeat(8, 1fr); gap: 0; border-top: 2px solid var(--rule); counter-reset: st; }
  ol.rail li { counter-increment: st; padding: 10px 10px 0 0; position: relative; }
  ol.rail li::before { content: ""; position: absolute; top: -2px; left: 0; right: 0; height: 2px; background: transparent; }
  ol.rail li.done::before { background: var(--done); }
  ol.rail li.active::before { background: var(--live); animation: pulse 1.6s ease-in-out infinite; }
  ol.rail .t { font: 600 14px var(--display); }
  ol.rail .t::before { content: counter(st) " "; color: var(--dim); font-weight: 400; }
  ol.rail .d { color: var(--dim); font-size: 13px; min-height: 1.4em; }
  ol.rail li.waiting .t { color: var(--dim); font-weight: 400; }
  ol.rail li.active .t { color: var(--live); }
  @keyframes pulse { 50% { opacity: .35; } }

  h2 { font: 600 20px var(--display); margin: 34px 0 12px; }
  h2 small { font: 400 14px var(--body); color: var(--dim); margin-left: 8px; }

  /* film strip: each shot is a strip holding start frame, end frame and clip */
  .strip { background: var(--film); color: #e9edf3; border-radius: 4px; margin-bottom: 14px; padding: 16px 16px 14px;
           background-image: radial-gradient(circle, var(--table) 3.2px, transparent 3.6px), radial-gradient(circle, var(--table) 3.2px, transparent 3.6px);
           background-size: 22px 10px, 22px 10px; background-repeat: repeat-x, repeat-x; background-position: 6px 4px, 6px calc(100% - 4px); }
  .strip .head { display: flex; gap: 14px; align-items: baseline; margin: 6px 0 10px; }
  .strip .no { font: 600 22px var(--display); white-space: nowrap; }
  .strip .txt { color: #b9c1cd; font-size: 14px; max-width: 86ch; }
  .strip .say { color: #ffd98a; font-size: 14px; margin: 0 0 10px; }
  .cells { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .cell { background: #0d0e11; border: 1px solid var(--film-edge); aspect-ratio: 16 / 9; position: relative; display: grid; place-items: center; overflow: hidden; }
  .cell img, .cell video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cell .tag { position: absolute; left: 0; bottom: 0; background: rgba(13,14,17,.82); color: #e9edf3; font-size: 12px; padding: 2px 8px; }
  .cell .wait { color: #7d8794; font-size: 13px; text-align: center; padding: 0 10px; }
  .cell.working { border-color: var(--live); }
  .cell.working .wait { color: #9ec1ff; }
  .reviews { list-style: none; margin: 10px 0 0; padding: 0; font-size: 13px; color: #b9c1cd; }
  .reviews li { padding: 2px 0 2px 12px; border-left: 3px solid #4a515c; margin-bottom: 3px; max-width: 110ch; }
  .reviews li.ok { border-left-color: #2fa36b; }
  .reviews li.no { border-left-color: #d6564c; }
  .reviews li.chosen b { color: #fff; }
  .cands { display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; align-items: center; color: #7d8794; font-size: 12px; }
  .cands img { height: 46px; border: 1px solid var(--film-edge); display: block; }

  .people { display: flex; gap: 18px; flex-wrap: wrap; }
  .person { background: var(--sheet); border: 1px solid var(--rule); border-radius: 6px; padding: 10px; }
  .person .who { font: 600 15px var(--display); margin-bottom: 6px; }
  .person .views { display: flex; gap: 6px; }
  .person .views a, .person .views span { width: 92px; aspect-ratio: 1; background: #dfe3e9; display: grid; place-items: center; color: var(--dim); font-size: 12px; overflow: hidden; }
  .person img { width: 100%; height: 100%; object-fit: cover; display: block; }

  .final video { width: 100%; max-height: 70vh; background: #000; border-radius: 4px; }
  details { margin-top: 34px; }
  summary { cursor: pointer; font: 600 16px var(--display); }
  pre { background: var(--sheet); border: 1px solid var(--rule); border-radius: 6px; padding: 12px; overflow: auto; max-height: 360px; font: 12.5px/1.5 Consolas, "Cascadia Mono", monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
  .empty { background: var(--sheet); border: 1px dashed var(--rule); border-radius: 6px; padding: 22px; color: var(--dim); }

  @media (max-width: 820px) {
    ol.rail { grid-template-columns: repeat(4, 1fr); row-gap: 14px; }
    .cells { grid-template-columns: 1fr; }
  }
  @media (prefers-reduced-motion: reduce) { ol.rail li.active::before { animation: none; } }
  .newfilm { border: 1px solid rgba(128,128,128,.35); border-radius: 6px; padding: 10px 14px; margin: 0 0 16px; }
  .newfilm summary { cursor: pointer; font-weight: 600; }
  .newfilm form { display: grid; gap: 10px; margin-top: 12px; }
  .newfilm label { display: grid; gap: 4px; font-size: 13px; }
  .newfilm input, .newfilm textarea { font: inherit; padding: 8px; border: 1px solid rgba(128,128,128,.5); border-radius: 4px; background: transparent; color: inherit; width: 100%; box-sizing: border-box; }
  .newfilm textarea { font-family: ui-monospace, Consolas, monospace; font-size: 13px; resize: vertical; }
  .newfilm .row { display: flex; gap: 12px; align-items: center; }
  .newfilm button { font: inherit; font-weight: 600; padding: 8px 18px; border-radius: 4px; border: 0; background: #2f6fed; color: #fff; cursor: pointer; }
  .newfilm button:disabled { opacity: .5; cursor: default; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="name">ViMax live status</div>
    <label>Run <select id="run" aria-label="Choose a run"></select></label>
  </header>
  <details id="newfilm" class="newfilm">
    <summary>New film from a script</summary>
    <form id="startform">
      <label>Film name <input id="fname" required maxlength="40" pattern="[A-Za-z0-9_ -]+" placeholder="kind_rabbit"></label>
      <label>Look <input id="fstyle" value="__STYLE__"></label>
      <label>Script <textarea id="fscript" required rows="14" placeholder="INT. PLACE - TIME&#10;What we see. Describe each character once: name (age, look, clothes).&#10;Name: (how) What they say."></textarea></label>
      <div class="row"><button type="submit" id="fgo">Make the film</button><span id="fmsg" role="status"></span></div>
    </form>
  </details>
  <div id="now" class="now" aria-live="polite">Loading…</div>
  <div id="facts" class="facts"></div>
  <div id="alert"></div>
  <ol id="rail" class="rail"></ol>
  <div id="final"></div>
  <div id="shots"></div>
  <div id="people"></div>
  <details id="logbox"><summary>Run log</summary><pre id="log"></pre></details>
</div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let run = new URLSearchParams(location.search).get("run");
const last = {};
function set(id, html) { if (last[id] !== html) { last[id] = html; $(id).innerHTML = html; } }
function dur(sec) {
  sec = Math.max(0, Math.round(sec)); const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60;
  return h ? `${h} h ${m} min` : m ? `${m} min ${s} s` : `${s} s`;
}
const clock = t => t ? new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
const thumb = (m, w) => `/thumb/${encodeURIComponent(run)}/${m.path}?w=${w}&v=${m.v}`;
const full = m => `/media/${encodeURIComponent(run)}/${m.path}?v=${m.v}`;

function frameCell(f, label, waitText, working) {
  if (f.image) return `<a class="cell" href="${full(f.image)}" target="_blank" rel="noopener"><img loading="lazy" src="${thumb(f.image, 640)}" alt="${label}"><span class="tag">${label}</span></a>`;
  return `<div class="cell ${working ? "working" : ""}"><span class="wait">${waitText}</span><span class="tag">${label}</span></div>`;
}
function cands(f, label) {
  if (!f.candidates.length) return "";
  return `<span>${label} candidates:</span>` + f.candidates.map(c => `<a href="${full(c)}" target="_blank" rel="noopener"><img loading="lazy" src="${thumb(c, 200)}" alt="${label} candidate"></a>`).join("");
}

function render(d) {
  if (!d.run) { $("newfilm").open = true; set("now", "No runs yet"); set("facts", ""); set("rail", ""); set("shots", `<div class="empty">Start a run with <code>python main_script2video_comfyui.py</code> and it will appear here.</div>`); return; }
  run = d.run;
  set("run", d.runs.map(r => `<option value="${esc(r.name)}" ${r.name === d.run ? "selected" : ""}>${esc(r.name)}</option>`).join(""));
  const nowEl = $("now"); nowEl.className = "now " + d.tone; if (nowEl.textContent !== d.headline) nowEl.textContent = d.headline;

  const gpu = d.gpu, facts = [];
  const end = d.ended || (d.running === false ? d.updated : d.now);
  if (d.started) facts.push(`<span>Started <b>${clock(d.started)}</b></span><span>${d.ended ? "Took" : d.running === false ? "Ran for" : "Running for"} <b>${dur(end - d.started)}</b></span>`);
  if (d.updated) facts.push(`<span>Last new file <b>${dur(d.now - d.updated)} ago</b></span>`);
  if (!gpu.reachable) facts.push(`<span class="bad">GPU server <b>not reachable (is the SSH tunnel up?)</b></span>`);
  else {
    const mine = gpu.running.filter(j => j.mine).length, other = gpu.running.length - mine;
    facts.push(`<span>GPU <b>${gpu.running.length ? (mine ? "working on this run" : "busy with another app") : "idle"}</b>${gpu.pending.length ? `, ${gpu.pending.length} waiting` : ""}</span>`);
  }
  facts.push(d.llm.reachable ? `<span>Planner (Qwen) <b>online</b></span>` : `<span class="bad">Planner (Qwen) <b>not reachable</b></span>`);
  set("facts", facts.join(""));

  set("alert", d.tone !== "done" && d.log.error ? `<div class="alert"><b>Last error in the log:</b> ${esc(d.log.error)}</div>` : "");
  set("rail", d.stages.map(s => `<li class="${s.state}"><div class="t">${esc(s.name)}</div><div class="d">${esc(s.detail)}</div></li>`).join(""));

  set("final", d.final ? `<h2>Final video</h2><div class="final"><video controls preload="metadata" src="${full(d.final)}"></video></div>` : "");

  const gpuMine = gpu.reachable && gpu.running.some(j => j.mine);
  const firstOpenFrame = d.shots.find(s => !s.first.image || (s.wants_end && !s.last.image));
  const firstOpenClip = d.shots.find(s => !s.clip && s.first.image && (!s.wants_end || s.last.image));
  const shots = d.shots.map(s => {
    const fWork = d.tone === "running" && firstOpenFrame && firstOpenFrame.idx === s.idx;
    const cWork = d.tone === "running" && gpuMine && firstOpenClip && firstOpenClip.idx === s.idx;
    const first = frameCell(s.first, "Start frame", s.first.candidates.length ? "Picking the best candidate" : s.first.prompted ? "Drawing candidates" : "Not started", fWork && !s.first.image);
    const lastC = s.wants_end ? frameCell(s.last, "End frame", s.last.candidates.length ? "Picking the best candidate" : s.last.prompted ? "Drawing candidates" : "Not started", fWork && !!s.first.image && !s.last.image)
                              : `<div class="cell"><span class="wait">No end frame for this shot</span><span class="tag">End frame</span></div>`;
    const clip = s.clip ? `<div class="cell"><video controls preload="metadata" src="${full(s.clip)}"></video></div>`
                        : `<div class="cell ${cWork ? "working" : ""}"><span class="wait">${cWork ? "Rendering now" : "Waiting for its frames"}</span><span class="tag">Clip</span></div>`;
    const say = /\[Speaker\]/.test(s.audio) ? `<p class="say">${esc(s.audio.replace(/\[Speaker\]\s*/g, ""))}</p>` : "";
    const c = cands(s.first, "Start") + cands(s.last, "End");
    const rv = (s.reviews || []).map(r => `<li class="${r.passed ? "ok" : "no"}${r.chosen ? " chosen" : ""}"><b>${esc(r.what)}, try ${r.attempt}:</b> ${r.score ?? "?"}/10, ${r.passed ? "accepted" : "rejected"}${r.chosen ? " (used)" : ""}${r.notes ? ". " + esc(r.notes) : ""}</li>`).join("");
    return `<section class="strip"><div class="head"><span class="no">Shot ${s.idx + 1}</span><span class="txt">${esc(s.motion || s.text)}</span></div>${say}<div class="cells">${first}${lastC}${clip}</div>${c ? `<div class="cands">${c}</div>` : ""}${rv ? `<ul class="reviews" aria-label="Reviewer verdicts">${rv}</ul>` : ""}</section>`;
  }).join("");
  set("shots", d.shots.length ? `<h2>Shots <small>${d.shots.filter(s => s.clip).length} of ${d.shots.length} clips done</small></h2>${shots}` : `<div class="empty">The storyboard isn't written yet. Shots appear here as soon as it is.</div>`);

  set("people", d.portraits.length ? `<h2>Characters</h2><div class="people">` + d.portraits.map(p => `<div class="person"><div class="who">${esc(p.name)}</div><div class="views">` +
    ["front", "side", "back"].map(v => p.views[v] ? `<a href="${full(p.views[v])}" target="_blank" rel="noopener"><img loading="lazy" src="${thumb(p.views[v], 200)}" alt="${esc(p.name)} ${v}"></a>` : `<span>${v}</span>`).join("") + `</div></div>`).join("") + `</div>` : "");

  const logEl = $("log"), text = d.log.lines.join("\n");
  if (last.log !== text) { last.log = text; const atEnd = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 30; logEl.textContent = text || "No log file for this run. Runs started from your own terminal print their log there."; if (atEnd) logEl.scrollTop = logEl.scrollHeight; }
}

async function tick() {
  try {
    const r = await fetch("/api/status" + (run ? "?run=" + encodeURIComponent(run) : ""), {cache: "no-store"});
    render(await r.json());
  } catch (e) {
    const n = $("now"); n.className = "now stopped"; n.textContent = "Status page lost contact with its server.";
  }
}
$("run").addEventListener("change", e => { run = e.target.value; history.replaceState(null, "", "?run=" + encodeURIComponent(run)); Object.keys(last).forEach(k => delete last[k]); tick(); });
$("startform").addEventListener("submit", async e => {
  e.preventDefault();
  const btn = $("fgo"), msg = $("fmsg"); btn.disabled = true; msg.textContent = "Starting…";
  try {
    const r = await fetch("/api/start", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: $("fname").value, style: $("fstyle").value, script: $("fscript").value})});
    const d = await r.json();
    if (!r.ok) { msg.textContent = d.error || "Could not start."; btn.disabled = false; return; }
    msg.textContent = "Started. Progress appears below."; run = d.run; history.replaceState(null, "", "?run=" + encodeURIComponent(run));
    Object.keys(last).forEach(k => delete last[k]); $("newfilm").open = false; $("logbox").open = true; btn.disabled = false; tick();
  } catch (err) { msg.textContent = "Could not reach the status server."; btn.disabled = false; }
});
tick(); setInterval(tick, 3000);
</script>
</body>
</html>
"""


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"ViMax live status: http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
