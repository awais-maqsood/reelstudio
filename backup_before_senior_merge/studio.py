r"""ViMax Studio: paste a script, Claude Code directs the film, the GPU server renders it.

    .venv\Scripts\python.exe studio.py        then open http://127.0.0.1:4200

Claude Code (signed in on this PC) plans the shots, writes the prompts and checks every picture and clip, following
studio/DIRECTOR.md. Pictures (Flux) and clips (MiniMax H3) are made on the GPU server through director.py.
One job runs at a time: the director, or one manual picture / clip / film build.
"""
from __future__ import annotations

import glob
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
FILMS = ROOT / ".working_dir" / "studio"
PORT = int(os.environ.get("STUDIO_PORT", "4200"))
HOST = os.environ.get("STUDIO_HOST", "127.0.0.1")  # on the GPU server: its Tailscale address
COMFY = os.environ.get("VIMAX_COMFY_URL", "http://127.0.0.1:8188")
PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
MODELS = ("opus", "sonnet", "fable", "haiku")
EFFORTS = ("low", "medium", "high")
# quality.txt of a film, read by director.py: draft clips that are then upscaled to 720p / draft clips only / full-size renders only
QUALITIES = ("draft_final", "draft", "full")
DEFAULT_STYLE = ("Premium 3D animated film for children, in the style of a modern studio feature: "
                 "soft rounded shapes, warm light, rich colours")

_lock = threading.Lock()
JOB: dict | None = None  # {"film", "kind", "label", "proc", "started"}
_cache: dict[str, tuple[float, object]] = {}


# ---------- small helpers ----------

def cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (time.time(), value)
    return value


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def version(path: Path) -> int:
    try:
        return int(path.stat().st_mtime)
    except OSError:
        return 0


def film_dir(name: str) -> Path:
    """The folder of a film; refuses names that could leave the studio folder."""
    if not re.fullmatch(r"[a-z0-9_]{1,60}", name or ""):
        raise ValueError("bad film name")
    return FILMS / name


def log(film: Path, text: str):
    with open(film / "live.log", "a", encoding="utf-8") as f:
        for line in str(text).splitlines() or [""]:
            f.write(f"{time.strftime('%H:%M:%S')}  {line}\n")


# ---------- Claude Code ----------

def find_claude() -> str | None:
    """The Claude Code program: STUDIO_CLAUDE, then PATH, then the copy that ships with the desktop app."""
    def find():
        explicit = os.environ.get("STUDIO_CLAUDE")
        if explicit and os.path.exists(explicit):
            return explicit
        on_path = shutil.which("claude")
        if on_path:
            return on_path
        bundled = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"))
        return max(bundled, key=os.path.getmtime) if bundled else None
    return cached("claude", 300, find)


def claude_env() -> dict:
    """A clean environment: settings leaked from a parent Claude session break the sign-in of a child."""
    env = {k: v for k, v in os.environ.items()
           if not (k.upper().startswith(("CLAUDE", "ANTHROPIC")) and k.upper() not in ("ANTHROPIC_API_KEY", "CLAUDE_CONFIG_DIR"))}
    env.update(PYTHONUTF8="1", BASH_DEFAULT_TIMEOUT_MS="1500000", BASH_MAX_TIMEOUT_MS="1800000")
    return env


def checks() -> dict:
    def director():
        exe = find_claude()
        if not exe:
            return {"ok": False, "text": "Claude Code is not installed on this PC"}
        if os.environ.get("ANTHROPIC_API_KEY"):
            return {"ok": True, "text": "ready (API key)"}
        try:
            out = subprocess.run([exe, "auth", "status"], capture_output=True, text=True, timeout=30, env=claude_env()).stdout
            signed_in = bool(json.loads(out).get("loggedIn"))
        except Exception:
            signed_in = False
        return {"ok": signed_in, "text": "ready" if signed_in else "not signed in: run  claude auth login  once", "exe": exe}

    def gpu():
        try:
            with urllib.request.urlopen(COMFY + "/queue", timeout=5) as r:
                q = json.load(r)
        except Exception as exc:
            return {"ok": False, "text": f"GPU server not reachable ({type(exc).__name__}); is the tunnel running?"}
        jobs = q.get("queue_running", []) + q.get("queue_pending", [])
        others = sum(1 for j in jobs if not _ours(j))
        text = "free" if not jobs else f"{len(jobs) - others} of our jobs, {others} from other apps"
        return {"ok": True, "text": text}

    return {"director": cached("check_director", 60, director), "gpu": cached("check_gpu", 10, gpu)}


def _ours(job) -> bool:
    return any(str(n.get("inputs", {}).get("filename_prefix", "")).startswith("ViMax/")
               for n in job[2].values() if isinstance(n, dict))


def describe(event: dict) -> list[str]:
    """One stream-json event from Claude Code as plain lines for the live view."""
    kind = event.get("type")
    lines = []
    if kind == "assistant":
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text" and block.get("text", "").strip():
                lines.append("Director: " + block["text"].strip())
            elif block.get("type") == "tool_use":
                name, args = block.get("name"), block.get("input", {})
                if name == "Bash":
                    command = str(args.get("command", "")).replace(PYTHON + " director.py ", "")
                    lines.append("> makes: " + command)
                elif name in ("Write", "Edit"):
                    lines.append("> writes " + _short(args.get("file_path")))
                elif name == "Read":
                    lines.append("> looks at " + _short(args.get("file_path")))
                else:
                    lines.append(f"> {name}")
    elif kind == "user":
        for block in event.get("message", {}).get("content", []) if isinstance(event.get("message", {}).get("content"), list) else []:
            if block.get("type") == "tool_result" and block.get("is_error"):
                content = block.get("content")
                text = content if isinstance(content, str) else " ".join(c.get("text", "") for c in content or [] if isinstance(c, dict))
                lines.append("! " + (text.strip().splitlines() or [""])[0][:220])
    elif kind == "result":
        denied = len(event.get("permission_denials") or [])
        lines.append(f"Director finished: {event.get('num_turns', '?')} steps, usage worth about "
                     f"${float(event.get('total_cost_usd') or 0):.2f}" + (f", {denied} action(s) refused" if denied else ""))
        if event.get("is_error"):
            lines.append("! " + str(event.get("result", ""))[:400])
    return lines


def _short(path) -> str:
    text = str(path or "").replace("\\", "/")
    return text.split("/.working_dir/studio/", 1)[-1] if "/.working_dir/studio/" in text else text.replace(str(ROOT).replace("\\", "/") + "/", "")


def start_director(name: str, note: str | None, model: str, effort: str):
    film = film_dir(name)
    exe = find_claude()
    if not exe:
        raise RuntimeError("Claude Code is not installed on this PC")
    if model not in MODELS or effort not in EFFORTS:
        raise ValueError("unknown model or effort")
    folder = f".working_dir/studio/{name}"
    # D must be exactly what --allowedTools permits below, or every render is refused
    prompt = (f"FILM = {folder}\nD = {PYTHON} director.py\n"
              # the full path: on the server the project folder is itself called "studio", and a short path was misread
              f"Read {(ROOT / 'studio' / 'DIRECTOR.md').as_posix()} and follow it exactly. "
              + (f"Note from the animator:\n{note}" if note else "Direct the whole film now."))
    session = read_text(film / "session.txt").strip()
    # an absolute rule ("//c/Users/..."): a relative one stops matching if the director changes folder
    posix = film.resolve().as_posix()
    writable = "//" + (posix[0].lower() + posix[2:] if posix[1:2] == ":" else posix.lstrip("/"))
    (film / "settings.json").write_text(json.dumps({"model": model, "effort": effort}), encoding="utf-8")

    def command(resume: bool):
        return [exe, "-p", "--output-format", "stream-json", "--verbose", "--safe-mode", "--model", model, "--effort", effort,
                "--permission-prompts", "none", *(["--resume", session] if resume and session else []),
                "--allowedTools", f"Bash({PYTHON} director.py *)", f"PowerShell({PYTHON} director.py *)", "Read", f"Edit({writable}/**)"]

    def run(job):
        resume = bool(session)
        while True:
            proc = subprocess.Popen(command(resume), cwd=ROOT, env=claude_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", start_new_session=os.name != "nt")
            job["proc"] = proc
            proc.stdin.write(prompt)
            proc.stdin.close()
            spoke = False
            with open(film / "claude.jsonl", "a", encoding="utf-8") as raw:
                for line in proc.stdout:
                    raw.write(line)
                    try:
                        event = json.loads(line)
                    except ValueError:
                        if line.strip():
                            log(film, line.strip())
                        continue
                    if event.get("session_id") and event.get("type") == "system" and event.get("subtype") == "init":
                        (film / "session.txt").write_text(event["session_id"], encoding="utf-8")
                    spoke = spoke or event.get("type") == "assistant"
                    for text in describe(event):
                        log(film, text)
            code = proc.wait()
            if code and resume and not spoke and not job.get("stopped"):
                log(film, "The earlier conversation could not be reopened; starting a new one from the film folder.")
                resume = False
                continue
            return code

    _launch(name, "director", "The director is working" + (f" on your note ({model})" if note else f" ({model})"), run)
    log(film, f"--- Director started ({model}, effort {effort})" + (f": {note}" if note else ""))


def start_tool(name: str, label: str, *args: str):
    film = film_dir(name)

    def run(job):
        proc = subprocess.Popen([str(ROOT / PYTHON), "director.py", *args], cwd=ROOT, env=claude_env(), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", start_new_session=os.name != "nt")
        job["proc"] = proc
        tail = []
        for line in proc.stdout:
            tail = (tail + [line.rstrip()])[-6:]
        code = proc.wait()
        if not job.get("stopped"):
            log(film, "\n".join(tail) if code else (tail[-1] if tail else "done"))
        return code

    _launch(name, "tool", label, run)
    log(film, f"--- {label}")


def _launch(name: str, kind: str, label: str, run):
    global JOB
    with _lock:
        if JOB:
            raise RuntimeError(f"Busy: {JOB['label']} (film {JOB['film']}). Wait for it or press Stop.")
        job = JOB = {"film": name, "kind": kind, "label": label, "proc": None, "started": time.time()}

    def body():
        global JOB
        film = film_dir(name)
        try:
            code = run(job)
            if job.get("stopped"):
                log(film, "--- Stopped by you.")
            elif code:
                log(film, f"--- Ended with an error (code {code}).")
        except Exception as exc:
            log(film, f"--- Could not run: {exc}")
        finally:
            with _lock:
                JOB = None

    threading.Thread(target=body, daemon=True).start()


def stop() -> str:
    job = JOB
    if not job:
        return "Nothing is running."
    job["stopped"] = True
    for started in film_dir(job["film"]).glob("shots/*/*job.json"):  # clips and 720p versions the director had waiting on the GPU are cancelled below
        started.unlink(missing_ok=True)
    proc = job.get("proc")
    if proc and proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(proc.pid, 9)
    try:  # take our own jobs off the GPU; other apps' jobs are left alone
        with urllib.request.urlopen(COMFY + "/queue", timeout=10) as r:
            q = json.load(r)
        waiting = [j[1] for j in q.get("queue_pending", []) if _ours(j)]
        if waiting:
            _post(COMFY + "/queue", {"delete": waiting})
        for job_id in [j[1] for j in q.get("queue_running", []) if _ours(j)]:
            _post(COMFY + "/interrupt", {"prompt_id": job_id})
    except Exception as exc:
        return f"Stopped here, but the GPU server could not be reached to cancel its job ({type(exc).__name__})."
    return "Stopped."


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=15).close()


def save_character(film: Path, name: str, data_url: str):
    """A character picture given by the animator -> refs/<name>_given.png (the director makes the sheet from it)."""
    import base64
    import io
    from PIL import Image
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:30]
    if not name:
        raise ValueError("Give the character a name.")
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    if len(raw) > 15_000_000:
        raise ValueError("That picture is too large (15 MB at most).")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise ValueError(f"The file for {name} is not a picture.")
    image.thumbnail((1600, 1600))
    (film / "refs").mkdir(exist_ok=True)
    image.save(film / "refs" / f"{name}_given.png")
    return name


def write_brief(film: Path, max_seconds: int, given: list[str]):
    lines = [f"- Longest shot allowed: {max_seconds} seconds."]
    lines += [f"- Character given by the animator: {name} -> refs/{name}_given.png" for name in given]
    (film / "brief.md").write_text("# Brief from the animator\n" + "\n".join(lines) + "\n", encoding="utf-8")


# ---------- state for the page ----------

def film_state(name: str) -> dict:
    film = film_dir(name)
    plan = read_json(film / "film.json", {})
    edit = read_json(film / "edit.json", {})

    def media(path: Path):
        return {"url": f"/media/{name}/{path.relative_to(film).as_posix()}?v={version(path)}"} if path.exists() else None

    shots, newest_clip = [], 0
    for shot in plan.get("shots", []) if isinstance(plan.get("shots"), list) else []:
        try:
            number = int(shot.get("id"))
        except (TypeError, ValueError, AttributeError):
            continue
        d = film / "shots" / f"{number:02d}"
        newest_clip = max(newest_clip, version(d / "clip.mp4"), version(d / "final_ok.txt"))
        approved = read_text(d / "final_ok.txt").strip() if (d / "final.mp4").exists() else ""
        shots.append({
            "id": number, "what": str(shot.get("what", "")), "speaker": str(shot.get("speaker", "")),
            "line": str(shot.get("line", "")), "seconds": shot.get("seconds", 5), "use": shot.get("use") or None,
            "tries": len(list((d / "old").glob("clip_*.mp4"))) if (d / "old").exists() else 0,
            "key": media(d / "key.png"), "clip": media(d / "clip.mp4"), "sheet": media(d / "sheet.jpg"),
            "key_prompt": read_text(d / "key.txt"), "key_refs": read_text(d / "key_refs.txt"), "clip_prompt": read_text(d / "clip.txt"),
            "heard": read_text(d / "heard.txt"), "accepted": read_text(d / "accepted.txt"),
            "draft": read_text(d / "quality.txt").strip() == "draft",  # clips made before this setting existed are full quality
            "final": media(d / "final.mp4"), "final_ok": approved,  # the 720p version, and whether the film uses it
        })
    refs = [{"name": p.stem, **media(p)} for p in sorted((film / "refs").glob("*.png"))] if (film / "refs").exists() else []
    final = film / "final.mp4"
    live = read_text(film / "live.log").splitlines()[-400:]
    return {
        "name": name, "title": plan.get("title") or name, "script": read_text(film / "script.txt"), "style": read_text(film / "style.txt"),
        "notes": read_text(film / "notes.md"), "shots": shots, "refs": refs, "edit": edit, "final": media(final),
        "stale": bool(final.exists() and (version(film / "edit.json") > version(final) or newest_clip > version(final))),
        "quality": read_text(film / "quality.txt").strip() or "full",  # films made before this setting existed are full quality
        "settings": read_json(film / "settings.json", {"model": "opus", "effort": "medium"}),
        "live": live,
    }


def state(name: str | None) -> dict:
    FILMS.mkdir(parents=True, exist_ok=True)
    films = sorted((d for d in FILMS.iterdir() if d.is_dir() and (d / "script.txt").exists()), key=lambda d: -version(d / "live.log"))
    job = JOB
    return {
        "films": [d.name for d in films], "checks": checks(), "models": MODELS, "efforts": EFFORTS, "default_style": DEFAULT_STYLE,
        "qualities": QUALITIES,
        "job": {"film": job["film"], "kind": job["kind"], "label": job["label"], "seconds": int(time.time() - job["started"])} if job else None,
        "film": film_state(name) if name and film_dir(name).exists() else None,
    }


# ---------- actions ----------

def act(path: str, body: dict) -> dict:
    name = str(body.get("film", ""))
    if path == "/api/stop":
        return {"message": stop()}
    if path == "/api/new":
        name = re.sub(r"[^a-z0-9]+", "_", str(body.get("name", "")).lower()).strip("_")[:60]
        script = str(body.get("script", "")).strip()
        if not name or len(script) < 20:
            raise ValueError("Give the film a name and paste the script.")
        film = film_dir(name)
        if film.exists():
            raise ValueError(f"A film called {name} already exists. Choose another name.")
        if JOB:
            raise RuntimeError(f"Busy: {JOB['label']}. Wait for it or press Stop.")
        film.mkdir(parents=True)
        (film / "script.txt").write_text(script, encoding="utf-8")
        (film / "style.txt").write_text(str(body.get("style") or DEFAULT_STYLE).strip(), encoding="utf-8")
        try:
            given = [save_character(film, str(c.get("name", "")), str(c.get("data", ""))) for c in body.get("characters") or []]
            max_seconds = int(body.get("max_seconds") or 8)
            if max_seconds not in (6, 8, 10):
                raise ValueError("The longest shot must be 6, 8 or 10 seconds.")
            quality = str(body.get("quality") or QUALITIES[0])
            if quality not in QUALITIES:
                raise ValueError("unknown quality")
        except Exception:
            shutil.rmtree(film)  # nothing was started; the name stays free
            raise
        write_brief(film, max_seconds, given)
        (film / "quality.txt").write_text(quality, encoding="utf-8")
        start_director(name, None, str(body.get("model", "opus")), str(body.get("effort", "medium")))
        return {"film": name}

    film = film_dir(name)
    if not film.exists():
        raise ValueError("That film does not exist.")
    if path == "/api/say":
        note = str(body.get("text", "")).strip()
        if not note:
            raise ValueError("Write a note for the director first.")
        start_director(name, note, str(body.get("model", "opus")), str(body.get("effort", "medium")))
    elif path == "/api/save":  # the prompts of one shot
        d = film / "shots" / f"{int(body['shot']):02d}"
        if not d.exists():
            raise ValueError("That shot has no folder yet.")
        for field, filename in (("key_prompt", "key.txt"), ("key_refs", "key_refs.txt"), ("clip_prompt", "clip.txt")):
            if field in body:
                (d / filename).write_text(str(body[field]).strip() + "\n", encoding="utf-8")
    elif path == "/api/make":  # remake one picture or clip by hand, from the saved prompt
        shot, what = int(body["shot"]), str(body.get("what"))
        labels = {"key": "Remaking the picture", "clip": "Remaking the clip", "final": "Making the 720p version"}
        if what not in labels:
            raise ValueError("unknown thing to make")
        if what == "clip" and not (film / "shots" / f"{shot:02d}" / "key.png").exists():
            raise ValueError("This shot has no picture yet; make the picture first.")
        if what == "final" and not (film / "shots" / f"{shot:02d}" / "clip.mp4").exists():
            raise ValueError("This shot has no clip yet; make the clip first.")
        start_tool(name, f"{labels[what]} of shot {shot}", what, str(film), str(shot))
    elif path == "/api/finish":  # every draft clip in the film -> 720p, then the film is rebuilt; needs no director
        start_tool(name, "Upscaling the film to 720p", "final", str(film), "all")
    elif path == "/api/quality":  # draft or full clips from now on; clips already made stay as they are
        if JOB:
            raise RuntimeError("Wait until the current work has finished, then change the quality.")
        if body.get("quality") not in QUALITIES:
            raise ValueError("unknown quality")
        (film / "quality.txt").write_text(body["quality"], encoding="utf-8")
    elif path == "/api/final_ok":  # the animator takes a shot's 720p version out of the film, or puts it back
        d = film / "shots" / f"{int(body['shot']):02d}"
        if body.get("ok"):
            if not (d / "final.mp4").exists():
                raise ValueError("This shot has no 720p version yet.")
            (d / "final_ok.txt").write_text("720p version of the clip", encoding="utf-8")
        elif (d / "final_ok.txt").exists():
            (d / "final_ok.txt").unlink()
    elif path == "/api/character":  # add or replace a given character on an existing film
        name = save_character(film, str(body.get("name", "")), str(body.get("data", "")))
        with open(film / "brief.md", "a", encoding="utf-8") as f:
            f.write(f"- Character given by the animator: {name} -> refs/{name}_given.png\n")
        log(film, f"--- You added a picture for the character {name}. Tell the director what to do with it.")
    elif path == "/api/seconds":  # the length of one shot; the clip must be remade to use it
        if JOB:
            raise RuntimeError("Wait until the current work has finished, then change the length.")
        seconds = int(body["seconds"])
        if not 5 <= seconds <= 10:
            raise ValueError("A shot is 5 to 10 seconds long.")
        plan = read_json(film / "film.json", {})
        for shot in plan.get("shots", []):
            if int(shot.get("id", -1)) == int(body["shot"]):
                shot["seconds"] = seconds
        (film / "film.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    elif path == "/api/edit":  # the cut: order, removed shots, trims
        edit = body.get("edit") or {}
        clean = {"order": [int(n) for n in edit.get("order", [])], "off": [int(n) for n in edit.get("off", [])],
                 "fade": 0.4 if edit.get("fade") else 0,
                 "trim": {str(int(k)): [max(0.0, float(v[0] or 0)), max(0.0, float(v[1] or 0))] for k, v in (edit.get("trim") or {}).items()}}
        (film / "edit.json").write_text(json.dumps(clean), encoding="utf-8")
    elif path == "/api/build":
        start_tool(name, "Building the film", "build", str(film))
    else:
        raise ValueError("unknown action")
    return {"ok": True}


# ---------- web server ----------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path, download: str | None = None):
        size = path.stat().st_size
        start, end = 0, size - 1
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):  # video players ask for parts of the file
            if match.group(1):
                start = int(match.group(1))
                end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except OSError:
                    return
                left -= len(chunk)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/":
                self.send_file(ROOT / "studio" / "index.html")
            elif url.path == "/api/state":
                self.send_json(state(parse_qs(url.query).get("film", [None])[0]))
            elif url.path.startswith("/media/"):
                _, _, name, *rest = unquote(url.path).split("/")
                film = film_dir(name).resolve()
                path = film.joinpath(*rest).resolve()
                if film not in path.parents or not path.is_file():
                    self.send_error(404)
                    return
                self.send_file(path, f"{name}.mp4" if "download" in parse_qs(url.query) else None)
            else:
                self.send_error(404)
        except ValueError:
            self.send_error(404)
        except OSError:
            pass  # the browser went away

    def do_POST(self):
        if self.headers.get("Origin", "") != f"http://{self.headers.get('Host', '')}":  # only this page may start work
            self.send_json({"error": "not allowed"}, 403)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            self.send_json(act(urlparse(self.path).path, body))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.send_json({"error": str(exc)}, 400)


def self_check():
    """python studio.py check: the parts that need no GPU and no Claude."""
    sample = {"type": "assistant", "message": {"content": [
        {"type": "text", "text": "Shot 1 is right."},
        {"type": "tool_use", "name": "Bash", "input": {"command": f"{PYTHON} director.py clip .working_dir/studio/x 1"}}]}}
    assert describe(sample) == ["Director: Shot 1 is right.", "> makes: clip .working_dir/studio/x 1"], describe(sample)
    for bad in ("", "../x", "a/b", "A"):
        try:
            film_dir(bad)
        except ValueError:
            continue
        raise AssertionError(f"film name {bad!r} was accepted")
    env = claude_env()
    assert not any(k.startswith("CLAUDE") for k in env) and env["BASH_MAX_TIMEOUT_MS"]
    import director  # the two files must agree on what quality.txt may say
    assert all(q.split("_")[0] in director.QUALITY for q in QUALITIES), QUALITIES
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        self_check()
    else:
        FILMS.mkdir(parents=True, exist_ok=True)
        print(f"ViMax Studio: http://{HOST}:{PORT}")
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
