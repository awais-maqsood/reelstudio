r"""ViMax Studio: paste a script, Claude Code directs the film, the GPU server renders it.

Everyone signs in (accounts.py): admins also manage the accounts, editors make films, viewers only watch.
A film is seen by its owner (who made it), by the people the owner shares it with, and by admins (access.json).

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

import accounts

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

COOKIE = "studio_session"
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


def access(film: Path) -> dict:
    """access.json of a film: {"owner": name, "shared": [names]}. A film without one (made before accounts existed,
    or by hand) belongs to nobody: only admins see it, and an admin can give it an owner."""
    found = read_json(film / "access.json", {})
    return {"owner": str(found.get("owner") or ""), "shared": [str(n) for n in found.get("shared") or []]}


def can_see(me: dict | None, film: Path) -> bool:
    """me is None when the studio's own code asks (the self-check): no account, no limit."""
    if me is None or me["role"] == "admin":
        return True
    who = access(film)
    return me["name"] == who["owner"] or me["name"] in who["shared"]


def can_manage(me: dict | None, film: Path) -> bool:
    return me is None or me["role"] == "admin" or me["name"] == access(film)["owner"]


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
            raise RuntimeError(f"Busy: {JOB['label']}. Wait for it to finish.")  # no film name: it may be someone else's
        job = JOB = {"film": name, "kind": kind, "label": label, "proc": None, "started": time.time()}

    def body():
        global JOB
        film = film_dir(name)
        try:
            code = run(job)
            if job.get("stopped"):
                log(film, f"--- Stopped by {job['stopped']}.")
            elif code:
                log(film, f"--- Ended with an error (code {code}).")
        except Exception as exc:
            log(film, f"--- Could not run: {exc}")
        finally:
            with _lock:
                JOB = None

    threading.Thread(target=body, daemon=True).start()


def stop(by: str = "you") -> str:
    job = JOB
    if not job:
        return "Nothing is running."
    job["stopped"] = by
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


# ---------- bucket and CDN ----------

def bucket_on() -> bool:
    try:
        import storage
        return storage.enabled()
    except Exception:
        return False


_cdn_wait = 0.0  # the CDN refused a file: it is not asked again before this time


def bucket_notes(film: Path) -> dict:
    """bucket.json of a film: what is in the bucket, per file (final.mp4, shots/03/clip.mp4, shots/03/final.mp4)."""
    note = read_json(film / "bucket.json", {})
    if "files" in note:
        return note["files"]
    return {"final.mp4": note} if note.get("version") else {}  # written before the clips were uploaded too


def save_notes(film: Path, notes: dict):
    (film / "bucket.tmp").write_text(json.dumps({"files": notes}), encoding="utf-8")
    os.replace(film / "bucket.tmp", film / "bucket.json")


def sync_bucket():
    """The film and the clips of its shots (the clip and its 720p version) go to the bucket, each try under a name of
    its own (storage.py); bucket.json in the film folder says what is there. The page plays the CDN copy once the CDN
    is seen to serve it; until then it plays the bucket copy through a signed link (the CDN is asked again every
    2 minutes). If an upload fails, the page plays the local file and the upload is tried again after 2 minutes.
    The bucket copy of a file that is gone here (a clip being remade) is removed."""
    global _cdn_wait
    import storage
    for film in sorted((d for d in FILMS.iterdir() if d.is_dir()), key=lambda d: -version(d / "live.log")):
        notes = bucket_notes(film)
        for rel in [r for r in notes if not (film / r).exists()]:
            try:
                for old in {notes[rel].get("key"), *notes[rel].get("older", [])} - {None}:
                    storage.delete(old)
                del notes[rel]
                save_notes(film, notes)
            except Exception:
                pass  # tried again in the next round
        for path in [film / "final.mp4", *sorted(film.glob("shots/*/clip.mp4")), *sorted(film.glob("shots/*/final.mp4"))]:
            rel, made = path.relative_to(film).as_posix(), version(path)
            note = notes.get(rel, {})
            same = note.get("version") == made
            if not made or time.time() - made < 3 or (same and note.get("url")):
                continue
            if time.time() < (_cdn_wait if same and note.get("key") else note.get("tried", 0) + 120 if same else 0):
                continue
            key = storage.key_for(film.name, rel, made)
            older = [k for k in {note.get("key"), *note.get("older", [])} if k and k != key]  # earlier tries, to remove
            new = {"version": made, "older": older}
            try:
                if note.get("key") == key and note.get("size"):  # already uploaded; only the CDN did not serve it yet
                    size = note["size"]
                else:
                    size = storage.upload(path, key)
                    if version(path) != made:  # remade while it was uploading: the next round takes the new one
                        continue
                new.update(key=key, size=size)
                for old in older:
                    storage.delete(old)
                new["older"] = []
                if time.time() >= _cdn_wait:
                    new["url"] = storage.check_cdn(key, size)  # fails while the CDN refuses the file: signed links then
            except Exception as exc:
                new.update(error=str(exc)[:300], tried=time.time())
                if new.get("key"):
                    _cdn_wait = time.time() + 120
            notes[rel] = new
            save_notes(film, notes)


def bucket_loop():
    while True:
        try:
            if bucket_on():
                sync_bucket()
        except Exception as exc:
            print(f"bucket: {exc}", flush=True)
        time.sleep(20)


# ---------- state for the page ----------

def film_state(name: str, me: dict | None = None) -> dict:
    film = film_dir(name)
    plan = read_json(film / "film.json", {})
    edit = read_json(film / "edit.json", {})

    def media(path: Path):
        return {"url": f"/media/{name}/{path.relative_to(film).as_posix()}?v={version(path)}"} if path.exists() else None

    notes = bucket_notes(film) if bucket_on() else None

    def video(path: Path):
        """A film or clip: played from the CDN, or the bucket by signed link, once that try of it is there."""
        found = media(path)
        if found and notes is not None:
            note = notes.get(path.relative_to(film).as_posix(), {})
            current = note.get("version") == version(path)
            found["bucket"] = "cdn" if current and note.get("url") else "signed" if current and note.get("key") else \
                "error" if current and note.get("error") else "uploading"
            found["bucket_text"] = note.get("error", "") if current else ""
            if found["bucket"] == "cdn":
                found["url"] = note["url"]
            elif found["bucket"] == "signed":  # an address that stays the same; the server answers it with a fresh signed link
                found["url"] += "&from=bucket"
        return found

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
            "key": media(d / "key.png"), "clip": video(d / "clip.mp4"), "sheet": media(d / "sheet.jpg"),
            "key_prompt": read_text(d / "key.txt"), "key_refs": read_text(d / "key_refs.txt"), "clip_prompt": read_text(d / "clip.txt"),
            "heard": read_text(d / "heard.txt"), "accepted": read_text(d / "accepted.txt"),
            "draft": read_text(d / "quality.txt").strip() == "draft",  # clips made before this setting existed are full quality
            "final": video(d / "final.mp4"), "final_ok": approved,  # the 720p version, and whether the film uses it
        })
    refs = [{"name": p.stem, **media(p)} for p in sorted((film / "refs").glob("*.png"))] if (film / "refs").exists() else []
    final = film / "final.mp4"
    live = read_text(film / "live.log").splitlines()[-400:]
    film_media, bucket = video(final), None
    if film_media:
        film_media["download"] = media(final)["url"] + "&download=1"  # always the local file: it downloads under the film's name
        if "bucket" in film_media:
            bucket = {"state": film_media["bucket"], "text": film_media["bucket_text"]}
    return {
        **access(film), "manage": can_manage(me, film),
        "bucket": bucket,
        "name": name, "title": plan.get("title") or name, "script": read_text(film / "script.txt"), "style": read_text(film / "style.txt"),
        "notes": read_text(film / "notes.md"), "shots": shots, "refs": refs, "edit": edit, "final": film_media,
        "stale": bool(final.exists() and (version(film / "edit.json") > version(final) or newest_clip > version(final))),
        "quality": read_text(film / "quality.txt").strip() or "full",  # films made before this setting existed are full quality
        "settings": read_json(film / "settings.json", {"model": "opus", "effort": "medium"}),
        "live": live,
    }


def state(name: str | None, me: dict | None = None) -> dict:
    """What the page shows to this person: only the films they own or that are shared with them (admins: all)."""
    FILMS.mkdir(parents=True, exist_ok=True)
    films = sorted((d for d in FILMS.iterdir() if d.is_dir() and (d / "script.txt").exists() and can_see(me, d)),
                   key=lambda d: -version(d / "live.log"))
    job = JOB
    if job and not can_see(me, film_dir(job["film"])):  # the GPU is busy with someone else's film: say so, and no more
        job = {"film": "", "kind": job["kind"], "label": "The studio is busy with another user's film", "started": job["started"]}
    return {
        "films": [d.name for d in films], "checks": checks(), "models": MODELS, "efforts": EFFORTS, "default_style": DEFAULT_STYLE,
        "qualities": QUALITIES,
        "job": {"film": job["film"], "kind": job["kind"], "label": job["label"], "seconds": int(time.time() - job["started"])} if job else None,
        "film": film_state(name, me) if name and film_dir(name).exists() and can_see(me, film_dir(name)) else None,
    }


# ---------- actions ----------

def act(path: str, body: dict, me: dict | None = None) -> dict:
    name = str(body.get("film", ""))
    if path == "/api/stop":
        job = JOB
        if job and not can_see(me, film_dir(job["film"])):
            raise RuntimeError("The studio is busy with another user's film. Only they or an admin can stop it.")
        return {"message": stop(me["name"] if me else "you")}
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
        if me:
            (film / "access.json").write_text(json.dumps({"owner": me["name"], "shared": []}), encoding="utf-8")
        (film / "quality.txt").write_text(quality, encoding="utf-8")
        start_director(name, None, str(body.get("model", "opus")), str(body.get("effort", "medium")))
        return {"film": name}

    film = film_dir(name)
    if not film.exists() or not can_see(me, film):  # someone else's film answers exactly like one that is not there
        raise ValueError("That film does not exist.")
    if path == "/api/share":  # the owner (or an admin) chooses who else sees the film; an admin can also change the owner
        if not can_manage(me, film):
            raise ValueError("Only the film's owner or an admin can change who sees it.")
        known = {p["name"] for p in accounts.people()}
        who = access(film)
        shared = sorted({n.strip().lower() for n in re.split(r"[,\s]+", str(body.get("shared", ""))) if n.strip()})
        owner = str(body.get("owner", who["owner"])).strip().lower()
        if owner != who["owner"] and me and me["role"] != "admin":
            raise ValueError("Only an admin can change the owner.")
        unknown = [n for n in shared + [owner] * (owner != who["owner"]) if n and n not in known]
        if unknown:
            raise ValueError(f"There is no account called {', '.join(unknown)}.")
        (film / "access.json").write_text(json.dumps({"owner": owner, "shared": [n for n in shared if n != owner]}), encoding="utf-8")
        return {"message": "Saved."}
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

    def send_json(self, payload, status=200, cookie: str | None = None):
        data = json.dumps(payload).encode()
        self.send_response(status)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path, download: str | None = None, fresh: bool = False):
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
        if fresh:  # the page itself: signing in or out must show the other page at once
            self.send_header("Cache-Control", "no-store")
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

    def session(self) -> str | None:
        for part in self.headers.get("Cookie", "").split(";"):
            key, _, value = part.strip().partition("=")
            if key == COOKIE:
                return value
        return None

    def do_GET(self):
        url = urlparse(self.path)
        me = accounts.who(self.session())
        try:
            if url.path == "/":
                self.send_file(ROOT / "studio" / ("index.html" if me else "login.html"), fresh=True)
            elif not me:  # nothing of a film is shown to someone who is not signed in
                self.send_json({"error": "Sign in first."}, 401)
            elif url.path == "/api/state":
                data = state(parse_qs(url.query).get("film", [None])[0], me)
                data["me"] = me
                if me["role"] == "admin":
                    data["people"] = accounts.people()
                self.send_json(data)
            elif url.path.startswith("/media/"):
                _, _, name, *rest = unquote(url.path).split("/")
                film = film_dir(name).resolve()
                path = film.joinpath(*rest).resolve()
                if film not in path.parents or not path.is_file() or not can_see(me, film):
                    self.send_error(404)
                    return
                if "from" in parse_qs(url.query) and path.suffix == ".mp4" and bucket_on():
                    note = bucket_notes(film).get(path.relative_to(film).as_posix(), {})
                    if note.get("key") and note.get("version") == version(path):
                        import storage
                        self.send_response(302)
                        self.send_header("Location", storage.link(note["key"]))
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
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
        path, key = urlparse(self.path).path, self.session()
        me = accounts.who(key)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > (60_000_000 if me else 10_000):
                raise ValueError("That is too large.")
            body = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/login":
                key = accounts.sign_in(body.get("name"), body.get("password"), self.client_address[0])
                self.send_json({"ok": True}, cookie=f"{COOKIE}={key}; Max-Age={accounts.SESSION_SECONDS}; Path=/; HttpOnly; SameSite=Lax")
            elif path == "/api/logout":
                accounts.sign_out(key)
                self.send_json({"ok": True}, cookie=f"{COOKIE}=; Max-Age=0; Path=/; HttpOnly; SameSite=Lax")
            elif not me:
                self.send_json({"error": "Sign in first."}, 401)
            elif path == "/api/password":
                accounts.change_own_password(me["name"], body.get("current"), body.get("new"), key)
                self.send_json({"message": "Password changed. Other computers signed in as you were signed out."})
            elif path.startswith("/api/people/"):
                if me["role"] != "admin":
                    self.send_json({"error": "Only an admin can change accounts."}, 403)
                    return
                what, name = path.rsplit("/", 1)[1], str(body.get("name", "")).strip().lower()
                if what == "add":
                    accounts.add(name, body.get("password"), str(body.get("role")))
                elif what == "role":
                    accounts.set_role(name, str(body.get("role")))
                elif what == "password":
                    accounts.set_password(name, body.get("password"), keep_session=key if name == me["name"] else None)
                elif what == "remove":
                    accounts.remove(name)
                else:
                    raise ValueError("unknown action")
                self.send_json({"ok": True})
            elif me["role"] not in ("admin", "editor"):
                self.send_json({"error": "You can watch films here, but not change them. Ask an admin for editor rights."}, 403)
            else:
                result = act(path, body, me)
                if path in ("/api/new", "/api/say", "/api/make", "/api/finish", "/api/build"):
                    log(film_dir(str(result.get("film") or body.get("film"))), f"--- Asked by {me['name']}")
                self.send_json(result)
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
    import storage
    assert storage.key_for("x", "shots/03/clip.mp4", 5).endswith("/x/shots/03/clip_5.mp4") and storage.url_for("a/b.mp4").startswith("https://"), storage.url_for("a/b.mp4")
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        self_check()
    else:
        FILMS.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=bucket_loop, daemon=True).start()
        print(f"bucket: {'on' if bucket_on() else 'off (no obs.env)'}", flush=True)
        print(f"ViMax Studio: http://{HOST}:{PORT}")
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
