"""Hands-on tools for directing a film shot by shot (used when a person or Claude is the director).

  director.py image OUT.png  PROMPT_FILE [REF.png ...]      one Flux image; in the prompt the references are Image 0, Image 1, ...
  director.py video OUT.mp4  PROMPT_FILE SECONDS FIRST.png [LAST.png]   one MiniMax H3 clip
  director.py sheet VIDEO.mp4 OUT.jpg [N]                   N evenly spaced frames side by side, to look at a clip
  director.py last  VIDEO.mp4 OUT.png                       the clip's last frame

Film folder commands (used by the studio app; FILM is a folder, N a shot number):
  director.py key   FILM N     shots/NN/key.txt (+ key_refs.txt, one reference path per line, relative to FILM) -> key.png
  director.py clip  FILM N     shots/NN/clip.txt + key.png + seconds from film.json -> clip.mp4, sheet.jpg, last.png, heard.txt
                               (fast draft quality unless FILM/quality.txt says "full")
  director.py start FILM N     puts the same clip on the GPU and returns at once; "clip FILM N" then waits for it and
                               collects it. Lets the next shot be prepared while the GPU renders.
  director.py final FILM N     the shot's draft clip enlarged to 720p by the video upscaler (the same clip, sharper)
                               -> final.mp4 + final_ok.txt; the film then uses it instead of the draft clip
  director.py final FILM all   the same for every draft clip in the film that has no 720p version yet, then build
  director.py build FILM       the shots' clips, in the order and with the trims of edit.json -> final.mp4

Uses the generators of configs/film_h3.local.yaml (set DIRECTOR_CONFIG to change).
"""
import asyncio
import os
import sys
import time

import yaml

os.environ.setdefault("PYTHONUTF8", "1")
CONFIG = os.environ.get("DIRECTOR_CONFIG", "configs/film_h3.local.yaml")
SIZE = "1344x768"
# Workflow settings per quality (configs/comfyui/minimax_h3_api.json: node 139 = clip size, 132 = sampling steps).
# Measured on the GPU server: a 6 s draft clip takes about 48 s, a 6 s full clip about 250 s. Draft steps: 5 of the
# full 8. In samples of 12 to 18 clips, 5 and 6 steps were clean; 4 steps broke the background in 2 of 18.
# Draft is 864x480 (the model needs sizes in steps of 32): the upscaler makes 1296x720 of it, trimmed to 1280x720 in the film.
# Node 300 is the same model with ComfyUI's INT8 attention: 7% faster, same picture.
QUALITY = {"draft": {"139.width": 864, "139.height": 480, "132.steps": 5, "132.model": ["300", 0], "134.model": ["300", 0]},
           "full": {}}
# Real-ESRGAN x2 then down to 720p: 18 s for a 6 s clip, sound passed through. SeedVR2 (seedvr2_upscale_api.json)
# looks the same on this 3D style and takes 56 s.
UPSCALE = os.environ.get("DIRECTOR_UPSCALE", "configs/comfyui/esrgan_upscale_api.json")


def _cfg(section):
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)[section]["init_args"]


def _frames(path, indexes=None, count=None):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if indexes is None:
        indexes = [round(i * (n - 1) / (count - 1)) for i in range(count)]
    out = []
    for i in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i if i >= 0 else n + i)
        ok, frame = cap.read()
        if ok:
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return out


def _image(out, prompt, refs):
    from tools import ImageGeneratorComfyUI
    # front: a picture takes seconds, so it goes ahead of the clips that "start" has waiting on the GPU
    image = asyncio.run(ImageGeneratorComfyUI(**_cfg("image_generator"), front=True).generate_single_image(prompt, refs, size=SIZE))
    image.data.resize((1344, 768)).save(out)


def _video(out, prompt, seconds, frames, quality="full", job=None, queue_only=False):
    """queue_only: put the clip on the GPU and return its job id; job=<that id>: wait for that job and save its clip."""
    from tools import VideoGeneratorComfyUI
    cfg = dict(_cfg("video_generator"))
    cfg.pop("no_speech_suffix", None)  # the director writes the whole prompt, sound included
    overrides = dict(cfg.get("overrides") or {})
    cfg["overrides"] = {**overrides, "always": {**(overrides.get("always") or {}), **QUALITY[quality]}}
    # stay well under the director's 25-minute command limit, so a stuck job fails with a message instead of hanging
    cfg["timeout_seconds"] = min(float(cfg.get("timeout_seconds", 1200)), float(os.environ.get("DIRECTOR_CLIP_TIMEOUT", "1200")))
    video = asyncio.run(VideoGeneratorComfyUI(**cfg).generate_single_video(prompt, frames, duration=seconds, job=job, queue_only=queue_only))
    if queue_only:
        return video
    with open(out, "wb") as f:
        f.write(video.data)


def _sheet(video, out, count=6):
    from PIL import Image
    frames = [Image.fromarray(f).resize((448, 256)) for f in _frames(video, count=count)]
    sheet = Image.new("RGB", (448 * len(frames), 256))
    for i, frame in enumerate(frames):
        sheet.paste(frame, (448 * i, 0))
    sheet.save(out, quality=88)


def _last(video, out):
    from PIL import Image
    Image.fromarray(_frames(video, indexes=[-1])[0]).save(out)


def _read(path):
    return open(path, encoding="utf-8").read().strip()


def _json(path, default):
    import json
    try:
        return json.loads(_read(path))
    except (OSError, ValueError):
        return default


def _shot(film, n):
    return os.path.join(film, "shots", f"{int(n):02d}")


def _plan_shot(film, n):
    for shot in _json(os.path.join(film, "film.json"), {}).get("shots", []):
        if int(shot.get("id", -1)) == int(n):
            return shot
    sys.exit(f"shot {n} is not in {film}/film.json")


def _keep_old(d, name):
    """Move the current try to old/ so a remake never destroys the only copy."""
    path = os.path.join(d, name)
    if os.path.exists(path):
        os.makedirs(os.path.join(d, "old"), exist_ok=True)
        stem, ext = os.path.splitext(name)
        # numbered copies of this file only: "final_1.mp4" must not count "final_sheet_1.jpg"
        count = len([f for f in os.listdir(os.path.join(d, "old")) if f.startswith(stem + "_") and f[len(stem) + 1:-len(ext)].isdigit()]) + 1
        os.replace(path, os.path.join(d, "old", f"{stem}_{count}{ext}"))


def key(film, n):
    d = _shot(film, n)
    refs_file = os.path.join(d, "key_refs.txt")
    refs = [os.path.join(film, line.strip()) for line in _read(refs_file).splitlines() if line.strip()] if os.path.exists(refs_file) else []
    missing = [r for r in refs if not os.path.exists(r)]
    if missing:
        sys.exit(f"reference picture(s) not found: {missing}")
    prompt = _read(os.path.join(d, "key.txt"))
    _image(os.path.join(d, "key_new.png"), prompt, refs)
    _keep_old(d, "key.png")
    os.replace(os.path.join(d, "key_new.png"), os.path.join(d, "key.png"))
    _forget(d, "accepted.txt", "job.json")  # a new picture has not been checked yet, and a clip started from the old one is not its clip


def start(film, n):
    """Put shot n's clip on the GPU and return at once; clip() collects it."""
    import json
    d = _shot(film, n)
    seconds = float(_plan_shot(film, n).get("seconds", 5))
    quality = _film_quality(film)
    job = _video(None, _read(os.path.join(d, "clip.txt")), seconds, [os.path.join(d, "key.png")], quality, queue_only=True)
    with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as f:
        json.dump({"job": job, "quality": quality}, f)
    print(f"shot {int(n)}: the clip is rendering on the GPU; collect it with: clip {film} {int(n)}")
    _final_ahead(film)


def clip(film, n):
    d = _shot(film, n)
    seconds = float(_plan_shot(film, n).get("seconds", 5))
    started = _json(os.path.join(d, "job.json"), {})  # a clip that start() put on the GPU: collect it instead of rendering
    quality = started.get("quality") or _film_quality(film)
    out = os.path.join(d, "clip.mp4")
    if started:  # the director is working ahead: the clips accepted since the last start can be upscaled meanwhile
        _final_ahead(film)
    try:
        _video(os.path.join(d, "clip_new.mp4"), _read(os.path.join(d, "clip.txt")), seconds, [os.path.join(d, "key.png")], quality,
               job=started.get("job"))
    finally:
        _forget(d, "job.json")  # collected or lost: either way the next clip command renders afresh
    for name in ("clip.mp4", "sheet.jpg", "final.mp4"):  # a new clip: its 720p version is out of date
        _keep_old(d, name)
    os.replace(os.path.join(d, "clip_new.mp4"), out)
    _sheet(out, os.path.join(d, "sheet.jpg"))
    _last(out, os.path.join(d, "last.png"))
    _forget(d, "accepted.txt", "final_ok.txt", "final_job.json")
    with open(os.path.join(d, "quality.txt"), "w", encoding="utf-8") as f:
        f.write(quality)
    _hear(out, os.path.join(d, "heard.txt"))
    print(f"quality: {quality}")


def final(film, n):
    """Shot n's draft clip enlarged to 720p. It is the same clip, only sharper, so it needs no second check."""
    if n == "all":
        off = set(_json(os.path.join(film, "edit.json"), {}).get("off", []))
        todo = [int(shot["id"]) for shot in _json(os.path.join(film, "film.json"), {}).get("shots", [])
                if int(shot["id"]) not in off and _is_draft(_shot(film, shot["id"]))
                and os.path.exists(os.path.join(_shot(film, shot["id"]), "clip.mp4"))
                and not os.path.exists(os.path.join(_shot(film, shot["id"]), "final.mp4"))]
        for i, shot_id in enumerate(todo, 1):
            print(f"720p version of shot {shot_id} ({i} of {len(todo)})", flush=True)
            final(film, shot_id)
        build(film)
        return
    d = _shot(film, n)
    source = os.path.join(d, "clip.mp4")
    if not os.path.exists(source):
        sys.exit(f"shot {n} has no clip yet; make and check the clip first")
    if not _is_draft(d):
        sys.exit(f"shot {n}: the clip is already full quality, nothing to do")
    job = _json(os.path.join(d, "final_job.json"), {}).get("job")  # _final_ahead() already put it on the GPU: collect that
    if job:
        # ... unless it is still waiting: head starts sit behind every job, other apps' too, and may never get a turn
        try:
            if job not in _comfy(f"/history/{job}"):
                _comfy("/queue", {"delete": [job]})
                job = None
        except Exception:
            pass  # could not ask: collect it as before
    try:
        video = asyncio.run(_upscaler().generate_single_video("", [source], job=job))
    finally:
        _forget(d, "final_job.json")  # collected or lost: the next final command upscales afresh
    new = os.path.join(d, "final_new.mp4")
    with open(new, "wb") as f:
        f.write(video.data)
    if _size(new)[1] < 700 or abs(_seconds(new) - _seconds(source)) > 0.2:  # never put a wrong file into the film
        os.remove(new)
        sys.exit(f"shot {n}: the upscaler returned a clip of the wrong size or length; the draft clip stays in the film")
    _keep_old(d, "final.mp4")
    os.replace(new, os.path.join(d, "final.mp4"))
    with open(os.path.join(d, "final_ok.txt"), "w", encoding="utf-8") as f:
        f.write("720p version of the checked clip")


def _comfy(path, payload=None):
    """One plain request to the ComfyUI server: GET, or POST when there is a payload."""
    import json
    import urllib.request
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(_cfg("video_generator")["base_url"].rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        body = response.read()
    return json.loads(body) if body.strip() else {}


def _upscaler(back=False):
    from tools import VideoGeneratorComfyUI
    cfg = _cfg("video_generator")
    return VideoGeneratorComfyUI(base_url=cfg["base_url"], api_key=cfg.get("api_key"), workflow=UPSCALE, back=back,
                                 nodes={"first_frame": "1.video"}, output_node="5", timeout_seconds=900)


def _final_ahead(film):
    """In a draft_final film, put the 720p version of every accepted draft clip on the GPU now, behind every clip and
    picture (also those sent later): the GPU makes them whenever it would otherwise wait for the director, and
    "final FILM all" only has to collect them."""
    import json
    if not os.path.exists(os.path.join(film, "quality.txt")) or _read(os.path.join(film, "quality.txt")) != "draft_final":
        return
    for shot in _json(os.path.join(film, "film.json"), {}).get("shots", []):
        d = _shot(film, shot["id"])
        if (os.path.exists(os.path.join(d, "accepted.txt")) and os.path.exists(os.path.join(d, "clip.mp4")) and _is_draft(d)
                and not any(os.path.exists(os.path.join(d, name)) for name in ("final.mp4", "final_job.json", "job.json"))):
            try:
                job = asyncio.run(_upscaler(back=True).generate_single_video("", [os.path.join(d, "clip.mp4")], queue_only=True))
            except Exception as exc:  # only a head start: "final FILM all" makes whatever is missing
                print(f"720p head start for shot {shot['id']} skipped: {exc}")
                return
            with open(os.path.join(d, "final_job.json"), "w", encoding="utf-8") as f:
                json.dump({"job": job}, f)


def _is_draft(d):
    """Clips made before quality.txt existed are full quality."""
    path = os.path.join(d, "quality.txt")
    return os.path.exists(path) and _read(path) == "draft"


def _film_quality(film):
    """FILM/quality.txt is the animator's choice: "draft" or "draft_final" make draft clips, anything else full ones."""
    path = os.path.join(film, "quality.txt")
    return "draft" if os.path.exists(path) and _read(path) in ("draft", "draft_final") else "full"


def _forget(d, *names):
    for name in names:
        if os.path.exists(os.path.join(d, name)):
            os.remove(os.path.join(d, name))


def _hear(video, out):
    heard = None
    try:
        from tools.transcriber import Transcriber
        with open(CONFIG, encoding="utf-8") as f:
            heard = asyncio.run(Transcriber(**yaml.safe_load(f)["transcriber"]).transcribe(video))
    except Exception as exc:  # the speech check is advisory; a clip is still a clip without it
        print(f"speech check failed: {exc}")
    text = "(speech check not available)" if heard is None else (heard or "(nothing heard)")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"heard: {text}")


def _seconds(path):
    import cv2
    cap = cv2.VideoCapture(path)
    frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 24
    cap.release()
    return frames / fps


def _size(path):
    import cv2
    cap = cv2.VideoCapture(path)
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def _film_clip(film, n):
    """The clip of shot n that goes into the film: its 720p version if there is one, else the clip."""
    d = _shot(film, n)
    final_clip = os.path.join(d, "final.mp4")
    return final_clip if os.path.exists(final_clip) and os.path.exists(os.path.join(d, "final_ok.txt")) else os.path.join(d, "clip.mp4")


def build(film):
    """edit.json (the animator's cut) wins over a shot's own "use": [start, end] in film.json (the director's trim)."""
    import subprocess
    import imageio_ffmpeg
    shots = {int(s["id"]): s for s in _json(os.path.join(film, "film.json"), {}).get("shots", [])}
    edit = _json(os.path.join(film, "edit.json"), {})
    order = [n for n in edit.get("order", []) if n in shots] + [n for n in shots if n not in edit.get("order", [])]
    off, trims = set(edit.get("off", [])), edit.get("trim", {})
    inputs, used, lengths, sizes = [], [], [], []
    for n in order:
        path = _film_clip(film, n)
        if n in off or not os.path.exists(path):
            continue
        full = _seconds(path)
        trim = trims.get(str(n))
        start, end = ((trim if trim and any(trim) else shots[n].get("use")) or [0, 0])[:2]
        start, end = float(start or 0), float(end or 0)
        if not 0 <= start < full:
            start = 0.0
        if not start < end <= full:
            end = full
        inputs += ["-ss", str(start), "-t", str(end - start), "-i", path]
        used.append(n)
        lengths.append(end - start)
        sizes.append(_size(path))
    if not used:
        sys.exit("no clips to build a film from")
    fade = float(edit.get("fade", 0) or 0)
    width, height = max(sizes)  # clips of different sizes in one film: every clip is brought to the largest
    if height == 720:
        width = 1280  # the upscaler's 1296x720 is trimmed to standard 720p
    graph = "".join(f"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1,fps=24[s{i}];"
                    for i in range(len(used)))
    if fade and len(used) > 1 and min(lengths) > 2 * fade + 0.5:  # soft cuts: each clip dissolves into the next
        parts, v, a, at = [], "[s0]", "[0:a]", lengths[0]
        for i in range(1, len(used)):
            parts.append(f"{v}[s{i}]xfade=transition=fade:duration={fade}:offset={at - fade:.3f}[v{i}]")
            parts.append(f"{a}[{i}:a]acrossfade=d={fade}[a{i}]")
            v, a, at = f"[v{i}]", f"[a{i}]", at + lengths[i] - fade
        graph += ";".join(parts) + f";{v}fade=t=in:d=0.5[vo];{a}loudnorm=I=-16[ao]"
    else:
        pads = "".join(f"[s{i}][{i}:a]" for i in range(len(used)))
        graph += f"{pads}concat=n={len(used)}:v=1:a=1[v][a];[v]fade=t=in:d=0.5[vo];[a]loudnorm=I=-16[ao]"
    out = os.path.join(film, "final.mp4")
    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", *inputs, "-filter_complex", graph, "-map", "[vo]", "-map", "[ao]",
                           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000",
                           "-movflags", "+faststart", out + ".tmp.mp4"], capture_output=True, text=True)
    if done.returncode:
        sys.exit("ffmpeg failed:\n" + done.stderr[-1500:])
    os.replace(out + ".tmp.mp4", out)
    drafts = [n for n, size in zip(used, sizes) if size[1] < min(height, 720)]
    print(f"film of shots {used}, {sum(lengths) - fade * (len(used) - 1) * bool(fade):.1f} s, {width}x{height}"
          + (f", shots {drafts} are draft clips enlarged without the upscaler" if drafts else "") + f" -> {out}")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    started = time.time()
    if cmd == "key" and len(args) > 2:
        # several pictures are sent to the GPU together: one after the other, a waiting clip slips in between them
        import subprocess
        jobs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "key", args[0], n]) for n in args[1:]]
        failed = [n for n, job in zip(args[1:], jobs) if job.wait()]
        if failed:
            sys.exit(f"the picture of shot(s) {' '.join(failed)} failed; the others are done")
        print(f"key {' '.join(args)} done in {time.time() - started:.0f}s")
        return
    if cmd in ("key", "start", "clip"):  # several shots in one call: start FILM 3 4
        for n in args[1:] or sys.exit(f"{cmd}: which shot?"):
            {"key": key, "start": start, "clip": clip}[cmd](args[0], n)
            print(f"{cmd} shot {int(n)} done at {time.time() - started:.0f}s", flush=True)
        return
    if cmd in ("final", "build"):
        {"final": final, "build": build}[cmd](*args)
        print(f"{cmd} {' '.join(args)} done in {time.time() - started:.0f}s")
        return
    if cmd == "image":
        _image(args[0], _read(args[1]), args[2:])
    elif cmd == "video":
        _video(args[0], _read(args[1]), float(args[2]), args[3:])
    elif cmd == "sheet":
        _sheet(args[0], args[1], int(args[2]) if len(args) > 2 else 6)
    elif cmd == "last":
        _last(args[0], args[1])
    else:
        sys.exit(__doc__)
    print(f"{cmd} -> {args[1] if cmd == 'sheet' or cmd == 'last' else args[0]} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
