"""ComfyUI-backed image and video generators.

Drives any ComfyUI workflow exported with "Save (API Format)". The YAML config
says which node inputs receive the prompt, seed, size and input images, so the
same adapter works for Flux (image) and LTX (video) workflows.

Node inputs are addressed as "<node_id>.<input_name>", e.g. "6.text" means
workflow["6"]["inputs"]["text"]. Any `nodes` entry may be one path or a list.

`overrides` are extra inputs applied per situation ({node_path: value}):
  always                                  every request
  image:  no_reference, refs_<n>, with_reference
  video:  text_to_video, image_to_video, first_last_frame

Video `variants` let each mode use its own workflow file:

    video:
      provider: comfyui
      base_url: http://127.0.0.1:8188
      workflow: configs/comfyui/ltx_i2v_api.json        # image_to_video
      nodes: {prompt: "5536.text", seed: "209:5541.noise_seed", first_frame: "149.image"}
      variants:
        first_last_frame:
          workflow: configs/comfyui/ltx_flf_api.json
          nodes: {prompt: "5536.text", seed: "5628:5543.noise_seed",
                  first_frame: "149.image", last_frame: "5437.image"}
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import aiohttp
from PIL import Image

from interfaces.image_output import ImageOutput
from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

DOWNLOAD_PIECE = 256 * 1024
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".gif"}
MAX_SEED = 2**48 - 1

# One GPU runs one workflow at a time, so requests to the same server are
# serialized here. That keeps per-job timeouts meaningful when ViMax fires many
# shots at once. Keyed by event loop because asyncio primitives are loop-bound.
_SERVER_SLOTS: Dict[tuple, asyncio.Semaphore] = {}


def _server_slot(base_url: str, limit: int) -> asyncio.Semaphore:
    key = (base_url, id(asyncio.get_running_loop()))
    slot = _SERVER_SLOTS.get(key)
    if slot is None:
        slot = _SERVER_SLOTS[key] = asyncio.Semaphore(max(1, int(limit)))
    return slot


class ComfyUIError(RuntimeError):
    pass


# Dropped connections (e.g. an SSH tunnel reconnecting) are retried; ComfyUI keeps
# running the queued job on the server meanwhile.
_NETWORK_ERRORS = (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, ConnectionError, asyncio.TimeoutError)


async def _with_retries(call, what: str, attempts: int = 8, delay: float = 5.0, errors=_NETWORK_ERRORS):
    for attempt in range(1, attempts + 1):
        try:
            return await call()
        except errors as exc:
            if attempt == attempts:
                raise ComfyUIError(f"ComfyUI {what} failed after {attempts} attempts: {exc!r}") from exc
            logger.warning("ComfyUI %s: connection problem (%r), retry %d/%d", what, exc, attempt, attempts - 1)
            await asyncio.sleep(delay)


def _parse_size(size: Any) -> Optional[tuple[int, int]]:
    if not size:
        return None
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return int(size[0]), int(size[1])
    text = str(size).lower().replace("*", "x")
    if "x" not in text:
        return None
    w, h = text.split("x", 1)
    return int(w), int(h)


def _round_to(value: int, multiple: int) -> int:
    if multiple <= 1:
        return value
    return max(multiple, int(round(value / multiple)) * multiple)


class _ComfyUIClient:
    """Shared ComfyUI plumbing: load workflow, upload inputs, queue, poll, download."""

    def __init__(
        self,
        base_url: str,
        workflow: str | Mapping[str, Any],
        nodes: Mapping[str, Any] | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
        api_key: str | None = None,
        output_node: str | None = None,
        timeout_seconds: float = 900,
        poll_interval_seconds: float = 2.0,
        max_concurrent: int = 1,
        rate_limiter: Optional[RateLimiter] = None,
        front: bool = False,
        back: bool = False,
        **_ignored: Any,
    ) -> None:
        self.front = bool(front)  # put this client's jobs ahead of the jobs already waiting on the server
        self.back = bool(back)  # ... or behind every job, also those queued later: they run when the server is free
        if not base_url:
            raise ValueError("ComfyUI base_url is required, e.g. http://127.0.0.1:8188")
        self.base_url = base_url.rstrip("/")
        self.workflow = self._load_workflow(workflow)
        self.nodes = dict(nodes or {})
        self.overrides = {k: dict(v or {}) for k, v in (overrides or {}).items()}
        self.api_key = api_key or None
        self.output_node = str(output_node) if output_node else None
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.max_concurrent = int(max_concurrent)
        self.rate_limiter = rate_limiter
        self._validate_paths()

    # ---- workflow handling -------------------------------------------------

    @staticmethod
    def _load_workflow(workflow: str | Mapping[str, Any]) -> Dict[str, Any]:
        if isinstance(workflow, Mapping):
            data = dict(workflow)
        else:
            path = Path(workflow)
            if not path.exists():
                raise FileNotFoundError(f"ComfyUI workflow file not found: {path.resolve()}")
            data = json.loads(path.read_text(encoding="utf-8"))
        if "nodes" in data and "links" in data:
            raise ValueError(
                "This is a ComfyUI UI workflow, not API format. In ComfyUI use "
                "Workflow > Export (API) and point the config at that file."
            )
        return data

    def _all_paths(self) -> List[str]:
        paths: List[str] = []
        for value in self.nodes.values():
            if isinstance(value, str) and value:
                paths.append(value)
            elif isinstance(value, list):
                paths.extend(v for v in value if isinstance(v, str) and v)
        for mode in self.overrides.values():
            paths.extend(mode.keys())
        return paths

    def _validate_paths(self) -> None:
        for path in self._all_paths():
            node_id, _, field = path.partition(".")
            if not node_id or not field:
                raise ValueError(f"ComfyUI node path '{path}' must look like '<node_id>.<input_name>'")
            if node_id not in self.workflow:
                raise ValueError(f"ComfyUI node '{node_id}' (from '{path}') is not in the workflow")
        if self.output_node and self.output_node not in self.workflow:
            raise ValueError(f"ComfyUI output_node '{self.output_node}' is not in the workflow")

    @staticmethod
    def _set(workflow: Dict[str, Any], path: str, value: Any) -> None:
        """Set a node input; a value of None removes the input (for optional inputs)."""
        node_id, _, field = path.partition(".")
        inputs = workflow[node_id].setdefault("inputs", {})
        if value is None:
            inputs.pop(field, None)
        else:
            inputs[field] = value

    def _set_key(self, workflow: Dict[str, Any], key: str, value: Any) -> None:
        for path in self._node_list(key):
            self._set(workflow, path, value)

    def _apply_mode(self, workflow: Dict[str, Any], mode: str) -> bool:
        values = self.overrides.get(mode)
        if values is None:
            return False
        for path, value in values.items():
            self._set(workflow, path, value)
        return True

    def _node(self, key: str) -> Optional[str]:
        paths = self._node_list(key)
        return paths[0] if paths else None

    def _node_list(self, key: str) -> List[str]:
        value = self.nodes.get(key)
        if isinstance(value, str) and value:
            return [value]
        if isinstance(value, list):
            return [v for v in value if isinstance(v, str) and v]
        return []

    def _fill_common(self, workflow: Dict[str, Any], prompt: str, negative_prompt: Optional[str]) -> None:
        self._set_key(workflow, "prompt", prompt)
        if negative_prompt is not None:
            self._set_key(workflow, "negative_prompt", negative_prompt)
        for seed_path in self._node_list("seed"):
            self._set(workflow, seed_path, random.randint(0, MAX_SEED))
        self._apply_mode(workflow, "always")

    # ---- HTTP --------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def _upload_image(self, session: aiohttp.ClientSession, image_path: str) -> str:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Input image not found: {image_path}")
        data = path.read_bytes()
        filename = f"vimax_{uuid.uuid4().hex}{path.suffix or '.png'}"

        async def upload() -> Dict[str, Any]:
            form = aiohttp.FormData()
            form.add_field("image", data, filename=filename, content_type="application/octet-stream")
            form.add_field("type", "input")
            form.add_field("overwrite", "true")
            async with session.post(f"{self.base_url}/upload/image", data=form, headers=self._headers()) as resp:
                if resp.status != 200:
                    raise ComfyUIError(f"ComfyUI image upload failed ({resp.status}): {(await resp.text())[:500]}")
                return await resp.json(content_type=None)

        info = await _with_retries(upload, "image upload")
        name = info["name"]
        subfolder = info.get("subfolder") or ""
        return f"{subfolder}/{name}" if subfolder else name

    async def _queue(self, session: aiohttp.ClientSession, workflow: Dict[str, Any]) -> str:
        # ComfyUI runs the lowest "number" first; its own counter starts at 0 after each restart
        order = {"front": True} if self.front else {"number": 1e12 + time.time()} if self.back else {}
        payload = {"prompt": workflow, "client_id": uuid.uuid4().hex, **order}

        async def post() -> str:
            async with session.post(f"{self.base_url}/prompt", json=payload, headers=self._headers()) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise ComfyUIError(f"ComfyUI rejected the workflow ({resp.status}): {body[:1500]}")
                return body

        # Only retry when the server was never reached, so a job is not queued twice.
        body = await _with_retries(post, "queue", errors=(aiohttp.ClientConnectorError,))
        data = json.loads(body)
        if data.get("node_errors"):
            raise ComfyUIError(f"ComfyUI node errors: {json.dumps(data['node_errors'])[:1500]}")
        return data["prompt_id"]

    async def _wait(self, session: aiohttp.ClientSession, prompt_id: str) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_seconds
        missing, next_queue_check = 0, loop.time() + 60
        while loop.time() < deadline:
            if loop.time() >= next_queue_check:  # a job that is neither queued nor finished was lost (server restart, cancel)
                next_queue_check = loop.time() + 60
                try:
                    async with session.get(f"{self.base_url}/queue", headers=self._headers()) as resp:
                        queue = await resp.json(content_type=None) if resp.status == 200 else None
                    async with session.get(f"{self.base_url}/history/{prompt_id}", headers=self._headers()) as resp:
                        done = prompt_id in (await resp.json(content_type=None) if resp.status == 200 else {prompt_id: 1})
                    listed = queue is None or any(job[1] == prompt_id for key in ("queue_running", "queue_pending")
                                                  for job in queue.get(key, []))
                    missing = 0 if (listed or done) else missing + 1
                    if missing >= 3:
                        raise ComfyUIError(f"ComfyUI job {prompt_id} is no longer on the GPU server (cancelled or the server restarted)")
                except _NETWORK_ERRORS:
                    pass
            history: Dict[str, Any] = {}
            try:
                async with session.get(f"{self.base_url}/history/{prompt_id}", headers=self._headers()) as resp:
                    if resp.status == 200:
                        history = await resp.json(content_type=None)
            except _NETWORK_ERRORS as exc:
                # The job keeps running on the server; keep polling until the deadline.
                logger.warning("ComfyUI status check for %s failed (%r); still waiting", prompt_id, exc)
                await asyncio.sleep(max(self.poll_interval_seconds, 5.0))
                continue
            entry = history.get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    messages = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    detail = messages[-1][1] if messages else status
                    raise ComfyUIError(f"ComfyUI execution failed: {json.dumps(detail)[:1500]}")
                if status.get("completed", True) and entry.get("outputs"):
                    return entry["outputs"]
            await asyncio.sleep(self.poll_interval_seconds)
        # One last look before giving up: after the PC sleeps the clock jumps past the deadline although the job
        # finished on the server long ago.
        try:
            async with session.get(f"{self.base_url}/history/{prompt_id}", headers=self._headers()) as resp:
                if resp.status == 200:
                    entry = (await resp.json(content_type=None)).get(prompt_id) or {}
                    if (entry.get("status") or {}).get("status_str") != "error" and entry.get("outputs"):
                        return entry["outputs"]
        except _NETWORK_ERRORS:
            pass
        raise ComfyUIError(f"ComfyUI job {prompt_id} did not finish within {self.timeout_seconds:.0f}s")

    def _pick_file(self, outputs: Dict[str, Any], exts: set[str]) -> Dict[str, Any]:
        node_ids = [self.output_node] if self.output_node else list(outputs.keys())
        candidates: List[Dict[str, Any]] = []
        for node_id in node_ids:
            node_out = outputs.get(node_id) or {}
            for files in node_out.values():
                if not isinstance(files, list):
                    continue
                for item in files:
                    if isinstance(item, dict) and Path(item.get("filename", "")).suffix.lower() in exts:
                        candidates.append(item)
        if not candidates:
            raise ComfyUIError(f"ComfyUI job produced no {sorted(exts)} output. Outputs: {json.dumps(outputs)[:1000]}")
        saved = [c for c in candidates if c.get("type") == "output"]
        return (saved or candidates)[-1]

    async def _download(self, session: aiohttp.ClientSession, file_info: Dict[str, Any]) -> bytes:
        params = {
            "filename": file_info["filename"],
            "subfolder": file_info.get("subfolder", ""),
            "type": file_info.get("type", "output"),
        }

        # Results are fetched in small ranges so a slow or dropping link only ever
        # repeats one piece, instead of restarting a multi-megabyte file from zero.
        data = bytearray()
        total: Optional[int] = None

        async def fetch_piece() -> bool:
            """Append the next piece; return True when the file is complete."""
            nonlocal total
            headers = {**self._headers(), "Range": f"bytes={len(data)}-{len(data) + DOWNLOAD_PIECE - 1}"}
            async with session.get(f"{self.base_url}/view", params=params, headers=headers) as resp:
                if resp.status == 200:  # server ignored the range: this is the whole file
                    body = await resp.read()
                    data.clear()
                    data.extend(body)
                    total = len(body)
                    return True
                if resp.status == 416 and total is not None and len(data) >= total:
                    return True
                if resp.status != 206:
                    raise ComfyUIError(f"ComfyUI download failed ({resp.status}) for {file_info['filename']}")
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                    total = int(content_range.rsplit("/", 1)[1])
                piece = await resp.read()
                if not piece:
                    raise aiohttp.ClientPayloadError("empty range response")
                data.extend(piece)
                return total is not None and len(data) >= total

        while True:
            if await _with_retries(fetch_piece, "download", attempts=40, delay=6.0):
                return bytes(data)

    async def _run(self, workflow: Dict[str, Any], uploads: Dict[str, str], exts: set[str],
                   job: str | None = None, queue_only: bool = False) -> tuple[Any, str]:
        """uploads maps node path -> local image path.

        The two halves of one call, for rendering in the background: queue_only returns (job id, "") as soon as the
        job is queued; job=<that id> queues nothing and fetches that job's result.
        """
        if self.rate_limiter:
            await self.rate_limiter.acquire()
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=300)
        async with _server_slot(self.base_url, self.max_concurrent):
            async with aiohttp.ClientSession(timeout=timeout) as session:
                prompt_id = job
                if not prompt_id:
                    for path, local in uploads.items():
                        self._set(workflow, path, await self._upload_image(session, local))
                    prompt_id = await self._queue(session, workflow)
                    logger.info("ComfyUI job queued: %s", prompt_id)
                if queue_only:
                    return prompt_id, ""
                outputs = await self._wait(session, prompt_id)
                file_info = self._pick_file(outputs, exts)
                data = await self._download(session, file_info)
                return data, Path(file_info["filename"]).suffix.lower().lstrip(".")


class ImageGeneratorComfyUI(_ComfyUIClient):
    """Image generation through a ComfyUI workflow (e.g. Flux 2 Klein with references).

    nodes: prompt, negative_prompt, seed, width, height,
           reference_images (LoadImage inputs, filled in order).
    overrides: no_reference, refs_<n> (exactly n references given), with_reference.
    reference_index_offset: ViMax prompts say "Image 0, Image 1"; set 1 to renumber
           them to "Image 1, Image 2" for models that count references from one.
    """

    def __init__(
        self,
        *args: Any,
        default_size: str = "1024x1024",
        size_multiple: int = 16,
        max_side: int | None = None,
        negative_prompt: str | None = None,
        reference_index_offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.default_size = default_size
        self.size_multiple = int(size_multiple)
        self.max_side = int(max_side) if max_side else None
        self.negative_prompt = negative_prompt
        self.reference_index_offset = int(reference_index_offset)
        self._warned: set[str] = set()

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message)

    def _resolve_size(self, size: Any) -> Optional[tuple[int, int]]:
        parsed = _parse_size(size) or _parse_size(self.default_size)
        if not parsed:
            return None
        w, h = parsed
        if self.max_side and max(w, h) > self.max_side:
            scale = self.max_side / max(w, h)
            w, h = int(w * scale), int(h * scale)
        return _round_to(w, self.size_multiple), _round_to(h, self.size_multiple)

    def _renumber(self, prompt: str) -> str:
        if not self.reference_index_offset:
            return prompt
        return re.sub(r"\b([Ii]mage) (\d+)\b",
                      lambda m: f"{m.group(1)} {int(m.group(2)) + self.reference_index_offset}", prompt)

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] | None = None,
        size: Any = None,
        **kwargs: Any,
    ) -> ImageOutput:
        refs = [p for p in (reference_image_paths or []) if p]
        slots = self._node_list("reference_images")
        if refs and not slots:
            self._warn_once("no_slots", "ComfyUI image workflow has no reference_images slots; reference "
                            "images are ignored, so character consistency will be weaker.")
            refs = []
        if len(refs) > len(slots):
            self._warn_once("too_many", f"Got {len(refs)} reference images but the workflow has {len(slots)} "
                            "slots; extra references are dropped.")
            refs = refs[:len(slots)]

        workflow = copy.deepcopy(self.workflow)
        self._fill_common(workflow, self._renumber(prompt) if refs else prompt, self.negative_prompt)

        dims = self._resolve_size(size)
        if dims:
            self._set_key(workflow, "width", dims[0])
            self._set_key(workflow, "height", dims[1])

        uploads: Dict[str, str] = {}
        if refs:
            for slot, ref in zip(slots, refs):
                uploads[slot] = ref
            if not self._apply_mode(workflow, f"refs_{len(refs)}"):
                # No per-count wiring: keep every slot valid by repeating the last reference.
                for slot in slots[len(refs):]:
                    uploads[slot] = refs[-1]
                self._apply_mode(workflow, "with_reference")
        else:
            self._apply_mode(workflow, "no_reference")

        data, _ext = await self._run(workflow, uploads, IMAGE_EXTS)
        image = Image.open(io.BytesIO(data))
        image.load()
        return ImageOutput(fmt="pil", ext="png", data=image.convert("RGB"))


class VideoGeneratorComfyUI(_ComfyUIClient):
    """Video generation through ComfyUI workflows (e.g. LTX-Video).

    ViMax passes reference_image_paths = [first_frame] or [first_frame, last_frame].
    nodes: prompt, negative_prompt, seed, first_frame, last_frame,
           duration (the clip-length input(s) in seconds; set per call with duration=...).
    overrides: always / text_to_video / image_to_video / first_last_frame.
    variants: {mode: {workflow, nodes, overrides, output_node}} to use a different
              workflow file for a mode; the top-level workflow is the fallback.
    """

    MODES = ("text_to_video", "image_to_video", "first_last_frame")

    def __init__(
        self,
        *args: Any,
        timeout_seconds: float = 1800,
        negative_prompt: str | None = None,
        variants: Mapping[str, Mapping[str, Any]] | None = None,
        no_speech_suffix: str | None = None,
        speech_markers: List[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, timeout_seconds=timeout_seconds, **kwargs)
        self.negative_prompt = negative_prompt
        # Models that generate their own audio invent dialogue for silent shots.
        # When none of the speech markers is in the prompt, this text is appended.
        self.no_speech_suffix = no_speech_suffix
        self.speech_markers = list(speech_markers) if speech_markers else ["[Speaker]"]
        self.variants: Dict[str, _ComfyUIClient] = {}
        for mode, cfg in (variants or {}).items():
            if mode not in self.MODES:
                raise ValueError(f"Unknown ComfyUI video variant '{mode}'; expected one of {self.MODES}")
            self.variants[mode] = _ComfyUIClient(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout_seconds=cfg.get("timeout_seconds", self.timeout_seconds),
                poll_interval_seconds=self.poll_interval_seconds,
                max_concurrent=self.max_concurrent,
                rate_limiter=self.rate_limiter,
                workflow=cfg["workflow"],
                nodes=cfg.get("nodes"),
                overrides=cfg.get("overrides"),
                output_node=cfg.get("output_node"),
            )

    def _select(self, n_frames: int) -> tuple[_ComfyUIClient, str]:
        if n_frames >= 2:
            if "first_last_frame" in self.variants:
                return self.variants["first_last_frame"], "first_last_frame"
            if self._node("first_frame") and self._node("last_frame"):
                return self, "first_last_frame"
        if n_frames >= 1:
            if "image_to_video" in self.variants:
                return self.variants["image_to_video"], "image_to_video"
            if self._node("first_frame"):
                return self, "image_to_video"
            logger.warning("ComfyUI video workflow has no first_frame slot; keyframes are ignored.")
        return self.variants.get("text_to_video", self), "text_to_video"

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str] | None = None,
        **kwargs: Any,
    ) -> VideoOutput:
        progress = kwargs.get("progress")
        frames = [p for p in (reference_image_paths or []) if p]
        client, mode = self._select(len(frames))
        if self.no_speech_suffix and not any(marker in prompt for marker in self.speech_markers):
            prompt = f"{prompt.rstrip()}\n{self.no_speech_suffix}"
        workflow = copy.deepcopy(client.workflow)
        client._fill_common(workflow, prompt, self.negative_prompt)

        uploads: Dict[str, str] = {}
        if mode != "text_to_video":
            uploads[client._node("first_frame")] = frames[0]
            last_slot = client._node("last_frame")
            if mode == "first_last_frame":
                uploads[last_slot] = frames[-1]
            elif last_slot and "image_to_video" not in client.overrides:
                logger.warning("Only a first frame was given but the workflow has a last_frame slot and no "
                               "'image_to_video' override; it will use whatever image that slot already holds.")
        client._apply_mode(workflow, mode)
        # per-shot clip length: nodes.duration names the workflow's length input(s), in seconds
        duration = kwargs.get("duration")
        if duration and client._node_list("duration"):
            client._set_key(workflow, "duration", int(round(float(duration))))

        if callable(progress):
            try:
                progress("comfyui_video_start", f"ComfyUI {mode} job started", {"mode": mode})
            except Exception:
                pass
        # queue_only=True returns the job id at once; job=<id> fetches that job's clip (see _run)
        data, ext = await client._run(workflow, uploads, VIDEO_EXTS, job=kwargs.get("job"), queue_only=bool(kwargs.get("queue_only")))
        if kwargs.get("queue_only"):
            return data
        return VideoOutput(fmt="bytes", ext=ext or "mp4", data=data)
