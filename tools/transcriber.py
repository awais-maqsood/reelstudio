"""Hear what is said in a clip (speech to text), to compare it with the script line.

Works with any service that offers the OpenAI-style /audio/transcriptions endpoint (Groq's Whisper,
a Whisper server of your own). Only the clip's sound is sent, as a small mono audio file.
"""
from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
import subprocess
import tempfile
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


def _words(text: str) -> list:
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).split()


def speech_match(expected: str, heard: str) -> float:
    """0-1: how much of the expected line is in what was heard, in order."""
    want, got = _words(expected), _words(heard)
    if not want:
        return 1.0
    if not got:
        return 0.0
    blocks = difflib.SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(want)


class Transcriber:
    def __init__(self, base_url: str, api_key: str = "", model: str = "whisper-large-v3-turbo",
                 language: Optional[str] = None, timeout: float = 120):
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.api_key = api_key
        self.model = model
        self.language = language
        self.timeout = float(timeout)

    @staticmethod
    def _extract_audio(video_path: str, out_path: str) -> bool:
        import imageio_ffmpeg

        done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000",
                               "-b:a", "48k", out_path], capture_output=True)
        return done.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000

    async def transcribe(self, video_path: str) -> Optional[str]:
        """The words heard in the clip; '' if it has no sound track; None if the service could not be reached."""
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "speech.mp3")
            if not await asyncio.to_thread(self._extract_audio, video_path, audio):
                return ""
            form = aiohttp.FormData()
            form.add_field("model", self.model)
            form.add_field("response_format", "json")
            if self.language:
                form.add_field("language", self.language)
            with open(audio, "rb") as f:
                form.add_field("file", f.read(), filename="speech.mp3", content_type="audio/mpeg")
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                    async with session.post(self.url, data=form, headers=headers) as response:
                        if response.status != 200:
                            logger.warning("Speech-to-text answered %s", response.status)
                            return None
                        return str((await response.json()).get("text", "")).strip()
            except Exception as exc:
                logger.warning("Speech-to-text failed (%s)", exc)
                return None
