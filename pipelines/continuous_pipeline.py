"""Continuous story pipeline: one unbroken take per scene, checked like a person would.

How it differs from Script2VideoPipeline:

* Every clip starts from the ACTUAL last frame of the previous clip, so the room,
  the clothes and the people carry over pixel for pixel. Scenes in different
  places are joined by a cut.
* The end keyframe of a clip is made by EDITING its start frame with an image
  edit model (Qwen-Image-Edit when configured, else Flux): same room, camera and
  people, only the planned change is applied.
* Nothing is accepted on trust. Every portrait, keyframe and clip goes through:
  - blind yes/no questions answered by the vision model, written from the plan
    ("Is the tray lying on the counter?"). The model is not told the expected
    answers; the code compares them. Narrow questions are answered far more
    reliably than a request for an overall score.
  - standard questions: how many people, is each person wearing their outfit,
    are they the same person as their portrait, any malformed hand or face,
    anyone duplicated;
  - measured checks that need no model: did the edit change anything at all,
    did the light or colour drift, is it blurry, does the clip freeze.
  A result must pass every hard check. Failures are redone with the failed
  checks as instructions; the attempt with the fewest failures is kept.
* The clip's REAL last frame (which the next shot inherits) is checked against
  the plan too, not only the keyframe that was asked for.
* Frozen stretches are cut out when the clips are joined; cutting frames that do
  not change leaves no visible jump.

Files are written in the same layout as Script2VideoPipeline so the status page
and resume-by-rerun both work.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_fixed

from tools.render_backend import RenderBackend, _build_rate_limiter, _instantiate
from utils.provider_presets import resolve_chat_model_config
from utils.robust_json_parser import TrailingCommaTolerantPydanticOutputParser as PydanticOutputParser

logger = logging.getLogger(__name__)

FRAME_SIZE = "1440x816"  # same 30:17 shape as the 1920x1088 clips, so nothing is cropped between steps

LEAVING = re.compile(r"\b(leaves?|leaving|exits?|exiting|walks? out|goes out|steps? out|returns?)\b", re.I)
COMMON_GARMENTS = re.compile(r"\b(shirt|t-shirt|tee|blouse|top|trousers|pants|jeans|shorts|skirt|shoes|boots|sneakers|socks|belt|undershirt)\b", re.I)  # worn by anyone, so they say nothing about a clothes swap


# ----------------------------------------------------------------------------- plan

class PlannedCharacter(BaseModel):
    name: str
    appearance: str = Field(description="Age, gender, build, face, hair. One or two sentences.")
    wardrobe: str = Field(description="The exact clothes worn for the whole story, with colours.")
    gender: str = Field(default="", description="woman, man, girl or boy")
    look: str = Field(default="", description=(
        "How to recognise this person in a picture WITHOUT mentioning clothes, starting with 'the', "
        "e.g. 'the young woman with shoulder-length black hair'."))
    outfit_items: List[str] = Field(default_factory=list, description=(
        "Each distinctive garment or accessory with its colour, e.g. ['red apron', 'white long-sleeved shirt']."))


class CharacterTags(BaseModel):
    name: str
    gender: str
    look: str
    outfit_items: List[str]


class CharacterTagList(BaseModel):
    characters: List[CharacterTags]


TAGS_SYSTEM = """For each character, give:
- gender: woman, man, girl or boy;
- look: how to recognise them in a picture WITHOUT mentioning clothes, starting with 'the', e.g. 'the young woman with shoulder-length black hair' (age, gender, hair, build);
- outfit_items: each distinctive garment or accessory they wear, with its colour, e.g. ['red apron', 'white long-sleeved shirt'].
Two characters must have clearly different looks.

{format_instructions}
Return only the JSON object."""


class Line(BaseModel):
    speaker: str
    text: str = Field(description="The words spoken, taken from the script. At most about 12 words.")
    manner: str = Field(default="", description="How it is said, e.g. smiling, quietly.")


class PersonState(BaseModel):
    name: str
    position: str = Field(description=(
        "Where the person is, relative to things visible in the shot, always saying which side of furniture they are on, "
        "e.g. 'behind the counter', 'in front of the counter on the customer side', 'just inside the open door'."))
    holding: str = Field(default="nothing", description="What the person holds in their hands, or 'nothing'.")


class ObjectState(BaseModel):
    name: str = Field(description="The object, e.g. 'the tray of croissants'.")
    where: str = Field(description="Where it is, e.g. 'on the counter' or 'in Tom's hand'.")


class Moment(BaseModel):
    people: List[PersonState] = Field(default_factory=list, description="Every person visible at this moment.")
    objects: List[ObjectState] = Field(default_factory=list, description="Every key object of the scene.")


class Check(BaseModel):
    question: str = Field(description="A yes/no question about ONE picture, about where a person or object is, what someone holds, or whether a door is open.")
    expected: bool = Field(description="The correct answer: true for yes, false for no.")


class Beat(BaseModel):
    action: str = Field(description=(
        "What happens during these few seconds, written for a video model: ONE main action, in order, naming each person "
        "with a short visual tag, e.g. 'Tom (man in grey coat) pushes the glass door open and steps inside'. "
        "Start with the camera instruction, normally 'Static camera.'"))
    end_state: str = Field(description=(
        "Exactly what the picture looks like when the beat ends: where each person stands, their pose, what they hold, "
        "which doors are open or closed."))
    props_after: str = Field(default="", description=(
        "Where every important object is and what each person holds when the beat ends, for ALL people and objects in the scene. "
        "An object stays where it was put until a later beat moves it."))
    present_after: List[str] = Field(default_factory=list, description="Names of the characters visible when the beat ends.")
    state_after: Moment = Field(default_factory=Moment, description="Where everyone stands and what they hold when the beat ends, and where every key object is.")
    checks: List[Check] = Field(default_factory=list, description=(
        "3 to 6 yes/no questions that tell whether a picture shows the end state correctly. Mix questions whose answer is yes "
        "with questions whose answer is no, e.g. 'Is the tray lying on the counter?' (yes) and 'Is Mia holding the tray?' (no)."))
    lines: List[Line] = Field(default_factory=list, description="Dialogue spoken in this beat, if any.")
    sound: str = Field(default="", description="Non-speech sound, e.g. 'door bell rings, rain outside'.")


class Scene(BaseModel):
    location: str = Field(description="The one room or place of this scene, described in detail: walls, furniture, props, light, time of day.")
    master_shot: str = Field(description=(
        "The single fixed camera framing used for the whole scene. It must show every place where action happens "
        "(for example the counter AND the entrance door), wide enough for all characters."))
    key_props: str = Field(default="", description=(
        "The objects that matter to the story, each with a short visual description so an image model draws the right thing."))
    background_people: bool = Field(default=False, description="True if the script puts other people (a crowd, customers, players) in the scene besides the named characters.")
    opening_frame: str = Field(description="The very first picture: who is in frame, where, in what pose, and where the key objects are. People who enter later are NOT in it.")
    present_at_start: List[str] = Field(description="Names of the characters visible in the opening frame.")
    opening_state: Moment = Field(default_factory=Moment, description="Where everyone stands and what they hold in the opening frame, and where every key object is.")
    opening_checks: List[Check] = Field(default_factory=list, description="3 to 6 yes/no questions that tell whether a picture shows the opening frame correctly.")
    beats: List[Beat]


class StoryPlan(BaseModel):
    style: str
    characters: List[PlannedCharacter]
    scenes: List[Scene]
    checks_reviewed: bool = False
    states_filled: bool = False
    actions_reviewed: bool = False


class BeatAction(BaseModel):
    id: str
    action: str


class BeatActions(BaseModel):
    beats: List[BeatAction]


class Contradiction(BaseModel):
    answer: str = Field(description="yes or no")
    reason: str = Field(default="")


class RewrittenAction(BaseModel):
    action: str


CONTRADICTION_SYSTEM = """You check one beat of a film plan. Answer yes or no.

Answer yes if the planned action makes a person do again something that is already done in the starting situation, or start from a position or state that differs from the starting situation. Example: the starting situation says Mia is already holding the tray, and the action says she takes the tray out of the oven: yes.
Answer no if the action simply continues from the starting situation.

{format_instructions}
Return only the JSON object."""

REWRITE_ACTION_SYSTEM = """Rewrite the planned action of one film beat so that it starts exactly from the starting situation and ends in the end state.
Delete every part of the action that is already true in the starting situation. Example: if the starting situation says Mia is already holding the tray, delete "takes the tray out of the oven" and write "Static camera. Mia carries the tray she is holding to the counter and sets it down."
Keep it to one short main action, keep the camera instruction at the start, keep the people's names and visual tags. Do not add anything that is not needed.

{format_instructions}
Return only the JSON object."""


ACTION_REVIEW_SYSTEM = """You are a continuity supervisor checking a film plan. Each beat is one continuous shot that starts exactly where the previous one ended (the first beat starts from the opening frame).

For each beat, compare its action with the situation it starts from. If the action repeats or contradicts that starting situation (for example the action says someone takes a tray out of the oven but they are already holding the tray), rewrite the action so it starts from the real situation and still ends in the beat's end state, keeping it short and keeping the camera instruction. Keep every other action exactly as it is.

{format_instructions}
Return only the JSON object, with every beat listed."""


class StateEntry(BaseModel):
    id: str
    state: Moment


class StateEntries(BaseModel):
    entries: List[StateEntry]


STATE_FILL_SYSTEM = """You turn film-plan text into a precise state for each moment.

For every moment, list EVERY person who is visible (only the names given as present) with:
- position: where they are relative to things visible in the shot, always saying which side of furniture they are on (e.g. "behind the counter", "in front of the counter on the customer side", "just inside the open door");
- holding: what they hold in their hands, or "nothing".
Then list every key object with where it is.
Use only what the text says or clearly implies, and keep each person's position from the previous moment unless the text moves them. Two people never swap places.

{format_instructions}
Return only the JSON object."""


class CheckSet(BaseModel):
    id: str
    checks: List[Check]


class CheckSets(BaseModel):
    sets: List[CheckSet]


CHECK_REVIEW_SYSTEM = """You review yes/no questions that a checker will answer by looking at ONE picture from a film.

A good question is about one specific person or one specific object and one fact about it: where it is, who holds it, whether a door is open, whether a person is visible. A realistic picture contains ordinary clutter, so a question about a whole place being "empty", "clear", "clean", "tidy" or having "nothing" on it is bad: it fails on any realistic picture. Questions about mood, light, quietness or atmosphere are also bad.

For each set, return the same questions, keeping good ones unchanged and rewriting bad ones into questions about the specific objects that matter in the scene (for example 'Is the counter empty?' answered yes becomes 'Is there a tray of croissants on the counter?' answered no). Drop a bad question if no specific object makes sense. Also drop any question about something the situation text does not state (for example whether an oven door is open when the situation never mentions the oven door): only facts written in the situation may be checked. Keep each set to 2 to 6 questions and keep the expected answers correct for the situation described.

{format_instructions}
Return only the JSON object."""


PLAN_SYSTEM = """You are a film director planning a script as ONE CONTINUOUS TAKE per location, for an AI video model.

Rules:
- One scene per location in the script, in script order. Inside a scene the camera never cuts: a single fixed master shot is used from start to end, so choose a framing that shows every place where something happens.
- Break each scene into beats. Each beat lasts about {seconds} seconds and contains ONE main action. Each beat starts exactly where the previous beat ended.
- Follow the script faithfully and in order. Do not invent events, props or dialogue. Use the script's dialogue word for word, at most one short spoken line per beat.
- A character who arrives later must not be in the opening frame. A person who enters does so through an OPEN doorway (or from the edge of frame) in their own beat: they step inside in one movement, and that beat ends with them just inside, fully visible, face toward the camera or the other person. They walk further in the next beat.
- Keep each person's clothes identical for the whole story, and keep the lighting and time of day identical within a scene.
- Track objects like a continuity supervisor. When someone puts an object down, end_state and props_after must say where it now lies and that their hands are empty, and it must stay there in later beats. When an object is handed over, say who holds it afterwards and that the giver's hands are empty.
- Every beat must contain visible movement from its first second to its last. Never plan a beat where people only stand still, except while someone is speaking.
- For the opening frame (opening_state) and the end of every beat (state_after), write down the full state: for EVERY person in the picture, where they are relative to things visible in the shot, always saying which side of furniture they are on ("behind the counter", "in front of the counter on the customer side"), and what they hold ("nothing" if their hands are empty); and where every key object is. A person keeps their position from the previous state unless the beat moves them, and two people never swap places.
- End states must be definite positions ("Tom stands at the counter"), never movement in progress ("Tom is walking toward the counter").
- Nobody handles their own clothes: never plan someone taking off, putting on, shaking or adjusting a garment. If the script says someone shakes off rain, write that they brush the raindrops off their shoulders with one hand while keeping their coat on.
- Plan only what a video model can show reliably. Every person's face must be visible in the opening frame and at the end of every beat: never place anyone with their back to the camera, and never plan someone turning from facing away to facing the camera. Keep each movement short and in the same part of the frame (a step or two, reaching, turning the head, handing something over). Nobody walks toward the camera or across the whole frame in one beat.
- Choose the opening frame so the first action is short: for example, if someone takes a tray out of an oven and puts it on a counter, place the oven right beside the counter and the person between them, facing the camera.
- opening_checks must also say where the key objects are at the very start, including objects that must NOT be there yet (e.g. 'Is there a tray of croissants on the counter?' answered no when it is still in the oven).
- For every beat, write checks: 3 to 6 yes/no questions that a person could answer by looking at ONE picture of the end of the beat, each about one concrete fact (where a person stands, what someone holds, where an object lies, whether a door is open). Include at least one question whose correct answer is no. Do the same for the opening frame in opening_checks.
- Use about {beats} beats per scene unless the script clearly needs fewer or more.
- Describe people by name and a short visual tag (hair, clothes) every time, because the image and video models do not know the names.
- For every character give gender, a look (how to recognise them WITHOUT their clothes, starting with 'the', e.g. 'the young woman with shoulder-length black hair') and outfit_items (each garment with its colour). Give characters clearly different looks and clearly different clothes colours.
- Write check questions about people using their look, not their name, e.g. 'Is the young woman with black hair holding the tray?'.
- Each beat's action must start from exactly how the previous beat (or the opening frame) ended: never repeat or contradict it (if someone already holds the tray, they do not take it out of the oven again).
- Every check must be about one specific person or object. Never ask whether a place is empty, clear, clean or tidy (a realistic room always has clutter), and never ask about mood or light.

{format_instructions}"""


# ----------------------------------------------------------------------------- review

class Answer(BaseModel):
    id: int
    answer: str = Field(description="yes, no or unclear")
    evidence: str = Field(default="", description="A few words on what you see that gives the answer.")


class Answers(BaseModel):
    answers: List[Answer]


class Count(BaseModel):
    people: int = Field(description="How many people are visible in the picture, counting partly visible people.")
    women: int = Field(default=-1, description="How many of them are women or girls.")
    men: int = Field(default=-1, description="How many of them are men or boys.")
    note: str = Field(default="")


QUESTION_SYSTEM = """You are a careful film continuity checker looking at one picture. Answer each numbered question by looking only at the picture, not by guessing what the story should be. Answer yes, no or unclear, and give a few words of evidence. If something is too small or hidden to judge, answer unclear.

{format_instructions}
Return only the JSON object."""

COUNT_SYSTEM = """Count the people visible in the picture, including people who are only partly visible (for example someone half in the frame or behind a door). Do not count people in posters, photos or reflections. Also say how many of them are women or girls and how many are men or boys.

{format_instructions}
Return only the JSON object."""


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""
    hard: bool = True
    kind: str = "story"  # story, person, body, count, measure


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class RunLock:
    """Only one run may work in a folder at a time: two runs in one folder overwrite each other's shots."""

    def __init__(self, folder: str):
        self.path = os.path.join(folder, "run.lock")

    def __enter__(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    other = int(f.read().strip() or 0)
            except ValueError:
                other = 0
            if other != os.getpid() and _process_alive(other):
                raise RuntimeError(f"Another run (process {other}) is already working in {os.path.dirname(self.path)}. "
                                   "Stop it first with: .venv\\Scripts\\python.exe stop_runs.py")
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        try:
            with open(self.path, encoding="utf-8") as f:
                mine = f.read().strip() == str(os.getpid())
            if mine:
                os.remove(self.path)
        except OSError:
            pass
        return False


class QualityStop(RuntimeError):
    """A result could not be made correctly; stop instead of building on it."""

    def __init__(self, label: str, failures: List[str]):
        self.label = label
        self.failures = failures
        super().__init__(f"{label}: could not be made correctly. Still wrong: " + "; ".join(failures[:6]))


class Verdict(BaseModel):
    checks: List[CheckResult]

    @property
    def failures(self) -> List[CheckResult]:
        return [c for c in self.checks if not c.passed and c.hard]

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def score(self) -> int:
        """0-10 for display: share of checks passed."""
        if not self.checks:
            return 10
        return round(10 * sum(1 for c in self.checks if c.passed) / len(self.checks))

    def fix_text(self) -> str:
        return "; ".join(c.detail or c.name for c in self.failures)[:600]


# ----------------------------------------------------------------------------- picture helpers

def _jpeg_b64(image: Image.Image, max_side: int) -> str:
    image = image.convert("RGB")
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _image_part(label: str, image: Image.Image, max_side: int = 896) -> List[dict]:
    return [{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": _jpeg_b64(image, max_side)}}]


def _halves(image: Image.Image) -> Tuple[Image.Image, Image.Image]:
    """Left and right halves with a little overlap, so small details such as hands are seen larger."""
    w, h = image.size
    return image.crop((0, 0, int(w * 0.56), h)), image.crop((int(w * 0.44), 0, w, h))


def video_frames(path: str) -> List[Any]:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _bgr_to_pil(frame) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _pil_to_bgr(image: Image.Image):
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def contact_sheets(frames: List[Any], count: int = 8, tile_width: int = 640) -> List[Image.Image]:
    """Evenly spaced frames laid out as 2x2 sheets, each tile numbered in time order."""
    if not frames:
        return []
    picks = [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]
    tiles = []
    for n, frame in enumerate(picks, start=1):
        h = round(frame.shape[0] * tile_width / frame.shape[1])
        tile = cv2.resize(frame, (tile_width, h))
        cv2.rectangle(tile, (0, 0), (54, 40), (0, 0, 0), -1)
        cv2.putText(tile, str(n), (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        tiles.append(tile)
    sheets = []
    for start in range(0, len(tiles), 4):
        group = tiles[start:start + 4]
        while len(group) < 4:
            group.append(group[-1])
        sheets.append(_bgr_to_pil(cv2.vconcat([cv2.hconcat(group[:2]), cv2.hconcat(group[2:])])))
    return sheets


# ----------------------------------------------------------------------------- measured checks

def _small(frame, size=(320, 180)):
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype("float32")


def picture_change(a, b) -> float:
    """Mean absolute pixel difference between two pictures (0 = identical)."""
    return float(np.abs(_small(a) - _small(b)).mean())


def colour_shift(a, b) -> float:
    """How far the overall brightness/colour moved, in Lab units (light drift)."""
    la = cv2.cvtColor(cv2.resize(a, (160, 90)), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype("float32").mean(0)
    lb = cv2.cvtColor(cv2.resize(b, (160, 90)), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype("float32").mean(0)
    return float(np.linalg.norm(la - lb))


def match_colour(image: Image.Image, reference: Image.Image) -> Image.Image:
    """Give an edited frame the overall colour and brightness of the frame it was made from (Lab mean/spread transfer),
    so light and colour cannot drift from shot to shot."""
    src = cv2.cvtColor(_pil_to_bgr(image), cv2.COLOR_BGR2LAB).astype("float32")
    ref = cv2.cvtColor(_pil_to_bgr(reference), cv2.COLOR_BGR2LAB).astype("float32")
    for ch in range(3):
        s_mean, s_std = src[..., ch].mean(), src[..., ch].std() + 1e-6
        r_mean, r_std = ref[..., ch].mean(), ref[..., ch].std() + 1e-6
        src[..., ch] = (src[..., ch] - s_mean) * (r_std / s_std) + r_mean
    out = cv2.cvtColor(np.clip(src, 0, 255).astype("uint8"), cv2.COLOR_LAB2BGR)
    return _bgr_to_pil(out)


def sharpness(frame) -> float:
    """Variance of the Laplacian at a fixed size: low means blurry."""
    gray = cv2.cvtColor(cv2.resize(frame, (960, 544), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def motion_profile(frames: List[Any]) -> np.ndarray:
    gray = [cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).astype("float32") for f in frames]
    return np.array([float(np.abs(gray[i] - gray[i - 1]).mean()) for i in range(1, len(gray))])


def still_runs(frames: List[Any], threshold: float = 0.3, window: int = 6) -> List[Tuple[int, int]]:
    """(first, last) frame index of every stretch where the picture barely changes."""
    if len(frames) <= window + 1:
        return []
    smooth = np.convolve(motion_profile(frames), np.ones(window) / window, mode="valid")
    runs, start = [], None
    for i, value in enumerate(smooth):
        if value < threshold and start is None:
            start = i
        elif value >= threshold and start is not None:
            runs.append((start, i + window - 1))
            start = None
    if start is not None:
        runs.append((start, len(frames) - 1))
    return runs


def longest_still_seconds(frames: List[Any], fps: float = 24.0, threshold: float = 0.3, window: int = 6) -> float:
    runs = still_runs(frames, threshold, window)
    return max(((b - a + 1) / fps for a, b in runs), default=0.0)


def ghosting(frames: List[Any], k: int = 8, min_area: float = 0.015) -> Tuple[float, int]:
    """Detect a cross-fade ("ghost"): a person fading out in one place while fading in somewhere else.

    In a fade, wherever the picture changes, the in-between frame is a blend: its pixels sit partway between the before
    and after values. In real movement a pixel is either covered by the person or not, so it stays near one of them.
    Returns (share of changed pixels that are blended at the worst moment, frame number). Calibrated on this project's
    clips: clean clips scored up to 0.76 and ghosts 0.81-1.00, so the limit is 0.79. (A slow face morph scored 0.77; faces are
    covered by the identity checks.)"""
    g = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype("float32"), (3, 3), 0)
         for f in frames]
    best, where = 0.0, 0
    for t in range(k, len(g) - k):
        a, b, m = g[t - k], g[t + k], g[t]
        mask = np.abs(b - a) > 18
        if mask.mean() < min_area:
            continue
        lo, hi, mid = np.minimum(a, b)[mask], np.maximum(a, b)[mask], m[mask]
        span = hi - lo
        share = float(((mid > lo + 0.25 * span) & (mid < hi - 0.25 * span)).mean())
        if share > best:
            best, where = share, t + 1
    return best, where


def jump_frames(frames: List[Any]) -> List[int]:
    """Frames where the picture jumps far more than the clip normally moves (a glitch or a cut)."""
    motion = motion_profile(frames)
    if len(motion) < 10:
        return []
    base = float(np.median(motion)) + 0.5
    return [i + 1 for i, m in enumerate(motion) if m > max(12.0, 6 * base)]


# ----------------------------------------------------------------------------- pipeline

class ContinuousPipeline:
    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
        working_dir: str,
        edit_generator=None,
        image_attempts: int = 5,
        video_attempts: int = 3,
        allow_imperfect: bool = False,
        clip_seconds: int = 6,
        beats_per_scene: int = 5,
        max_still_seconds: float = 1.5,
        keep_still_seconds: float = 0.25,
        min_edit_change: float = 2.5,
        max_colour_shift: float = 9.0,
        min_sharpness_ratio: float = 0.45,
        max_ghosting: float = 0.79,
        max_end_gap: float = 12.0,
        progress: Callable[[str], None] | None = None,
        pass_score: int | None = None,  # kept for old configs; the verdict is now pass/fail per check
    ):
        self.chat_model = chat_model
        self.image_generator = image_generator
        self.edit_generator = edit_generator or image_generator
        self.video_generator = video_generator
        self.working_dir = working_dir
        self.image_attempts = int(image_attempts)
        self.video_attempts = int(video_attempts)
        # False: when nothing passes every check, stop and report instead of building the film on a wrong result
        self.allow_imperfect = bool(allow_imperfect)
        self.clip_seconds = int(clip_seconds)
        self.beats_per_scene = int(beats_per_scene)
        self.max_still_seconds = float(max_still_seconds)
        self.keep_still_seconds = float(keep_still_seconds)
        self.min_edit_change = float(min_edit_change)
        self.max_colour_shift = float(max_colour_shift)
        self.min_sharpness_ratio = float(min_sharpness_ratio)
        self.max_ghosting = float(max_ghosting)
        self.max_end_gap = float(max_end_gap)
        self._say = progress or (lambda message: print(message, flush=True))
        os.makedirs(working_dir, exist_ok=True)

    @classmethod
    def init_from_config(cls, config_path: str, working_dir: str | None = None):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        chat_model = init_chat_model(**resolve_chat_model_config(config["chat_model"]["init_args"]))
        backend = RenderBackend.from_config(config)
        edit = None
        if config.get("edit_generator"):
            section = config["edit_generator"]
            edit = _instantiate(section, _build_rate_limiter(section))
        options = dict(config.get("continuous") or {})
        configured_dir = options.pop("working_dir", None) or config["working_dir"]
        return cls(chat_model=chat_model, image_generator=backend.image_generator, edit_generator=edit,
                   video_generator=backend.video_generator, working_dir=working_dir or configured_dir, **options)

    # ---- small helpers -----------------------------------------------------

    def _path(self, *parts: str) -> str:
        path = os.path.join(self.working_dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def _dir(self, *parts: str) -> str:
        path = os.path.join(self.working_dir, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def _load(path: str):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def _save(path: str, data) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    @retry(stop=stop_after_attempt(4), wait=wait_fixed(3), reraise=True)
    async def _ask(self, model_cls, system: str, human_content) -> Any:
        parser = PydanticOutputParser(pydantic_object=model_cls)
        messages = [SystemMessage(content=system.replace("{format_instructions}", parser.get_format_instructions())),
                    HumanMessage(content=human_content)]
        return await (self.chat_model | parser).ainvoke(messages)

    def _character(self, plan: StoryPlan, name: str) -> Optional[PlannedCharacter]:
        return next((c for c in plan.characters if c.name == name), None)

    def _wardrobe_text(self, characters: List[PlannedCharacter], names: Optional[List[str]] = None) -> str:
        chosen = [c for c in characters if names is None or c.name in names]
        return "\n".join(f"- {c.name}: {c.appearance} Wears: {c.wardrobe}" for c in chosen)

    def _tag(self, plan: StoryPlan, name: str) -> str:
        c = self._character(plan, name)
        return f"{name} ({c.wardrobe})" if c else name

    def _look(self, plan: StoryPlan, name: str) -> str:
        c = self._character(plan, name)
        return (c.look if c and c.look else f"the person called {name}").strip()

    def _unname(self, plan: StoryPlan, text: str) -> str:
        """Replace character names with how they look, because the checker cannot know names."""
        for c in sorted(plan.characters, key=lambda c: -len(c.name)):
            look = self._look(plan, c.name)
            text = re.sub(rf"\b{re.escape(c.name)}'s\b", f"{look}'s", text)
            text = re.sub(rf"\b{re.escape(c.name)}\b", look, text)
        return text

    @staticmethod
    def _gender(c: PlannedCharacter) -> str:
        g = (c.gender or "").lower()
        if not g:
            text = f" {c.appearance.lower()} "
            if re.search(r"\b(female|woman|girl|lady|she)\b", text):
                g = "woman"
            elif re.search(r"\b(male|man|boy|guy|he)\b", text):
                g = "man"
        return "woman" if g in ("woman", "girl", "female") else ("man" if g in ("man", "boy", "male") else "")

    async def _review_actions(self, plan: StoryPlan) -> bool:
        """Find beats whose action contradicts the situation they start from, one narrow question per beat, and
        rewrite only those. Runs once per plan."""
        if plan.actions_reviewed:
            return False
        changed = []
        for s_idx, scene in enumerate(plan.scenes):
            before = scene.opening_frame
            for b_idx, beat in enumerate(scene.beats):
                text = f"STARTING SITUATION: {before}\nPLANNED ACTION: {beat.action}\nEND STATE: {beat.end_state}"
                try:
                    verdict: Contradiction = await self._ask(Contradiction, CONTRADICTION_SYSTEM, text)
                    if verdict.answer.strip().lower().startswith("y"):
                        for _ in range(3):  # a rewrite counts only if it no longer contradicts the starting situation
                            new: RewrittenAction = await self._ask(RewrittenAction, REWRITE_ACTION_SYSTEM, text)
                            candidate = new.action.strip()
                            if not candidate:
                                continue
                            again: Contradiction = await self._ask(Contradiction, CONTRADICTION_SYSTEM,
                                                                   f"STARTING SITUATION: {before}\nPLANNED ACTION: {candidate}\nEND STATE: {beat.end_state}")
                            if not again.answer.strip().lower().startswith("y"):
                                changed.append(f"beat {b_idx + 1}: {beat.action[:110]} -> {candidate[:110]}")
                                beat.action = candidate
                                break
                except Exception as exc:
                    logger.warning("Continuity check of beat %d failed (%s)", b_idx + 1, exc)
                before = f"{beat.end_state} {beat.props_after}"
        plan.actions_reviewed = True
        self._say(f"🔎 Reviewed the plan's continuity ({len(changed)} action(s) rewritten).")
        for c in changed:
            self._say(f"     {c}")
        return True

    async def _fill_states(self, plan: StoryPlan) -> bool:
        """Write the full who-is-where / who-holds-what state for every moment of plans that lack it. Runs once per plan."""
        if plan.states_filled:
            return False
        listing = []
        for s_idx, scene in enumerate(plan.scenes):
            listing.append({"id": f"s{s_idx}-open", "present": scene.present_at_start, "key_objects": scene.key_props,
                            "text": scene.opening_frame})
            for b_idx, beat in enumerate(scene.beats):
                listing.append({"id": f"s{s_idx}-b{b_idx}", "present": beat.present_after, "key_objects": scene.key_props,
                                "action": beat.action, "text": f"{beat.end_state} {beat.props_after}"})
        try:
            result: StateEntries = await self._ask(StateEntries, STATE_FILL_SYSTEM, json.dumps(listing, ensure_ascii=False, indent=1))
        except Exception as exc:
            logger.warning("Could not fill the plan's states (%s)", exc)
            return False
        by_id = {e.id: e.state for e in result.entries}
        for s_idx, scene in enumerate(plan.scenes):
            if not scene.opening_state.people and f"s{s_idx}-open" in by_id:
                scene.opening_state = by_id[f"s{s_idx}-open"]
            for b_idx, beat in enumerate(scene.beats):
                if not beat.state_after.people and f"s{s_idx}-b{b_idx}" in by_id:
                    beat.state_after = by_id[f"s{s_idx}-b{b_idx}"]
        known = {c.name for c in plan.characters}
        for scene in plan.scenes:  # drop people the plan does not know or who are not present
            scene.opening_state.people = [p for p in scene.opening_state.people if p.name in known and p.name in scene.present_at_start]
            for beat in scene.beats:
                beat.state_after.people = [p for p in beat.state_after.people if p.name in known and p.name in beat.present_after]
        plan.states_filled = True
        self._say("🔎 Wrote down where everyone stands and what they hold at every moment.")
        return True

    def _state_checks(self, plan: StoryPlan, state: Optional[Moment], present: List[str]) -> List[Tuple[str, bool, str, str]]:
        """Complete checks generated from the state: everyone in their own place, nobody in someone else's place,
        everyone holding exactly what they should, every key object where it should be."""
        if state is None:
            return []
        out: List[Tuple[str, bool, str, str]] = []
        people = [p for p in state.people if p.name in present]
        for p in people:
            look = self._look(plan, p.name)
            pos = self._unname(plan, p.position)
            out.append((f"Is {look} {pos}?", True, f"{p.name} is {p.position}", "place"))
            for o in people:
                if o.name != p.name and o.position.strip().lower() != p.position.strip().lower():
                    out.append((f"Is {self._look(plan, o.name)} {pos}?", False, f"{o.name} is not {p.position}", "place-not"))
            held = (p.holding or "").strip().lower()
            if held in ("", "nothing", "none", "empty", "empty-handed", "nothing in their hands"):
                out.append((f"Is {look} holding anything in their hands?", False, f"{p.name}'s hands are empty", "hold"))
            else:
                thing = self._unname(plan, p.holding)
                out.append((f"Is {look} holding {thing}?", True, f"{p.name} holds {p.holding}", "hold"))
                for o in people:
                    if o.name != p.name:
                        out.append((f"Is {self._look(plan, o.name)} holding {thing}?", False, f"{o.name} does not hold {p.holding}", "hold-not"))
        for obj in state.objects:
            out.append((f"Is {self._unname(plan, obj.name)} {self._unname(plan, obj.where)}?", True, f"{obj.name} is {obj.where}", "object"))
        return out

    async def _review_checks(self, plan: StoryPlan) -> bool:
        """Rewrite vague checks ('Is the counter empty?') into checks about specific objects. Runs once per plan."""
        if plan.checks_reviewed:
            return False
        listing = []
        for s_idx, scene in enumerate(plan.scenes):
            listing.append({"id": f"s{s_idx}-open", "situation": scene.opening_frame, "key_objects": scene.key_props,
                            "checks": [c.model_dump() for c in scene.opening_checks]})
            for b_idx, beat in enumerate(scene.beats):
                listing.append({"id": f"s{s_idx}-b{b_idx}", "situation": f"{beat.end_state} {beat.props_after}", "key_objects": scene.key_props,
                                "checks": [c.model_dump() for c in beat.checks]})
        try:
            result: CheckSets = await self._ask(CheckSets, CHECK_REVIEW_SYSTEM.replace("{format_instructions}", "{format_instructions}"),
                                                json.dumps(listing, ensure_ascii=False, indent=1))
        except Exception as exc:
            logger.warning("Check review failed (%s); keeping the planner's checks", exc)
            return False
        by_id = {cs.id: cs.checks for cs in result.sets if cs.checks}
        changed = 0
        for s_idx, scene in enumerate(plan.scenes):
            new = by_id.get(f"s{s_idx}-open")
            if new:
                changed += new != scene.opening_checks
                scene.opening_checks = new
            for b_idx, beat in enumerate(scene.beats):
                new = by_id.get(f"s{s_idx}-b{b_idx}")
                if new:
                    changed += new != beat.checks
                    beat.checks = new
        plan.checks_reviewed = True
        self._say(f"🔎 Reviewed the plan's checks ({changed} set(s) rewritten to be about specific objects).")
        return True

    async def _complete_characters(self, plan: StoryPlan) -> bool:
        """Fill in gender, look and outfit items for plans made before these fields existed."""
        missing = [c for c in plan.characters if not (c.look and c.outfit_items and c.gender)]
        if not missing:
            return False
        listing = "\n".join(f"- {c.name}: {c.appearance} Wears: {c.wardrobe}" for c in plan.characters)
        try:
            tags: CharacterTagList = await self._ask(CharacterTagList, TAGS_SYSTEM, listing)
            by_name = {t.name: t for t in tags.characters}
        except Exception as exc:
            logger.warning("Could not fill character tags (%s); using simple defaults", exc)
            by_name = {}
        for c in plan.characters:
            t = by_name.get(c.name)
            if t:
                c.gender = c.gender or t.gender
                c.look = c.look or t.look
                c.outfit_items = c.outfit_items or t.outfit_items
            c.gender = c.gender or self._gender(c)
            c.look = c.look or f"the {c.gender or 'person'} described as: {c.appearance}"
            c.outfit_items = c.outfit_items or [x.strip(" .") for x in re.split(r",| and | over ", c.wardrobe) if x.strip(" .")]
        return True

    # ---- 1. plan -----------------------------------------------------------

    async def plan(self, script: str, user_requirement: str, style: str) -> StoryPlan:
        path = self._path("plan.json")
        cached = self._load(path)
        if cached:
            self._say("🚀 Loaded the plan from an earlier run.")
            plan = StoryPlan.model_validate(cached)
            changed = await self._complete_characters(plan)
            changed = await self._fill_states(plan) or changed
            changed = await self._review_actions(plan) or changed
            changed = await self._review_checks(plan) or changed
            if changed:
                self._save(path, plan.model_dump())
            return plan
        self._say("🧭 Planning the script as continuous takes...")
        system = PLAN_SYSTEM.replace("{seconds}", str(self.clip_seconds)).replace("{beats}", str(self.beats_per_scene))
        plan: StoryPlan = await self._ask(
            StoryPlan, system,
            f"<SCRIPT>\n{script.strip()}\n</SCRIPT>\n\n<STYLE>\n{style}\n</STYLE>\n\n<REQUIREMENTS>\n{user_requirement.strip()}\n</REQUIREMENTS>")
        if not plan.style:
            plan.style = style
        await self._complete_characters(plan)
        await self._fill_states(plan)
        await self._review_actions(plan)
        await self._review_checks(plan)
        known = {c.name for c in plan.characters}
        for scene in plan.scenes:  # keep names consistent with the character list
            scene.present_at_start = [n for n in scene.present_at_start if n in known]
            present = list(scene.present_at_start)
            for beat in scene.beats:
                beat.present_after = [n for n in beat.present_after if n in known] or present
                present = beat.present_after
        self._save(path, plan.model_dump())
        self._write_status_files(plan)
        self._say(f"✅ Plan: {len(plan.characters)} characters, {len(plan.scenes)} scene(s), {sum(len(s.beats) for s in plan.scenes)} beats.")
        return plan

    def _beat_index(self, plan: StoryPlan) -> List[Tuple[int, int, Scene, Beat]]:
        out, n = [], 0
        for s_idx, scene in enumerate(plan.scenes):
            for beat in scene.beats:
                out.append((n, s_idx, scene, beat))
                n += 1
        return out

    def _audio_text(self, beat: Beat) -> str:
        parts = [f"[Speaker] {line.speaker}{f' ({line.manner})' if line.manner else ''}: {line.text}" for line in beat.lines]
        if beat.sound:
            parts.append(f"[Sound Effect] {beat.sound}")
        return "\n".join(parts)

    def _write_status_files(self, plan: StoryPlan) -> None:
        """Same file layout as Script2VideoPipeline, so the status page can show progress."""
        self._save(self._path("characters.json"), [c.model_dump() for c in plan.characters])
        storyboard = []
        index = self._beat_index(plan)
        for n, s_idx, scene, beat in index:
            storyboard.append({"idx": n, "is_last": n == len(index) - 1, "cam_idx": s_idx, "visual_desc": beat.action, "audio_desc": self._audio_text(beat)})
            self._save(self._path("shots", str(n), "shot_description.json"), {
                "idx": n, "cam_idx": s_idx, "variation_type": "medium", "motion_desc": beat.action,
                "audio_desc": self._audio_text(beat), "ff_desc": "", "lf_desc": beat.end_state})
        cameras = [{"idx": s_idx, "active_shot_idxs": [n for n, si, _, _ in index if si == s_idx],
                    "parent_cam_idx": None, "parent_shot_idx": None} for s_idx in range(len(plan.scenes))]
        self._save(self._path("storyboard.json"), storyboard)
        self._save(self._path("camera_tree.json"), cameras)

    # ---- 2. the checker ----------------------------------------------------

    async def _answers(self, image: Image.Image, questions: List[str], extra_parts: List[dict]) -> List[Answer]:
        """Blind yes/no answers about one picture (the model is never told the expected answer)."""
        if not questions:
            return []
        left, right = _halves(image)
        parts = (extra_parts
                 + _image_part("PICTURE to answer about (whole frame):", image, 1024)
                 + _image_part("The same picture, left half enlarged:", left, 896)
                 + _image_part("The same picture, right half enlarged:", right, 896)
                 + [{"type": "text", "text": "Questions:\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))}])
        try:
            result: Answers = await self._ask(Answers, QUESTION_SYSTEM, parts)
        except Exception as exc:
            logger.warning("Checker failed (%s)", exc)
            return [Answer(id=i, answer="unclear", evidence=f"checker failed: {type(exc).__name__}") for i in range(1, len(questions) + 1)]
        by_id = {a.id: a for a in result.answers}
        return [by_id.get(i, Answer(id=i, answer="unclear", evidence="not answered")) for i in range(1, len(questions) + 1)]

    async def _count_people(self, image: Image.Image) -> Optional[Count]:
        try:
            return await self._ask(Count, COUNT_SYSTEM, _image_part("PICTURE:", image, 1024))
        except Exception as exc:
            logger.warning("People count failed (%s)", exc)
            return None

    async def check_picture(
        self,
        plan: StoryPlan,
        image: Image.Image,
        checks: List[Check],
        present: List[str],
        portraits: Dict[str, str],
        background_people: bool = False,
        start_frame: Optional[Image.Image] = None,
        expect_change: bool = False,
        description: str = "",
        staying: Optional[List[str]] = None,
        state: Optional[Moment] = None,
        lenient: bool = False,
    ) -> Verdict:
        results: List[CheckResult] = []

        # measured checks against the frame this one continues from
        if start_frame is not None:
            a, b = _pil_to_bgr(start_frame), _pil_to_bgr(image)
            change = picture_change(a, b)
            if expect_change:
                results.append(CheckResult(name="the picture changed", kind="measure", passed=change >= self.min_edit_change,
                                           detail=f"the edit changed almost nothing (difference {change:.1f}); the planned change must be visible"))
            shift = colour_shift(a, b)
            results.append(CheckResult(name="same light and colour", kind="measure", passed=shift <= self.max_colour_shift,
                                       detail=f"the light or colour changed (shift {shift:.1f}); keep the exact same lighting and colour grading"))
            ratio = sharpness(b) / max(sharpness(a), 1e-6)
            # an edit can legitimately replace detailed areas with smooth ones, so keyframes get a looser floor than clips
            results.append(CheckResult(name="sharp", kind="measure", passed=ratio >= self.min_sharpness_ratio * 0.6,
                                       detail=f"the picture is blurry ({ratio:.0%} of the previous frame's sharpness); keep it sharp"))

        # blind questions, all about how people LOOK (the checker cannot know names)
        items: List[Tuple[str, bool, str, str]] = []  # question, expected, check name, kind
        for check in checks:
            items.append((self._unname(plan, check.question), check.expected, check.question, "story"))
        items.extend(self._state_checks(plan, state, present))
        people = [c for c in plan.characters if c.name in present]
        others = [c for c in plan.characters]
        for c in people:
            look = self._look(plan, c.name)
            items.append((f"Is {look} visible in the picture?", True, f"{c.name} is visible", "person"))
            own = {i.lower() for i in c.outfit_items}
            for item in c.outfit_items[:4]:
                items.append((f"Is {look} wearing a {item}?", True, f"{c.name} wears the {item}", "person"))
            for other in others:
                if other.name == c.name:
                    continue
                for item in other.outfit_items[:4]:
                    # common garments (a shirt, trousers) can be worn by anyone and say nothing about a swap
                    if item.lower() not in own and not COMMON_GARMENTS.search(item):
                        items.append((f"Is {look} wearing a {item}?", False, f"{c.name} does not wear {other.name}'s {item}", "swap"))
        items.append(("Is any face distorted, smeared or melted?", False, "faces look natural", "body"))
        items.append(("Does the same person appear twice in the picture?", False, "nobody appears twice", "body"))

        answers = await self._answers(image, [q for q, _, _, _ in items], [])
        for (question, want, label, kind), answer in zip(items, answers):
            got = answer.answer.strip().lower()
            ok = (got.startswith("y") and want) or (got.startswith("n") and not want)
            if lenient and kind in ("story", "person") and not got.startswith(("y", "n")):
                # a close shot does not show everything (an apron is out of frame in a close-up): only a clear
                # contradiction counts there, "unclear" does not
                ok = True
            if kind == "swap":
                # a swap is only proven by a clear yes; a covered or hidden garment cannot be shown to be absent
                ok = not got.startswith("y")
                kind = "person"
            elif kind in ("place-not", "hold-not"):
                # someone being in another person's place, or holding their object, is only proven by a clear yes
                ok = not got.startswith("y")
                kind = kind[:-4]
            detail = f"'{question}' should be {'yes' if want else 'no'} but the picture says {got or 'nothing'} ({answer.evidence[:120]})"
            results.append(CheckResult(name=label, passed=ok, detail=detail, kind=kind))

        # hands: asked twice in different ways; only a problem both answers agree on counts,
        # because a single question gives false alarms on hands that are partly hidden
        hand_q1 = "Does any visible hand look malformed, for example extra, missing, fused or melted fingers?"
        hand_q2 = ("Look closely at every hand that is fully visible. Is any of them clearly deformed, such as six fingers, "
                   "fingers merged together, or a hand that blends into an object? Partly hidden hands do not count.")
        h1 = (await self._answers(image, [hand_q1], []))[0]
        bad = h1.answer.strip().lower().startswith("y")
        evidence = h1.evidence
        if bad:
            h2 = (await self._answers(image, [hand_q2], []))[0]
            bad = h2.answer.strip().lower().startswith("y")
            evidence = h2.evidence
        results.append(CheckResult(name="hands look natural", kind="body", passed=not bad,
                                   detail=f"a hand is malformed ({evidence[:140]}); draw natural hands with five separate fingers"))

        # identity. Someone who was already in the shot is compared with the frame the shot started from (same scene,
        # light and angle, and that frame was itself checked against the portrait), which is the continuity that matters.
        # Someone new in the picture is compared with their reference portrait.
        staying_set = set(staying or []) if start_frame is not None else set()
        for c in people:
            look = self._look(plan, c.name)
            if c.name in staying_set:
                ref = _image_part("EARLIER frame of the same shot:", start_frame, 768)
                q = (f"Look at {look} in the picture and in the earlier frame. Are they the same person, with the same face, "
                     f"hair and clothes?")
                label, what = f"{c.name} is the same person as at the start of the shot", "the start of the shot"
            elif c.name in portraits:
                with Image.open(portraits[c.name]) as portrait:
                    portrait.load()
                    ref = _image_part("REFERENCE portrait:", portrait, 512)
                q = (f"Look at {look} in the picture. Is that the same person as in the reference portrait (same face, "
                     f"hair colour and hairstyle, age), wearing the same clothes as in the portrait?")
                label, what = f"{c.name} looks like their portrait", "their reference portrait"
            else:
                continue
            answer = (await self._answers(image, [q], ref))[0]
            got = answer.answer.strip().lower()
            results.append(CheckResult(name=label, kind="person", passed=got.startswith("y"),
                                       detail=f"{c.name} ({look}) does not match {what} ({answer.evidence[:120]})"))

        # how many people, and how many women and men (skipped when a crowd is allowed)
        if not background_people:
            count = await self._count_people(image)
            if count is not None:
                results.append(CheckResult(name=f"{len(present)} people visible", kind="count", passed=count.people == len(present),
                                           detail=f"{count.people} people are visible but there should be exactly {len(present)} ({', '.join(present) or 'nobody'})"))
                want_w = sum(1 for c in people if self._gender(c) == "woman")
                want_m = sum(1 for c in people if self._gender(c) == "man")
                if count.women >= 0 and want_w + want_m == len(people):
                    results.append(CheckResult(name=f"{want_w} women and {want_m} men", kind="count",
                                               passed=count.women == want_w and count.men == want_m,
                                               detail=f"the picture shows {count.women} women and {count.men} men but should show {want_w} women and {want_m} men"))

        # Tie-break: a single doubtful plan question (e.g. "inside the bakery" for someone standing in the doorway) must not
        # stop a frame on its own. Only when it is the ONLY failure, every person/body/count/measured check passed, and an
        # independent look at the whole planned state also says yes, is it overruled.
        failures = [c for c in results if not c.passed and c.hard]
        if description and len(failures) == 1 and failures[0].kind == "story":
            q = (f"Does the picture show this situation: {self._unname(plan, description)} "
                 f"Answer yes only if every part of it is shown.")
            answer = (await self._answers(image, [q], []))[0]
            agrees = answer.answer.strip().lower().startswith("y")
            results.append(CheckResult(name="matches the planned situation (second opinion)", kind="story", passed=agrees, hard=False,
                                       detail=f"second opinion: {answer.answer} ({answer.evidence[:140]})"))
            if agrees:
                failures[0].passed = True
                failures[0].detail = "overruled by the second opinion: " + failures[0].detail
        return Verdict(checks=results)

    async def check_clip(self, plan: StoryPlan, scene: Scene, beat: Beat, frames: List[Any], start_frame: Image.Image,
                         portraits: Dict[str, str], present_before: Optional[List[str]] = None,
                         end_frame: Optional[Image.Image] = None) -> Tuple[Verdict, Dict[str, Any]]:
        results: List[CheckResult] = []
        # Did the clip arrive at the planned end? When the clip was made from the end keyframe (which already passed every
        # story question), this is measured: the clip's last frame must be close to that keyframe. Clean accepted clips
        # ended 7-11 apart; clips that went somewhere else ended 57-74 apart.
        reached = None
        if end_frame is not None and frames:
            gap = picture_change(frames[-1], _pil_to_bgr(end_frame))
            reached = gap <= self.max_end_gap
            results.append(CheckResult(name="reaches the planned end frame", kind="measure", passed=reached,
                                       detail=f"the clip ends far from the planned end frame (difference {gap:.1f}); it must end in the planned situation"))
        # people counted one frame at a time: on single pictures the count is reliable, on a contact sheet a second copy
        # of a person was missed. Someone entering during the beat makes either count acceptable.
        names_before = present_before if present_before is not None else beat.present_after
        if not scene.background_people and frames:
            before = len(names_before)
            low, high = min(before, len(beat.present_after)), max(before, len(beat.present_after))
            bad = []
            for frac in (0.2, 0.4, 0.6, 0.8):
                i = min(len(frames) - 1, int(frac * len(frames)))
                count = await self._count_people(_bgr_to_pil(frames[i]))
                if count is not None and not (low <= count.people <= high):
                    bad.append(f"frame {i + 1}: {count.people}")
            allowed = f"{low}" if low == high else f"{low} or {high}"
            results.append(CheckResult(name="right number of people throughout", kind="count", passed=not bad,
                                       detail=f"wrong number of people ({', '.join(bad)}; should be {allowed}): someone was duplicated or appeared"))

        # clothing on frames through the whole clip, not only the last one: a coat taken off in the middle and put back on
        # before the end was missed when only the last frame was checked. "No" fails; "unclear" passes (someone may be
        # half out of frame or turned away for a moment).
        wear = []
        for name in dict.fromkeys(list(names_before) + list(beat.present_after)):
            c = self._character(plan, name)
            if not c:
                continue
            for item in c.outfit_items[:4]:
                if not COMMON_GARMENTS.search(item):
                    wear.append((name, item, f"Is {self._look(plan, name)} wearing a {item}?"))
        if wear and frames:
            missing = []
            for frac in (0.2, 0.4, 0.6, 0.8):
                i = min(len(frames) - 1, int(frac * len(frames)))
                answers = await self._answers(_bgr_to_pil(frames[i]), [q for _, _, q in wear], [])
                for (name, item, _), answer in zip(wear, answers):
                    if answer.answer.strip().lower().startswith("n"):
                        missing.append(f"frame {i + 1}: {name} without the {item}")
            results.append(CheckResult(name="clothes stay on throughout", kind="person", passed=not missing,
                                       detail=f"clothing changes during the clip ({'; '.join(missing[:4])}); nobody takes off or puts on clothes"))
        fps = 24.0
        still = longest_still_seconds(frames, fps)
        speaking = bool(beat.lines)
        results.append(CheckResult(name="keeps moving", passed=speaking or still < self.max_still_seconds,
                                   detail=f"the picture freezes for {still:.1f} seconds; people must keep moving naturally for the whole clip"))
        ghost, ghost_at = ghosting(frames)
        results.append(CheckResult(name="no ghosting (cross-fade)", kind="measure", passed=ghost < self.max_ghosting,
                                   detail=f"around frame {ghost_at} a person fades out in one place and fades in somewhere else (a ghostly cross-fade, "
                                          f"{ghost:.0%} of the changing area is blended); people must move, not dissolve"))
        jumps = jump_frames(frames)
        results.append(CheckResult(name="no sudden jumps", passed=not jumps,
                                   detail=f"the picture jumps suddenly at frame(s) {jumps[:5]}; the clip must be one smooth movement"))
        base = sharpness(_pil_to_bgr(start_frame))
        sampled = frames[:: max(1, len(frames) // 12)]
        worst = min(sharpness(f) for f in sampled) / max(base, 1e-6)
        results.append(CheckResult(name="no blurry frames", passed=worst >= self.min_sharpness_ratio,
                                   detail=f"some frames are blurry ({worst:.0%} of the start frame's sharpness); keep everything sharp"))

        # blind questions about the whole clip
        parts = []
        for n, sheet in enumerate(contact_sheets(frames), start=1):
            parts += _image_part(f"Frames from ONE video clip in time order, sheet {n} (each frame is numbered in its corner):", sheet, 1280)
        clip_questions = [
            ("Between the numbered frames, does any person's face, hair or clothing change, as if they turned into someone else?", False, "people stay the same"),
            ("Does an extra person appear, or does any person appear twice, in any numbered frame?", False, "no extra or duplicated person"),
            ("Does any face or hand melt, smear or deform in any numbered frame?", False, "no melting faces or hands"),
            ("Does the camera move, or does the place turn into a different room, between the numbered frames? A door opening or closing does not count.", False, "same room and camera"),
            ("Does any person take off or put on a piece of clothing in any numbered frame?", False, "nobody changes clothes"),
            (f"Do the frames show this happening, in this order: {self._unname(plan, beat.action)}", True, "the planned action happens"),
        ]
        if not LEAVING.search(beat.action):
            clip_questions.append(("Does any person walk out of the room, or walk back to where they were at the start, "
                                   "in the numbered frames?", False, "nobody leaves or goes back"))
        answers = await self._answers_on_parts(parts, [q for q, _, _ in clip_questions])
        for (question, want, label), answer in zip(clip_questions, answers):
            got = answer.answer.strip().lower()
            ok = (got.startswith("y") and want) or (got.startswith("n") and not want)
            # the action question is advisory: whether the action happened is enforced by the last-frame checks below
            results.append(CheckResult(name=label, passed=ok, hard=label != "the planned action happens",
                                       detail=f"'{question[:120]}' should be {'yes' if want else 'no'} but is {got} ({answer.evidence[:140]})"))

        # the real last frame is what the next shot inherits: it must match the plan
        last = _bgr_to_pil(frames[-1])
        before = present_before if present_before is not None else beat.present_after
        staying = [n for n in beat.present_after if n in before]
        end_verdict = await self._last_frame_verdict(plan, scene, beat, last, start_frame, portraits, staying)
        for check in end_verdict.checks:
            # with a measured arrival at the end keyframe, the story questions on the last frame are advisory: a fine detail
            # such as hands resting on a tray versus holding it is not something the vision model separates reliably.
            # People, clothes, bodies and counts stay hard either way.
            hard = check.hard and not (check.kind in ("story", "object") and reached)
            results.append(CheckResult(name="last frame: " + check.name, passed=check.passed, hard=hard, kind=check.kind,
                                       detail="in the clip's last frame, " + check.detail))
        return Verdict(checks=results), {"longest_still_seconds": round(still, 2), "jumps": jumps, "worst_sharpness": round(worst, 2),
                                         "ghosting": round(ghost, 2)}

    async def _last_frame_verdict(self, plan, scene, beat, last, start_frame, portraits, staying) -> Verdict:
        """Plan checks and people checks on the clip's last frame; measured checks are skipped (the clip has its own)."""
        verdict = await self.check_picture(plan, last, beat.checks, beat.present_after, portraits, scene.background_people,
                                           start_frame=start_frame, expect_change=False, description=beat.end_state, staying=staying,
                                           state=beat.state_after, lenient=getattr(beat, "lenient", False))
        verdict.checks = [c for c in verdict.checks if c.kind != "measure"]
        return verdict

    async def _answers_on_parts(self, parts: List[dict], questions: List[str]) -> List[Answer]:
        try:
            result: Answers = await self._ask(Answers, QUESTION_SYSTEM, parts + [
                {"type": "text", "text": "Questions:\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))}])
        except Exception as exc:
            logger.warning("Checker failed (%s)", exc)
            return [Answer(id=i, answer="unclear", evidence=f"checker failed: {type(exc).__name__}") for i in range(1, len(questions) + 1)]
        by_id = {a.id: a for a in result.answers}
        return [by_id.get(i, Answer(id=i, answer="unclear", evidence="not answered")) for i in range(1, len(questions) + 1)]

    def _say_verdict(self, label: str, attempt: int, verdict: Verdict) -> None:
        if verdict.passed:
            self._say(f"   👁️ {label}, attempt {attempt}: all {len(verdict.checks)} checks passed, accepted")
        else:
            failed = "; ".join(c.name for c in verdict.failures)
            self._say(f"   👁️ {label}, attempt {attempt}: {len(verdict.failures)} of {len(verdict.checks)} checks failed, rejected ({failed[:220]})")

    # ---- 3. pictures with checks and retries ------------------------------

    async def _checked_picture(self, out_path: str, candidates_dir: str, label: str,
                               strategies: List[Tuple[str, Any, str, List[str]]],
                               judge: Callable[[Image.Image], Any],
                               postprocess: Callable[[Image.Image], Image.Image] | None = None) -> Dict[str, Any]:
        """Try strategies in turn (name, generator, prompt, references) until one passes every check.

        Failed checks are fed back into the next prompt. If nothing passes, the run stops
        (QualityStop) instead of building the rest of the film on a wrong picture."""
        record_path = os.path.join(candidates_dir, "selection.json")
        if os.path.exists(out_path):
            return self._load(record_path) or {}
        os.makedirs(candidates_dir, exist_ok=True)
        record = self._load(record_path) or {"candidates": []}
        fix = ""
        for attempt in range(self.image_attempts):
            strategy, generator, base_prompt, reference_paths = strategies[min(attempt, len(strategies) - 1)]
            cand_path = os.path.join(candidates_dir, f"candidate_{attempt}.png")
            entry = next((c for c in record["candidates"] if c["index"] == attempt), None)
            if entry is None or not os.path.exists(cand_path):
                prompt = base_prompt + (f"\nMust fix from the previous try: {fix}" if fix else "")
                output = await generator.generate_single_image(prompt=prompt, reference_image_paths=reference_paths, size=FRAME_SIZE)
                output.save(cand_path)
                if postprocess is not None:
                    with Image.open(cand_path) as raw:
                        raw.load()
                        postprocess(raw).save(cand_path)
                with Image.open(cand_path) as image:
                    image.load()
                    verdict: Verdict = await judge(image)
                entry = {"index": attempt, "strategy": strategy, "prompt": prompt, "passed": verdict.passed, "failures": len(verdict.failures),
                         "review": {"score": verdict.score, "critical": [c.detail for c in verdict.failures],
                                    "minor": [], "fix": verdict.fix_text()},
                         "checks": [c.model_dump() for c in verdict.checks]}
                record["candidates"] = [c for c in record["candidates"] if c["index"] != attempt] + [entry]
                self._save(record_path, record)
                self._say_verdict(f"{label} [{strategy}]", attempt + 1, verdict)
            if entry["passed"]:
                break
            fix = entry["review"]["fix"]
        best = min(record["candidates"], key=lambda c: (not c["passed"], c["failures"], c["index"]))
        record["selected_index"] = best["index"]
        record["accepted"] = best["passed"]
        self._save(record_path, record)
        if not best["passed"] and not self.allow_imperfect:
            self._fail(candidates_dir, label, best["review"]["critical"])
        Image.open(os.path.join(candidates_dir, f"candidate_{best['index']}.png")).save(out_path)
        if not best["passed"]:
            self._say(f"   ⚠️ {label}: no attempt passed every check; using the one with the fewest problems ({best['failures']}).")
        return record

    def _fail(self, candidates_dir: str, label: str, failures: List[str]) -> None:
        """Keep the failed attempts for inspection (a re-run starts fresh) and stop the run."""
        import time as _time

        kept = f"{candidates_dir}_failed_{_time.strftime('%Y%m%d_%H%M%S')}"
        os.replace(candidates_dir, kept)
        self._save(self._path("stopped.json"), {"what": label, "still_wrong": failures, "attempts_kept_in": kept,
                                               "time": _time.strftime("%Y-%m-%d %H:%M:%S")})
        self._say(f"⛔ {label}: no attempt passed every check, so the run stops here instead of building on a wrong result.")
        for f in failures[:8]:
            self._say(f"     - {f[:200]}")
        raise QualityStop(label, failures)

    # ---- 4. portraits ------------------------------------------------------

    async def portraits(self, plan: StoryPlan) -> Dict[str, str]:
        paths: Dict[str, str] = {}
        registry: Dict[str, Any] = {}
        for i, character in enumerate(plan.characters):
            folder = f"{i}_{re.sub(r'[^A-Za-z0-9]+', '_', character.name)}"
            path = self._path("character_portraits", folder, "front.png")
            if not os.path.exists(path):
                self._say(f"🧑 Making the reference portrait of {character.name}...")
            prompt = (f"Create an image following the given description:\n{plan.style}. Character reference photo, three-quarter length, "
                      f"standing facing the camera, arms relaxed at the sides with both hands visible, plain light grey studio background, even soft light. "
                      f"{character.appearance} Wearing {character.wardrobe}. One person only.")
            checks = [Check(question="Is the background a plain studio backdrop?", expected=True),
                      Check(question="Is the person facing the camera?", expected=True)]

            async def judge(image, c=character, checks=checks):
                verdict = await self.check_picture(plan, image, checks, [c.name], {}, False)
                return verdict

            await self._checked_picture(path, self._dir("character_portraits", folder, "front_candidates"), f"portrait of {character.name}",
                                        [("flux", self.image_generator, prompt, [])], judge)
            paths[character.name] = path
            registry[character.name] = {"front": {"path": path, "description": f"A front view portrait of {character.name}."}}
        self._save(self._path("character_portraits_registry.json"), registry)
        return paths

    # ---- 5. keyframes ------------------------------------------------------

    async def opening_frame(self, plan: StoryPlan, scene: Scene, shot_idx: int, portraits: Dict[str, str]) -> str:
        path = self._path("shots", str(shot_idx), "first_frame.png")
        if os.path.exists(path):
            return path
        self._say(f"🖼️ Shot {shot_idx + 1}: drawing the opening frame of the scene...")
        present = [n for n in scene.present_at_start if n in portraits]
        refs = [portraits[n] for n in present]
        ref_lines = " ".join(f"Image {i} is the reference for {name}; draw the same person in the same clothes." for i, name in enumerate(present))
        crowd = "" if scene.background_people else " Only the people named are present, nobody else."
        prompt = (f"Create an image following the given description:\n{plan.style}. One sharp frame of a film. {scene.master_shot} "
                  f"Location: {scene.location} In the picture: {scene.opening_frame} "
                  f"{('Objects: ' + scene.key_props + ' ') if scene.key_props else ''}{ref_lines}{crowd} Natural hands with five fingers.")

        async def judge(image):
            return await self.check_picture(plan, image, scene.opening_checks, present, portraits, scene.background_people,
                                            description=scene.opening_frame, state=scene.opening_state)

        await self._checked_picture(path, self._dir("shots", str(shot_idx), "first_frame_candidates"), f"shot {shot_idx + 1} opening frame",
                                    [("flux", self.image_generator, prompt, refs)], judge)
        return path

    def _edit_prompt(self, plan: StoryPlan, scene: Scene, beat: Beat, staying: List[str], arriving: List[str], with_portraits: bool) -> str:
        """Edit instruction that pins every person's clothes and uses portraits only for people who are new in the picture."""
        lines = ["Picture 1 is a frame from a film. Edit Picture 1."]
        if with_portraits:
            for i, name in enumerate(arriving):
                c = self._character(plan, name)
                lines.append(f"Picture {i + 2} shows only the face and clothes of the person who comes in: {self._look(plan, name)}, "
                             f"wearing {c.wardrobe if c else 'the same clothes'}. Use Picture {i + 2} for that new person ONLY.")
        else:
            for name in arriving:
                c = self._character(plan, name)
                lines.append(f"A new person comes in: {self._look(plan, name)}, wearing {c.wardrobe if c else ''}.")
        for name in staying:
            c = self._character(plan, name)
            others = [i for o in plan.characters if o.name != name for i in o.outfit_items[:3]]
            lines.append(f"{self._look(plan, name)} is already in Picture 1 and must stay exactly the same person with exactly the same "
                         f"clothes ({c.wardrobe if c else 'unchanged'})" + (f"; they must NOT wear {', '.join(others)}" if others else "") + ".")
        lines.append("Keep exactly the same room, camera angle, framing, lighting, colours, furniture and props.")
        lines.append(f"Change only what is needed so that: {self._unname(plan, beat.end_state)}")
        for ps in beat.state_after.people:
            held = ps.holding if ps.holding and ps.holding.lower() not in ("nothing", "none", "") else "nothing in their hands"
            lines.append(f"At the end {self._look(plan, ps.name)} is {self._unname(plan, ps.position)}, holding {self._unname(plan, held)}.")
        if beat.state_after.people:
            lines.append("Nobody swaps places with anyone; each person stays on their own side.")
        if beat.props_after:
            lines.append(f"Objects now: {self._unname(plan, beat.props_after)}")
        if scene.key_props:
            lines.append(f"({scene.key_props})")
        lines.append("Photorealistic, sharp, natural hands with five fingers.")
        return " ".join(lines)

    async def end_frame(self, plan: StoryPlan, scene: Scene, beat: Beat, shot_idx: int, start_path: str, portraits: Dict[str, str],
                        present_before: Optional[List[str]] = None) -> str:
        path = self._path("shots", str(shot_idx), "last_frame.png")
        if os.path.exists(path):
            return path
        self._say(f"🖼️ Shot {shot_idx + 1}: editing the start frame into the end frame...")
        before = list(present_before if present_before is not None else beat.present_after)
        staying = [n for n in beat.present_after if n in before]
        # Portraits are given ONLY for people who are new in the picture. Handing the model a portrait of someone who is
        # already there is what made it put Tom's coat and scarf on Mia.
        arriving = [n for n in beat.present_after if n not in before and n in portraits][:2]
        refs = [start_path] + [portraits[n] for n in arriving]
        with_refs = self._edit_prompt(plan, scene, beat, staying, arriving, True)
        text_only = self._edit_prompt(plan, scene, beat, staying, arriving, False)
        strategies = [("qwen-edit", self.edit_generator, with_refs, refs)] * 3
        if self.image_generator is not self.edit_generator:
            strategies.append(("flux-edit", self.image_generator, with_refs.replace("Picture 1", "Image 0").replace("Picture 2", "Image 1").replace("Picture 3", "Image 2"), refs))
        strategies.append(("qwen-edit, no portraits", self.edit_generator, text_only, [start_path]))
        with Image.open(start_path) as start:
            start.load()
            start_copy = start.copy()

        async def judge(image):
            return await self.check_picture(plan, image, beat.checks, beat.present_after, portraits, scene.background_people,
                                            start_frame=start_copy, expect_change=True, description=beat.end_state, staying=staying,
                                            state=beat.state_after)

        await self._checked_picture(path, self._dir("shots", str(shot_idx), "last_frame_candidates"), f"shot {shot_idx + 1} end frame",
                                    strategies, judge,
                                    postprocess=lambda image: match_colour(image, start_copy).resize(start_copy.size, Image.LANCZOS))
        return path

    # ---- 6. clips ----------------------------------------------------------

    async def clip(self, plan: StoryPlan, scene: Scene, beat: Beat, shot_idx: int, start_path: str, end_path: str, portraits: Dict[str, str],
                   present_before: Optional[List[str]] = None) -> str:
        path = self._path("shots", str(shot_idx), "video.mp4")
        folder = self._dir("shots", str(shot_idx), "video_candidates")
        record_path = os.path.join(folder, "selection.json")
        if os.path.exists(path):
            return path
        record = self._load(record_path) or {"candidates": []}
        audio = self._audio_text(beat)
        base_prompt = (beat.action + " Smooth, natural, unhurried movement that continues until the very end. The camera does not move. "
                       "Everyone keeps the same face and clothes, and nobody changes places unless the action says so. Nobody takes off, puts on "
                       "or adjusts any clothing. Nobody leaves the room or walks back the way they came. Nobody swaps places with anyone. Sharp focus, no motion blur."
                       + ("\n" + audio if audio else ""))
        with Image.open(start_path) as start:
            start.load()
            start_copy = start.copy()
        with Image.open(end_path) as end:
            end.load()
            end_copy = end.copy()
        fix = ""
        for attempt in range(self.video_attempts):
            cand_path = os.path.join(folder, f"candidate_{attempt}.mp4")
            entry = next((c for c in record["candidates"] if c["index"] == attempt), None)
            if entry is None or not os.path.exists(cand_path):
                # Tries 1-2 pin the clip to both keyframes. If those fail, later tries use the start frame only: a big
                # difference between the keyframes can force the video model into a morph, and the last-frame checks
                # still decide whether the planned action happened.
                mode = "start+end frames" if attempt < 2 else "start frame only"
                frames_in = [start_path, end_path] if attempt < 2 else [start_path]
                self._say(f"🎬 Shot {shot_idx + 1}: rendering the clip (attempt {attempt + 1}, {mode})...")
                prompt = base_prompt + (f"\nImportant: {fix}" if fix else "")
                if attempt >= 2:
                    prompt += f"\nBy the end: {beat.end_state}"
                output = await self.video_generator.generate_single_video(prompt=prompt, reference_image_paths=frames_in)
                output.save(cand_path)
                frames = video_frames(cand_path)
                verdict, measures = await self.check_clip(plan, scene, beat, frames, start_copy, portraits, present_before,
                                                          end_frame=end_copy if len(frames_in) > 1 else None)
                entry = {"index": attempt, "mode": mode, "prompt": prompt, "passed": verdict.passed, "failures": len(verdict.failures),
                         "review": {"score": verdict.score, "critical": [c.detail for c in verdict.failures], "minor": [], "fix": verdict.fix_text()},
                         "checks": [c.model_dump() for c in verdict.checks], "frames": len(frames), **measures}
                record["candidates"] = [c for c in record["candidates"] if c["index"] != attempt] + [entry]
                self._save(record_path, record)
                self._say_verdict(f"shot {shot_idx + 1} clip", attempt + 1, verdict)
            if entry["passed"]:
                break
            fix = entry["review"]["fix"]
        best = min(record["candidates"], key=lambda c: (not c["passed"], c["failures"], c["index"]))
        record["selected_index"] = best["index"]
        record["accepted"] = best["passed"]
        self._save(record_path, record)
        if not best["passed"] and not self.allow_imperfect:
            self._fail(folder, f"shot {shot_idx + 1} clip", best["review"]["critical"])
        with open(os.path.join(folder, f"candidate_{best['index']}.mp4"), "rb") as src, open(path + ".tmp", "wb") as dst:
            dst.write(src.read())
        os.replace(path + ".tmp", path)
        if not best["passed"]:
            self._say(f"   ⚠️ shot {shot_idx + 1} clip: no attempt passed every check; using the one with the fewest problems ({best['failures']}).")
        return path

    def _last_frame_to(self, clip_path: str, out_path: str) -> str:
        """The next shot starts from the real last frame of this clip."""
        if not os.path.exists(out_path):
            frames = video_frames(clip_path)
            if not frames:
                raise RuntimeError(f"Could not read frames from {clip_path}")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            _bgr_to_pil(frames[-1]).save(out_path)
        return out_path

    # ---- 7. assembly -------------------------------------------------------

    def _keep_ranges(self, frames: List[Any], fps: float) -> List[Tuple[float, float]]:
        """Time ranges to keep: frozen stretches are cut down to keep_still_seconds."""
        keep_n = max(1, round(self.keep_still_seconds * fps))
        cuts = [(a + keep_n, b) for a, b in still_runs(frames) if b - a + 1 > keep_n + 2]
        ranges, cursor = [], 0
        for a, b in cuts:
            if a > cursor:
                ranges.append((cursor / fps, a / fps))
            cursor = b
        ranges.append((cursor / fps, len(frames) / fps))
        return [(s, e) for s, e in ranges if e - s > 1.0 / fps]

    def assemble(self, clip_paths: List[str], chained: List[bool]) -> str:
        from moviepy import VideoFileClip, concatenate_videoclips

        final_path = self._path("final_video.mp4")
        if os.path.exists(final_path):
            return final_path
        self._say("🎞️ Joining the clips into one video (cutting out frozen stretches)...")
        from moviepy import afx, vfx

        pieces, sources, trimmed = [], [], 0.0
        fade = 0.4  # a short fade through black where the story moves to another place; inside a scene it is one take
        for n, (path, is_chained) in enumerate(zip(clip_paths, chained)):
            if n > 0 and not is_chained and pieces:
                pieces[-1] = pieces[-1].with_effects([vfx.FadeOut(fade), afx.AudioFadeOut(fade)])
            first_piece_index = len(pieces)
            clip = VideoFileClip(path)
            sources.append(clip)
            fps = clip.fps or 24.0
            frames = video_frames(path)
            start_offset = 1.0 / fps if is_chained else 0.0  # its first frame repeats the previous clip's last frame
            kept = 0.0
            for s, e in self._keep_ranges(frames, fps):
                s = max(s, start_offset)
                e = min(e, clip.duration)
                if e - s > 1.0 / fps:
                    pieces.append(clip.subclipped(s, e))
                    kept += e - s
            trimmed += max(0.0, clip.duration - start_offset - kept)
            if n > 0 and not is_chained and len(pieces) > first_piece_index:
                pieces[first_piece_index] = pieces[first_piece_index].with_effects([vfx.FadeIn(fade), afx.AudioFadeIn(fade)])
        final = concatenate_videoclips(pieces, method="chain")
        tmp = final_path.replace(".mp4", ".part.mp4")
        final.write_videofile(tmp, codec="libx264", audio_codec="aac", fps=sources[0].fps, ffmpeg_params=["-crf", "17"], logger=None)
        for clip in sources:
            clip.close()
        os.replace(tmp, final_path)
        self._say(f"   ✂️ removed about {max(trimmed, 0):.1f} s of frozen picture")
        return final_path

    # ---- run ---------------------------------------------------------------

    async def __call__(self, script: str, user_requirement: str = "", style: str = "Realistic, cinematic") -> str:
        with RunLock(self.working_dir):
            return await self._run(script, user_requirement, style)

    async def _run(self, script: str, user_requirement: str, style: str) -> str:
        plan = await self.plan(script, user_requirement, style)
        self._write_status_files(plan)
        portraits = await self.portraits(plan)

        stopped = self._path("stopped.json")
        if os.path.exists(stopped):
            os.remove(stopped)
        clip_paths: List[str] = []
        chained: List[bool] = []
        previous_scene = None
        present_before: List[str] = []
        total = sum(len(s.beats) for s in plan.scenes)
        for shot_idx, s_idx, scene, beat in self._beat_index(plan):
            if s_idx != previous_scene:
                start = await self.opening_frame(plan, scene, shot_idx, portraits)
                chained.append(False)
                present_before = list(scene.present_at_start)
            else:
                start = self._last_frame_to(clip_paths[-1], self._path("shots", str(shot_idx), "first_frame.png"))
                chained.append(True)
            previous_scene = s_idx
            end = await self.end_frame(plan, scene, beat, shot_idx, start, portraits, present_before)
            clip_paths.append(await self.clip(plan, scene, beat, shot_idx, start, end, portraits, present_before))
            present_before = list(beat.present_after)
            self._say(f"☑️ Shot {shot_idx + 1} of {total} done.")

        final = self.assemble(clip_paths, chained)
        self._say(f"✅ Finished: {final}")
        return final
