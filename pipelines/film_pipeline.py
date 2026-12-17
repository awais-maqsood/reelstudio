"""Film pipeline: a script becomes a film cut together from short shots.

Stages (each writes its files, so a re-run continues where the last one stopped):

1. Showrunner (LLM)      story bible: characters, places, props, and the script split into scenes.
2. Director (LLM)        per scene: up to three fixed camera setups and a list of 2-5 second shots,
                         with the state of the scene (who is where, holding what) after every shot.
3. Script inspector      proven in code where possible (every script line spoken, word for word, in
                         order; nothing invented), plus a second LLM that compares shots and script.
                         Problems go back to the director, a limited number of times.
4. Assets                one checked character sheet per person and one empty plate per place.
                         Made once, then used for the whole film.
5. Keyframes             the first picture of every shot, composed from the locked assets.
                         A camera setup that was used before starts from its own latest frame, so
                         the room stays the same; a new setup is drawn from the plate (or from the
                         wide master) plus the character sheets. Two shots in a row from the same
                         setup are one continuous take: the second starts from the real last frame
                         of the first. Where the state changes inside a shot, an end keyframe is
                         made by editing the first one.
6. Clips                 the video model animates each keyframe for the shot's own length.
   Inspection            measured: freeze, ghosting, jumps, blur, arrival at the end keyframe, face
                         similarity to the character sheet on sampled frames, and the spoken line
                         compared with the script (speech to text). Asked of the vision model:
                         people, clothes, hands, counts, positions.
                         Three tries; then the best one is kept and listed for a person to look at.
7. Editor                an edit list: continuous joins, hard cuts inside a scene, and the model's
                         choice of cut, dissolve or fade between scenes. Frozen stretches are trimmed.
8. Final QA              the frames on both sides of every cut are compared (same clothes, same
                         face). A failing shot is redone once.
9. Scorecard             how often each stage passed first time, which checks failed most, and the
                         list of shots that need a person (scorecard.json, needs_human.json).
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import yaml
from langchain.chat_models import init_chat_model
from PIL import Image

from interfaces.image_output import ImageOutput
from pipelines.continuous_pipeline import (
    FRAME_SIZE, Beat, Check, CheckResult, ContinuousPipeline, Moment, RunLock, Verdict,
    _bgr_to_pil, _image_part, _pil_to_bgr, match_colour, video_frames,
)
from pipelines.film_plan import (
    DIRECTOR_SYSTEM, EDITOR_SYSTEM, INSPECTOR_SYSTEM, SHOWRUNNER_SYSTEM, Bible, Film, FilmScene, Inspection, SceneShots, Setup,
    Shot, Transitions, _holding, _norm, film_dialogue_issues, moving_objects, scene_issues, split_script, state_key, tidy_scene,
)
from tools.face_id import FaceID
from tools.render_backend import RenderBackend, _build_rate_limiter, _instantiate
from tools.transcriber import Transcriber, speech_match
from utils.provider_presets import resolve_chat_model_config

logger = logging.getLogger(__name__)

FRAME_W, FRAME_H = (int(v) for v in FRAME_SIZE.split("x"))


class ShotBeat(Beat):
    """A shot in the shape the clip checker expects. lenient: a close view, where 'unclear' is not a failure."""
    lenient: bool = False


class _Reuse:
    """Stands in for an image model: hands back a frame that already exists."""

    def __init__(self, path: str):
        self.path = path

    async def generate_single_image(self, prompt: str = "", reference_image_paths=None, size=None, **kwargs) -> ImageOutput:
        with Image.open(self.path) as image:
            image.load()
            return ImageOutput(fmt="pil", ext="png", data=image.convert("RGB"))


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "x"


class FilmPipeline(ContinuousPipeline):
    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
        working_dir: str,
        edit_generator=None,
        min_shot_seconds: int = 2,
        max_shot_seconds: int = 5,
        max_line_seconds: int = 8,
        max_setups: int = 3,
        inspect_rounds: int = 2,
        keyframe_order: Tuple[str, ...] = ("flux", "qwen"),
        end_keyframes: str = "changes",  # changes: only when the shot changes who is where or holds what; never; always
        qa_rounds: int = 1,
        dissolve_seconds: float = 0.5,
        fade_seconds: float = 0.4,
        face_models: str = "models/face",
        min_face_score: float = 0.30,
        min_clip_face_score: float = 0.25,
        min_face_size: int = 120,  # pixels; smaller faces score too noisily to decide anything (see tools/face_id.py)
        min_speech_match: float = 0.6,
        transcriber: Optional[Transcriber] = None,
        face_id: Optional[FaceID] = None,
        **options,
    ):
        # Shots are made independently, so a shot that never passes does not spoil the ones after it:
        # keep its best try, list it for a person, and carry on.
        options.setdefault("allow_imperfect", True)
        options.setdefault("image_attempts", 4)
        options.setdefault("video_attempts", 3)
        super().__init__(chat_model, image_generator, video_generator, working_dir, edit_generator=edit_generator, **options)
        self.min_shot_seconds = int(min_shot_seconds)
        self.max_shot_seconds = int(max_shot_seconds)
        self.max_line_seconds = int(max_line_seconds)
        self.max_setups = int(max_setups)
        self.inspect_rounds = int(inspect_rounds)
        self.keyframe_order = tuple(keyframe_order)
        self.end_keyframes = end_keyframes
        self.qa_rounds = int(qa_rounds)
        self.dissolve_seconds = float(dissolve_seconds)
        self.fade_seconds = float(fade_seconds)
        self.min_face_score = float(min_face_score)
        self.min_clip_face_score = float(min_clip_face_score)
        self.min_face_size = int(min_face_size)
        self.min_speech_match = float(min_speech_match)
        self.transcriber = transcriber
        self.face_id = face_id if face_id is not None else FaceID(face_models)
        self._face_refs: Dict[str, Any] = {}
        self._qa_fix: Dict[int, str] = {}
        self._timing: Dict[str, float] = {}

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
        options = dict(config.get("film") or {})
        configured_dir = options.pop("working_dir", None) or config["working_dir"]
        transcriber = Transcriber(**config["transcriber"]) if config.get("transcriber") else None
        return cls(chat_model=chat_model, image_generator=backend.image_generator, edit_generator=edit,
                   video_generator=backend.video_generator, working_dir=working_dir or configured_dir,
                   transcriber=transcriber, **options)

    def _timed(self, stage: str, started: float) -> None:
        self._timing[stage] = round(self._timing.get(stage, 0.0) + time.time() - started, 1)

    # ---- 1-3. bible, shots, inspection --------------------------------------

    async def plan_film(self, script: str, user_requirement: str, style: str) -> Film:
        path = self._path("film.json")
        cached = self._load(path)
        if cached:
            self._say("🚀 Loaded the film plan from an earlier run.")
            return Film.model_validate(cached)
        self._say("🧭 Showrunner: writing the story bible...")
        bible: Bible = await self._ask(
            Bible, SHOWRUNNER_SYSTEM,
            f"<SCRIPT>\n{script.strip()}\n</SCRIPT>\n\n<STYLE>\n{style}\n</STYLE>\n\n<REQUIREMENTS>\n{user_requirement.strip()}\n</REQUIREMENTS>")
        await self._complete_characters(bible)
        known = [c.name for c in bible.characters]
        parts, exact = split_script(script, bible.scenes)
        film = Film(style=style or bible.style, characters=bible.characters, locations=bible.locations, props=bible.props, scenes=[])
        for n, (brief, text) in enumerate(zip(bible.scenes, parts)):
            scene = FilmScene(location=brief.location, time=brief.time, script_text=text, whole_script=not exact, summary=brief.summary,
                              people=[p for p in brief.people if p in known] or known, background_people=brief.background_people)
            self._say(f"🎬 Director: planning the shots of scene {n + 1} of {len(bible.scenes)}...")
            left = await self._direct(film, scene, n, len(bible.scenes), user_requirement)
            film.issues_left += [f"scene {n + 1}: {issue}" for issue in left]
            film.scenes.append(scene)
        if not exact:
            film.issues_left += film_dialogue_issues(film, script)
        await self._transitions(film)
        self._save(path, film.model_dump())
        shots = sum(len(s.shots) for s in film.scenes)
        self._say(f"✅ Plan: {len(film.characters)} characters, {len(film.scenes)} scene(s), {shots} shots, "
                  f"about {sum(sh.seconds for s in film.scenes for sh in s.shots)} seconds."
                  + (f" {len(film.issues_left)} problem(s) the director could not fix are listed in needs_human.json." if film.issues_left else ""))
        return film

    async def _direct(self, film: Film, scene: FilmScene, n: int, total: int, requirement: str) -> List[str]:
        """Director and inspector take turns on one scene. Returns the proven problems that are still there."""
        known = [c.name for c in film.characters]
        loc = film.location(scene.location)
        system = (DIRECTOR_SYSTEM.replace("{max_setups}", str(self.max_setups)).replace("{min_seconds}", str(self.min_shot_seconds))
                  .replace("{max_seconds}", str(self.max_shot_seconds)))
        brief = (f"<SCENE {n + 1} OF {total}>\n{scene.script_text}\n</SCENE>\n\n<WHAT HAPPENS IN THIS SCENE>\n{scene.summary}\n</WHAT HAPPENS IN THIS SCENE>\n\n"
                 f"<LOCATION>\n{loc.name}: {loc.description} Layout: {loc.layout}\n</LOCATION>\n\n"
                 f"<CHARACTERS IN THIS SCENE>\n{self._wardrobe_text(film.characters, scene.people)}\n</CHARACTERS IN THIS SCENE>\n\n"
                 f"<PROPS>\n{film.props_text()}\n</PROPS>\n\n<REQUIREMENTS>\n{requirement.strip()}\n</REQUIREMENTS>")
        problems: List[str] = []
        for round_no in range(self.inspect_rounds + 1):
            human = brief
            if problems:
                previous = SceneShots(setups=scene.setups, opening_state=scene.opening_state, shots=scene.shots).model_dump_json()
                human += (f"\n\n<YOUR PREVIOUS SHOT LIST>\n{previous}\n</YOUR PREVIOUS SHOT LIST>\n\n<PROBLEMS TO FIX>\n"
                          + "\n".join(f"- {p}" for p in problems[:12]) + "\n</PROBLEMS TO FIX>\n\nReturn the corrected, complete shot list.")
            result: SceneShots = await self._ask(SceneShots, system, human)
            scene.setups, scene.opening_state, scene.shots = result.setups, result.opening_state, result.shots
            tidy_scene(scene, known, self.min_shot_seconds, self.max_shot_seconds, self.max_line_seconds)
            proven = scene_issues(scene, known, self.max_setups)
            if round_no == self.inspect_rounds:
                return proven
            problems = proven + await self._inspect(scene)
            if not problems:
                return []
            self._say(f"   🔎 Script inspector: {len(problems)} problem(s) sent back to the director ({problems[0][:120]})")
        return []

    async def _inspect(self, scene: FilmScene) -> List[str]:
        shots = [{"shot": i, "setup": s.setup, "visible": s.visible, "action": s.action, "ends": s.last_frame,
                  "line": f"{s.line.speaker}: {s.line.text}" if s.line else None} for i, s in enumerate(scene.shots, start=1)]
        try:
            result: Inspection = await self._ask(
                Inspection, INSPECTOR_SYSTEM,
                f"<SCRIPT SCENE>\n{scene.script_text}\n</SCRIPT SCENE>\n\n<SCENE SUMMARY>\n{scene.summary}\n</SCENE SUMMARY>\n\n"
                f"<SHOT LIST>\n{json.dumps(shots, ensure_ascii=False, indent=1)}\n</SHOT LIST>")
        except Exception as exc:
            logger.warning("Script inspection failed (%s)", exc)
            return []
        return [f"Shot {i.shot}: {i.problem} {i.fix}".strip() if i.shot else f"{i.problem} {i.fix}".strip() for i in result.issues][:8]

    async def _transitions(self, film: Film) -> None:
        if len(film.scenes) < 2:
            return
        listing = [{"scene": i, "location": s.location, "time": s.time, "what_happens": s.summary} for i, s in enumerate(film.scenes, start=1)]
        try:
            result: Transitions = await self._ask(Transitions, EDITOR_SYSTEM, json.dumps(listing, ensure_ascii=False, indent=1))
        except Exception as exc:
            logger.warning("The editor could not choose transitions (%s); using cuts", exc)
            return
        for t in result.transitions:
            choice = t.transition.strip().lower()
            if 2 <= t.scene <= len(film.scenes) and choice in ("cut", "dissolve", "fade"):
                film.scenes[t.scene - 1].transition_in = choice

    def _write_status_files(self, film: Film) -> None:
        """The same files Script2VideoPipeline writes, so the status page shows this run too."""
        self._save(self._path("characters.json"), [c.model_dump() for c in film.characters])
        storyboard, cameras, n = [], {}, 0
        total = sum(len(s.shots) for s in film.scenes)
        for s_idx, scene in enumerate(film.scenes):
            for shot in scene.shots:
                cam = cameras.setdefault((s_idx, shot.setup), {"idx": len(cameras), "active_shot_idxs": [], "parent_cam_idx": None, "parent_shot_idx": None})
                cam["active_shot_idxs"].append(n)
                audio = self._audio_text(self._beat(film, scene, shot, shot.visible, True))
                storyboard.append({"idx": n, "is_last": n == total - 1, "cam_idx": cam["idx"], "visual_desc": shot.action, "audio_desc": audio})
                self._save(self._path("shots", str(n), "shot_description.json"), {
                    "idx": n, "cam_idx": cam["idx"], "variation_type": self._setup(scene, shot).size, "motion_desc": shot.action,
                    "audio_desc": audio, "ff_desc": shot.first_frame, "lf_desc": shot.last_frame, "seconds": shot.seconds})
                n += 1
        self._save(self._path("storyboard.json"), storyboard)
        self._save(self._path("camera_tree.json"), list(cameras.values()))

    # ---- shot helpers -------------------------------------------------------

    @staticmethod
    def _setup(scene: FilmScene, shot: Shot) -> Setup:
        return next((s for s in scene.setups if s.id == shot.setup), scene.setups[0])

    @staticmethod
    def _has_states(scene: FilmScene) -> bool:
        return bool(scene.opening_state.people) or any(s.state_after.people for s in scene.shots)

    def _names_in(self, scene: FilmScene, shot: Shot, state: Moment) -> List[str]:
        """The people of this shot who are in the place at the given moment (someone who arrives is not in the first frame)."""
        if not self._has_states(scene):
            return list(shot.visible)
        there = {p.name for p in state.people}
        return [n for n in shot.visible if n in there]

    def _check_state(self, scene: FilmScene, state: Moment, names: List[str], full_view: bool) -> Moment:
        """What a picture of these people must show. A close view is not asked about positions or hands, and
        only objects that move during the scene are asked about (fixed furniture gave false alarms)."""
        if not full_view:
            return Moment()
        moving = moving_objects(scene)
        return Moment(people=[p for p in state.people if p.name in names], objects=[o for o in state.objects if _norm(o.name) in moving])

    def _beat(self, film: Film, scene: FilmScene, shot: Shot, end_names: List[str], full_view: bool) -> ShotBeat:
        return ShotBeat(action=shot.action, end_state=shot.last_frame, props_after="", present_after=end_names,
                        state_after=self._check_state(scene, shot.state_after, end_names, full_view), checks=[],
                        lines=[shot.line] if shot.line else [], sound=shot.sound, lenient=not full_view)

    def _people_text(self, film: Film, state: Moment, names: List[str]) -> str:
        out = []
        for name in names:
            c = self._character(film, name)
            text = f"{name} ({c.appearance} Wearing {c.wardrobe})" if c else name
            p = next((p for p in state.people if p.name == name), None)
            if p:
                text += f" is {p.position}, holding {p.holding if _holding(p.holding) else 'nothing'}"
            out.append(text + ".")
        return " ".join(out)

    def _face_checks(self, verdict: Verdict, frames: List[Any], names: List[str], limit: float) -> Dict[str, Dict[str, float]]:
        """Measured identity: the lowest similarity between each person's face in the frames and their character sheet.
        Only faces of at least min_face_size pixels decide (medium shots and close-ups); where such a face passes, the
        vision model's opinion about identity no longer decides. Smaller faces are recorded but decide nothing."""
        refs = {n: self._face_refs[n] for n in names if n in self._face_refs}
        if not refs or not frames:
            return {}
        worst: Dict[str, float] = {}
        small: Dict[str, float] = {}
        for frame in frames:
            for name, hit in self.face_id.scores(frame, refs).items():
                if hit is not None:
                    bucket = worst if hit[1] >= self.min_face_size else small
                    bucket[name] = min(hit[0], bucket.get(name, 1.0))
        for name, score in small.items():
            if name not in worst:
                verdict.checks.append(CheckResult(
                    name=f"{name}'s face, too small to judge (recorded only)", kind="measure", hard=False, passed=score >= limit,
                    detail=f"{name}'s face is small in this shot; similarity {score:.2f} is recorded but does not decide"))
        for name, score in worst.items():
            ok = score >= limit
            verdict.checks.append(CheckResult(
                name=f"{name}'s face matches the character sheet (measured)", kind="measure", passed=ok,
                detail=f"{name}'s face does not match the character sheet (similarity {score:.2f}, needs {limit:.2f}); keep exactly the face of the reference"))
            if ok:
                for check in verdict.checks:
                    if not check.passed and check.hard and name in check.name and ("portrait" in check.name or "same person" in check.name):
                        check.hard = False
                        check.detail = "overruled by the measured face score: " + check.detail
        return {"judged": {k: round(v, 2) for k, v in worst.items()}, "small": {k: round(v, 2) for k, v in small.items()}}

    # ---- 4. assets: character sheets and location plates --------------------

    async def assets(self, film: Film) -> Tuple[Dict[str, str], Dict[str, str]]:
        started = time.time()
        portraits = await self.portraits(film)
        if self.face_id.available:
            for name, path in portraits.items():
                ref = self.face_id.reference(path)
                if ref is None:
                    self._say(f"   ⚠️ No face could be measured on {name}'s character sheet; {name} is checked by the vision model only.")
                else:
                    self._face_refs[name] = ref
        else:
            self._say("   ℹ️ Face models are not installed, so faces are checked by the vision model only "
                      "(install them with: main_film.py --get-face-models).")
        plates: Dict[str, str] = {}
        for scene in film.scenes:
            loc = film.location(scene.location)
            if loc.name in plates or not scene.setups:
                continue
            path = self._path("locations", _safe(loc.name), "plate.png")
            if not os.path.exists(path):
                self._say(f"🏠 Making the empty plate of the location '{loc.name}'...")
            names = {c.name.lower() for c in film.characters}
            lying = [o for o in scene.opening_state.objects if not any(n in o.where.lower() for n in names)]
            objects = " ".join(f"{o.name} is {o.where}." for o in lying)
            prompt = (f"Create an image following the given description:\n{film.style}. One sharp frame of a film. {scene.setups[0].framing} "
                      f"Location: {loc.description} {loc.layout} {objects} The place is empty: there are no people at all.")

            async def judge(image):
                return await self.check_picture(film, image, [Check(question="Is any person visible in the picture?", expected=False)], [], {}, False)

            await self._checked_picture(path, self._dir("locations", _safe(loc.name), "plate_candidates"), f"plate of {loc.name}",
                                        [("flux", self.image_generator, prompt, [])], judge)
            plates[loc.name] = path
        self._timed("assets", started)
        return portraits, plates

    # ---- 5. keyframes -------------------------------------------------------

    def _compose_strategies(self, film: Film, scene: FilmScene, shot: Shot, setup: Setup, names: List[str], state: Moment,
                            portraits: Dict[str, str], anchor: str, anchor_is_master: bool, fix: str) -> List[Tuple[str, Any, str, List[str]]]:
        loc = film.location(scene.location)
        people = self._people_text(film, state, names)
        objects = " ".join(f"{o.name} is {o.where}." for o in state.objects) if setup.full_view else ""
        crowd = "" if scene.background_people else " Only the people named are in the picture, nobody else."
        seen = [n for n in names if n in portraits]
        what = ("a wide view of this same scene at this same moment; show the same room and the same people in the same clothes from the new camera position"
                if anchor_is_master else "the empty location; keep this room, its furniture, light and colours")
        fix_text = f" Continuity with the shot before: {fix}" if fix else ""

        flux_refs = [anchor] + [portraits[n] for n in seen[:5]]
        flux = (f"Create an image following the given description:\n{film.style}. One sharp frame of a film. {setup.framing} "
                f"Location: {loc.description} {loc.layout} In the picture: {shot.first_frame} {people} {objects} "
                f"Image 0 shows {what}. "
                + " ".join(f"Image {i + 1} is the reference for {n}: draw the same person in the same clothes." for i, n in enumerate(seen[:5]))
                + f"{crowd}{fix_text} Natural hands with five fingers.")
        qwen_refs = [anchor] + [portraits[n] for n in seen[:2]]
        qwen = (f"Picture 1 shows {what}. "
                + " ".join(f"Picture {i + 2} shows {self._look(film, n)}, wearing {self._character(film, n).wardrobe}." for i, n in enumerate(seen[:2]))
                + f" Create one sharp film frame: {setup.framing} In the picture: {self._unname(film, shot.first_frame)} "
                f"{self._unname(film, ' '.join(f'{p.name} is {p.position}.' for p in state.people if p.name in names))} {objects} "
                f"Each person keeps exactly their own face and their own clothes.{crowd}{fix_text} Photorealistic, natural hands with five fingers.")
        by_name = {"flux": ("flux", self.image_generator, flux, flux_refs), "qwen": ("qwen", self.edit_generator, qwen, qwen_refs)}
        order = [by_name[k] for k in self.keyframe_order if k in by_name] or [by_name["flux"]]
        if len(seen) > 2 and len(order) > 1:  # the edit model takes two character sheets at most
            order.sort(key=lambda s: s[0] != "flux")
        return [order[i % len(order)] for i in range(max(self.image_attempts, len(order)))]

    async def keyframe(self, film: Film, scene: FilmScene, scene_ns: Any, shot: Shot, n: int, setup: Setup, state_before: Moment,
                       start_names: List[str], latest: Dict[str, Tuple[str, List[str], Moment]], portraits: Dict[str, str],
                       plates: Dict[str, str]) -> str:
        path = self._path("shots", str(n), "first_frame.png")
        if os.path.exists(path):
            return path
        self._say(f"🖼️ Shot {n + 1}: making the first frame (setup {setup.id}, {setup.size})...")
        fix = self._qa_fix.get(n, "")
        state = Moment(people=[p for p in state_before.people if p.name in start_names], objects=list(state_before.objects))
        check_state = self._check_state(scene, state_before, start_names, setup.full_view)
        strategies: List[Tuple[str, Any, str, List[str]]] = []
        same_camera = latest.get(setup.id)
        ref_image = None
        if same_camera:
            ref_path, ref_names, ref_state = same_camera
            with Image.open(ref_path) as ref:
                ref.load()
                ref_image = ref.copy()
            unchanged = set(ref_names) == set(start_names) and state_key(ref_state, ref_names) == state_key(state_before, start_names)
            if unchanged and not fix:
                strategies.append(("same camera, frame reused", _Reuse(ref_path), "", []))
            staying = [x for x in start_names if x in ref_names]
            arriving = [x for x in start_names if x not in ref_names and x in portraits][:2]
            start_beat = ShotBeat(action="", end_state=shot.first_frame, present_after=start_names, state_after=check_state)
            edit_prompt = self._edit_prompt(film, scene_ns, start_beat, staying, arriving, True) + (f" Continuity with the shot before: {fix}" if fix else "")
            strategies += [("same camera, edited", self.edit_generator, edit_prompt, [ref_path] + [portraits[a] for a in arriving])] * (1 if unchanged else 2)
        master = latest.get(scene.setups[0].id)
        if master and setup.id != scene.setups[0].id:
            anchor, anchor_is_master = master[0], True
        else:
            anchor, anchor_is_master = plates[film.location(scene.location).name], False
        strategies += self._compose_strategies(film, scene, shot, setup, start_names, state, portraits, anchor, anchor_is_master, fix)

        async def judge(image):
            verdict = await self.check_picture(film, image, [], start_names, portraits, scene.background_people,
                                               description=shot.first_frame, state=check_state, lenient=not setup.full_view)
            self._face_checks(verdict, [_pil_to_bgr(image)], start_names, self.min_face_score)
            return verdict

        def finish(image: Image.Image) -> Image.Image:
            if image.size != (FRAME_W, FRAME_H):
                image = image.resize((FRAME_W, FRAME_H), Image.LANCZOS)
            # a frame from a camera that was used before takes that camera's light and colour, so they cannot drift
            return match_colour(image, ref_image) if ref_image is not None else image

        await self._checked_picture(path, self._dir("shots", str(n), "first_frame_candidates"), f"shot {n + 1} first frame",
                                    strategies, judge, postprocess=finish)
        return path

    # ---- 6. clips -----------------------------------------------------------

    async def _speech_check(self, verdict: Verdict, clip_path: str, shot: Shot) -> Dict[str, Any]:
        if self.transcriber is None:
            return {}
        heard = await self.transcriber.transcribe(clip_path)
        if heard is None:
            return {}
        if shot.line:
            match = speech_match(shot.line.text, heard)
            verdict.checks.append(CheckResult(
                name="the line is spoken as written", kind="speech", passed=match >= self.min_speech_match,
                detail=f"the line should be \"{shot.line.text}\" but what is heard is \"{heard[:120]}\" ({match:.0%} of the words); "
                       f"{shot.line.speaker} must say the line exactly"))
            return {"heard": heard, "match": round(match, 2)}
        extra = len(heard.split())
        # advisory for now: speech-to-text sometimes hears words in pure background sound
        verdict.checks.append(CheckResult(name="nobody speaks", kind="speech", passed=extra <= 3, hard=False,
                                          detail=f"the shot has no dialogue but this is heard: \"{heard[:120]}\""))
        return {"heard": heard}

    async def shot_clip(self, film: Film, scene_ns: Any, shot: Shot, beat: ShotBeat, n: int, first: str, end: Optional[str],
                        portraits: Dict[str, str], start_names: List[str]) -> str:
        path = self._path("shots", str(n), "video.mp4")
        if os.path.exists(path):
            return path
        folder = self._dir("shots", str(n), "video_candidates")
        record_path = os.path.join(folder, "selection.json")
        record = self._load(record_path) or {"candidates": []}
        audio = self._audio_text(beat)
        base_prompt = (shot.action + " Smooth, natural, unhurried movement that continues until the very end. The camera does not move. "
                       "Everyone keeps the same face and clothes, and nobody changes places unless the action says so. Nobody takes off, puts on "
                       "or adjusts any clothing. Nobody leaves the room or walks back the way they came. Sharp focus, no motion blur."
                       + ("\n" + audio if audio else ""))
        with Image.open(first) as image:
            image.load()
            start_copy = image.copy()
        end_copy = None
        if end:
            with Image.open(end) as image:
                image.load()
                end_copy = image.copy()
        everyone = list(dict.fromkeys(list(start_names) + list(beat.present_after)))
        fix = ""
        for attempt in range(self.video_attempts):
            cand_path = os.path.join(folder, f"candidate_{attempt}.mp4")
            entry = next((c for c in record["candidates"] if c["index"] == attempt), None)
            if entry is None or not os.path.exists(cand_path):
                # the first tries pin the clip to both keyframes; the last one uses the first frame only, because two
                # keyframes that differ a lot can force the video model into a morph
                use_end = end is not None and attempt < 2
                mode = "start+end frames" if use_end else "start frame only"
                self._say(f"🎬 Shot {n + 1}: rendering {shot.seconds} s (attempt {attempt + 1}, {mode})...")
                prompt = base_prompt + (f"\nImportant: {fix}" if fix else "")
                if end is not None and not use_end:
                    prompt += f"\nBy the end: {shot.last_frame}"
                output = await self.video_generator.generate_single_video(
                    prompt=prompt, reference_image_paths=[first, end] if use_end else [first], duration=shot.seconds)
                output.save(cand_path)
                frames = video_frames(cand_path)
                if frames:
                    verdict, measures = await self.check_clip(film, scene_ns, beat, frames, start_copy, portraits, start_names,
                                                              end_frame=end_copy if use_end else None)
                    sampled = [frames[min(len(frames) - 1, int(f * len(frames)))] for f in (0.1, 0.3, 0.5, 0.7, 0.95)]
                    measures["faces"] = self._face_checks(verdict, sampled, everyone, self.min_clip_face_score)
                    measures["speech"] = await self._speech_check(verdict, cand_path, shot)
                else:
                    verdict, measures = Verdict(checks=[CheckResult(name="the clip can be played", passed=False, kind="measure",
                                                                    detail="the video file could not be read")]), {}
                entry = {"index": attempt, "mode": mode, "strategy": mode, "prompt": prompt, "passed": verdict.passed, "failures": len(verdict.failures),
                         "review": {"score": verdict.score, "critical": [c.detail for c in verdict.failures], "minor": [], "fix": verdict.fix_text()},
                         "checks": [c.model_dump() for c in verdict.checks], "frames": len(frames), **measures}
                record["candidates"] = [c for c in record["candidates"] if c["index"] != attempt] + [entry]
                self._save(record_path, record)
                self._say_verdict(f"shot {n + 1} clip", attempt + 1, verdict)
            if entry["passed"]:
                break
            fix = entry["review"]["fix"]
        best = min(record["candidates"], key=lambda c: (not c["passed"], c["failures"], c["index"]))
        record["selected_index"] = best["index"]
        record["accepted"] = best["passed"]
        self._save(record_path, record)
        if not best["passed"] and not self.allow_imperfect:
            self._fail(folder, f"shot {n + 1} clip", best["review"]["critical"])
        shutil.copyfile(os.path.join(folder, f"candidate_{best['index']}.mp4"), path + ".tmp")
        os.replace(path + ".tmp", path)
        if not best["passed"]:
            self._say(f"   ⚠️ shot {n + 1} clip: no attempt passed every check; kept the best one and listed it for a person to look at.")
        return path

    async def shot(self, film: Film, scene: FilmScene, shot: Shot, n: int, state_before: Moment, prev: Optional[Tuple[Shot, str]],
                   latest: Dict[str, Tuple[str, List[str], Moment]], portraits: Dict[str, str], plates: Dict[str, str]) -> str:
        """One shot from first frame to accepted clip."""
        video = self._path("shots", str(n), "video.mp4")
        if os.path.exists(video):
            return video
        setup = self._setup(scene, shot)
        start_names = self._names_in(scene, shot, state_before)
        end_names = self._names_in(scene, shot, shot.state_after)
        beat = self._beat(film, scene, shot, end_names, setup.full_view)
        scene_ns = SimpleNamespace(background_people=scene.background_people, key_props=film.props_text())

        started = time.time()
        first = self._path("shots", str(n), "first_frame.png")
        if prev is not None and prev[0].setup == shot.setup and n not in self._qa_fix:
            self._last_frame_to(prev[1], first)  # same camera as the shot before: one continuous take, no cut
        else:
            await self.keyframe(film, scene, scene_ns, shot, n, setup, state_before, start_names, latest, portraits, plates)

        end = None
        changes = setup.full_view and (set(start_names) != set(end_names)
                                       or state_key(state_before, start_names) != state_key(shot.state_after, end_names))
        if self.end_keyframes == "always" and setup.full_view or self.end_keyframes == "changes" and changes:
            end = await self.end_frame(film, scene_ns, beat, n, first, portraits, start_names)
        self._timed("keyframes", started)

        started = time.time()
        clip = await self.shot_clip(film, scene_ns, shot, beat, n, first, end, portraits, start_names)
        self._timed("clips", started)
        return clip

    # ---- 7. editor ----------------------------------------------------------

    def edit_list(self, film: Film, clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The edit decision list: how each clip joins the one before it, and which parts of it are kept."""
        edl: List[Dict[str, Any]] = []
        for i, clip in enumerate(clips):
            if i == 0:
                join = "start"
            elif clip["scene"] != clips[i - 1]["scene"]:
                join = film.scenes[clip["scene"]].transition_in
            elif clip["setup"] == clips[i - 1]["setup"]:
                join = "continuous"
            else:
                join = "cut"
            frames = video_frames(clip["path"])
            fps = 24.0
            # frozen stretches are trimmed, except while someone speaks (the sound must stay whole)
            keep = [(0.0, len(frames) / fps)] if clip.get("speaks") else self._keep_ranges(frames, fps)
            edl.append({"shot": clip["shot"], "clip": clip["path"], "join": join, "keep": [[round(a, 3), round(b, 3)] for a, b in keep]})
        self._save(self._path("edit.json"), edl)
        return edl

    def assemble_film(self, edl: List[Dict[str, Any]]) -> str:
        from moviepy import VideoFileClip, afx, concatenate_videoclips, vfx

        final_path = self._path("final_video.mp4")
        if os.path.exists(final_path):
            return final_path
        self._say("🎞️ Editor: cutting the film together...")
        sources, groups = [], [[]]  # groups are separated by dissolves
        for entry in edl:
            clip = VideoFileClip(entry["clip"])
            sources.append(clip)
            fps = clip.fps or 24.0
            offset = 1.0 / fps if entry["join"] == "continuous" else 0.0  # its first frame repeats the last frame before it
            pieces = []
            for a, b in entry["keep"]:
                a, b = max(a, offset), min(b, clip.duration)
                if b - a > 1.0 / fps:
                    pieces.append(clip.subclipped(a, b))
            if not pieces:
                continue
            if entry["join"] == "fade" and groups[-1]:
                groups[-1][-1] = groups[-1][-1].with_effects([vfx.FadeOut(self.fade_seconds), afx.AudioFadeOut(self.fade_seconds)])
                pieces[0] = pieces[0].with_effects([vfx.FadeIn(self.fade_seconds), afx.AudioFadeIn(self.fade_seconds)])
            if entry["join"] == "dissolve" and groups[-1]:
                groups.append([])
            groups[-1].extend(pieces)
        parts = [concatenate_videoclips(g, method="chain") if len(g) > 1 else g[0] for g in groups if g]
        if len(parts) == 1:
            final = parts[0]
        else:
            d = self.dissolve_seconds
            mixed = [parts[0].with_effects([afx.AudioFadeOut(d)])]
            for part in parts[1:]:
                mixed.append(part.with_effects([vfx.CrossFadeIn(d), afx.AudioFadeIn(d)]))
            final = concatenate_videoclips(mixed, method="compose", padding=-d)
        tmp = final_path.replace(".mp4", ".part.mp4")
        has_audio = final.audio is not None
        final.write_videofile(tmp, codec="libx264", audio_codec="aac", fps=sources[0].fps or 24, ffmpeg_params=["-crf", "17"], logger=None)
        for clip in sources:
            clip.close()
        if has_audio and self._even_loudness(tmp, final_path):
            os.remove(tmp)
        else:
            os.replace(tmp, final_path)
        return final_path

    @staticmethod
    def _even_loudness(src: str, dst: str) -> bool:
        """Bring the whole film to one loudness, so no shot is louder than the next. The picture is copied untouched."""
        try:
            import imageio_ffmpeg

            tmp = dst.replace(".mp4", ".loud.mp4")
            done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src, "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                                   "-ar", "48000", "-c:a", "aac", "-b:a", "192k", tmp], capture_output=True)
            if done.returncode != 0 or not os.path.exists(tmp):
                return False
            os.replace(tmp, dst)
            return True
        except Exception as exc:
            logger.warning("Loudness could not be evened out (%s)", exc)
            return False

    # ---- 8. final QA --------------------------------------------------------

    async def final_qa(self, film: Film, edl: List[Dict[str, Any]], clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Compare the frames on both sides of every cut inside a scene: same people, same clothes."""
        problems: List[Dict[str, Any]] = []
        for i in range(1, len(edl)):
            if edl[i]["join"] != "cut":
                continue
            before, after = clips[i - 1], clips[i]
            common = [x for x in before["end_names"] if x in after["start_names"]]
            if not common:
                continue
            a = self._path("shots", str(before["shot"]), "clip_last_frame.png")
            b = self._path("shots", str(after["shot"]), "first_frame.png")
            if not (os.path.exists(a) and os.path.exists(b)):
                continue
            questions = []
            for name in common:
                look = self._look(film, name)
                questions.append((name, f"Is {look} wearing the same clothes in both pictures?", "clothes"))
                questions.append((name, f"Does {look} have the same face and hair in both pictures?", "face and hair"))
            with Image.open(a) as ia, Image.open(b) as ib:
                parts = (_image_part("PICTURE 1, the last frame before a cut:", ia, 896)
                         + _image_part("PICTURE 2, the first frame after the cut (the same moment from another camera):", ib, 896))
            answers = await self._answers_on_parts(parts, [q for _, q, _ in questions])
            wrong = [f"{name}'s {what} differ from the shot before ({ans.evidence[:100]})"
                     for (name, _, what), ans in zip(questions, answers) if ans.answer.strip().lower().startswith("n")]
            if wrong:
                can_redo = i + 1 >= len(edl) or edl[i + 1]["join"] != "continuous"
                problems.append({"shot": after["shot"], "after_shot": before["shot"], "problem": "; ".join(wrong), "can_redo": can_redo})
        return problems

    def _archive_shot(self, n: int) -> None:
        folder = self._dir("shots", str(n))
        kept = os.path.join(folder, f"_redo_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(kept, exist_ok=True)
        for name in ("first_frame.png", "last_frame.png", "video.mp4", "clip_last_frame.png",
                     "first_frame_candidates", "last_frame_candidates", "video_candidates"):
            if os.path.exists(os.path.join(folder, name)):
                os.replace(os.path.join(folder, name), os.path.join(kept, name))

    # ---- 9. scorecard -------------------------------------------------------

    def scorecard(self, film: Film, qa_problems: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Numbers for this run, read from the files every stage wrote. This is what tells whether a change to a
        prompt, a model or a limit made things better across scripts, instead of judging by one video."""
        root = self.working_dir
        stages = {
            "character sheets": ("character_portraits/*/front_candidates", lambda d: os.path.join(os.path.dirname(d), "front.png")),
            "location plates": ("locations/*/plate_candidates", lambda d: os.path.join(os.path.dirname(d), "plate.png")),
            "keyframes": ("shots/*/first_frame_candidates", lambda d: os.path.join(os.path.dirname(d), "first_frame.png")),
            "end keyframes": ("shots/*/last_frame_candidates", lambda d: os.path.join(os.path.dirname(d), "last_frame.png")),
            "clips": ("shots/*/video_candidates", lambda d: os.path.join(os.path.dirname(d), "video.mp4")),
        }
        card: Dict[str, Any] = {"shots": sum(len(s.shots) for s in film.scenes), "planned_seconds": sum(sh.seconds for s in film.scenes for sh in s.shots),
                                "stages": {}, "strategies": {}, "failed_checks": {}, "minutes": {k: round(v / 60, 1) for k, v in self._timing.items()}}
        failed: Counter = Counter()
        needs: List[Dict[str, Any]] = [{"what": "plan", "file": "film.json", "problems": [p]} for p in film.issues_left]
        faces, small_faces, speech = [], [], []
        for stage, (pattern, output_of) in stages.items():
            items = first_try = accepted = tries = 0
            for folder in sorted(glob.glob(os.path.join(root, *pattern.split("/")))):
                record = self._load(os.path.join(folder, "selection.json"))
                if not record or not record.get("candidates"):
                    continue
                cands = sorted(record["candidates"], key=lambda c: c["index"])
                items += 1
                tries += len(cands)
                first_try += bool(cands[0]["passed"])
                best = min(cands, key=lambda c: (not c["passed"], c["failures"], c["index"]))
                accepted += bool(best["passed"])
                for c in cands:
                    key = f"{stage}: {c.get('strategy') or c.get('mode') or '?'}"
                    stat = card["strategies"].setdefault(key, {"tries": 0, "passed": 0})
                    stat["tries"] += 1
                    stat["passed"] += bool(c["passed"])
                    for check in c.get("checks", []):
                        if not check["passed"] and check.get("hard", True):
                            failed[f"{stage}: {re.sub(r'^last frame: ', '', check['name'])}"] += 1
                if stage == "clips":
                    faces += list((best.get("faces") or {}).get("judged", {}).values())
                    small_faces += list((best.get("faces") or {}).get("small", {}).values())
                    if "match" in (best.get("speech") or {}):
                        speech.append(best["speech"]["match"])
                if not best["passed"]:
                    out = output_of(folder)
                    label = os.path.relpath(out, root).replace("\\", "/")
                    needs.append({"what": f"{stage}: {label}", "file": label, "problems": best["review"]["critical"][:5]})
            if items:
                card["stages"][stage] = {"made": items, "passed_first_try": first_try, "passed_in_the_end": accepted,
                                         "tries": tries, "first_try_rate": round(first_try / items, 2)}
        for p in qa_problems or []:
            needs.append({"what": f"cut from shot {p['after_shot'] + 1} to shot {p['shot'] + 1}", "file": f"shots/{p['shot']}/video.mp4",
                          "problems": [p["problem"]]})
        card["failed_checks"] = dict(failed.most_common(15))
        if faces:
            card["face_similarity"] = {"lowest": min(faces), "median": sorted(faces)[len(faces) // 2]}
        if small_faces:
            card["face_similarity_small_faces_not_judged"] = {"lowest": min(small_faces), "median": sorted(small_faces)[len(small_faces) // 2]}
        if speech:
            card["spoken_lines"] = {"lines": len(speech), "matched": sum(1 for m in speech if m >= self.min_speech_match),
                                    "average_match": round(sum(speech) / len(speech), 2)}
        card["needs_human"] = len(needs)
        self._save(self._path("scorecard.json"), card)
        self._save(self._path("needs_human.json"), needs)
        return card

    def _say_scorecard(self, card: Dict[str, Any]) -> None:
        self._say("📊 Scorecard:")
        for stage, s in card["stages"].items():
            self._say(f"     {stage}: {s['passed_first_try']} of {s['made']} passed first time, {s['passed_in_the_end']} passed in the end ({s['tries']} tries)")
        for name, count in list(card["failed_checks"].items())[:5]:
            self._say(f"     failed most: {name} ({count}x)")
        if card["needs_human"]:
            self._say(f"   👤 {card['needs_human']} item(s) need a person: see needs_human.json")
        else:
            self._say("   👤 Nothing needs a person: every stage passed its checks.")

    # ---- run ----------------------------------------------------------------

    async def __call__(self, script: str, user_requirement: str = "", style: str = "Realistic, cinematic") -> str:
        with RunLock(self.working_dir):
            return await self._run(script, user_requirement, style)

    async def _run(self, script: str, user_requirement: str, style: str) -> str:
        started = time.time()
        film = await self.plan_film(script, user_requirement, style)
        self._timed("plan", started)
        self._write_status_files(film)
        portraits, plates = await self.assets(film)

        contexts: Dict[int, Dict[str, Any]] = {}
        clips: List[Dict[str, Any]] = []
        total = sum(len(s.shots) for s in film.scenes)
        n = 0
        for s_idx, scene in enumerate(film.scenes):
            latest: Dict[str, Tuple[str, List[str], Moment]] = {}
            state, prev = scene.opening_state, None
            for shot in scene.shots:
                contexts[n] = dict(film=film, scene=scene, shot=shot, n=n, state_before=state, prev=prev, latest=dict(latest),
                                   portraits=portraits, plates=plates)
                clip = await self.shot(**contexts[n])
                last = self._last_frame_to(clip, self._path("shots", str(n), "clip_last_frame.png"))
                end_names = self._names_in(scene, shot, shot.state_after)
                latest[shot.setup] = (last, end_names, shot.state_after)
                clips.append({"shot": n, "scene": s_idx, "setup": shot.setup, "path": clip, "speaks": bool(shot.line),
                              "start_names": self._names_in(scene, shot, state), "end_names": end_names})
                state, prev = shot.state_after, (shot, clip)
                n += 1
                self._say(f"☑️ Shot {n} of {total} done.")

        qa_path = self._path("final_qa.json")
        final_path = self._path("final_video.mp4")
        qa = self._load(qa_path) if os.path.exists(final_path) else None
        problems: List[Dict[str, Any]] = qa["problems"] if qa else []
        if qa is None:
            for round_no in range(self.qa_rounds + 1):
                started = time.time()
                edl = self.edit_list(film, clips)
                final_path = self.assemble_film(edl)
                self._say("🔍 Final QA: comparing both sides of every cut...")
                problems = await self.final_qa(film, edl, clips)
                self._timed("edit and final QA", started)
                redo = [p for p in problems if p["can_redo"]] if round_no < self.qa_rounds else []
                if not redo:
                    break
                for p in redo:
                    k = p["shot"]
                    self._say(f"   ↩️ Shot {k + 1} does not match the shot before it ({p['problem'][:140]}); making it again.")
                    self._archive_shot(k)
                    self._qa_fix[k] = p["problem"]
                    clips[k]["path"] = await self.shot(**contexts[k])
                    self._last_frame_to(clips[k]["path"], self._path("shots", str(k), "clip_last_frame.png"))
                os.remove(final_path)
            self._save(qa_path, {"problems": problems})
        card = self.scorecard(film, problems)
        self._say_scorecard(card)
        self._say(f"✅ Finished: {final_path}")
        return final_path
