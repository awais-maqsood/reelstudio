import asyncio
import copy
import json
import os
import tempfile
import unittest

import cv2
import numpy as np
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from PIL import Image

from interfaces.image_output import ImageOutput
from interfaces.video_output import VideoOutput
from pipelines.continuous_pipeline import CheckResult, Verdict, video_frames
from pipelines.film_pipeline import FilmPipeline
from pipelines.film_plan import FilmScene, SceneBrief, SceneShots, scene_issues, script_lines, split_script
from tools.comfyui_api import VideoGeneratorComfyUI
from tools.transcriber import speech_match

SCRIPT = """INT. BAKERY - MORNING
Mia sets a tray on the counter. Tom waits at the counter.
Tom: (smiling) One croissant, please.
Mia hands him a paper bag.
Mia: Fresh out of the oven.
"""

BIBLE = {
    "style": "Realistic",
    "characters": [
        {"name": "Mia", "appearance": "28, black hair.", "wardrobe": "red apron over a white shirt", "gender": "woman",
         "look": "the young woman with black hair", "outfit_items": ["red apron", "white shirt"], "voice": "warm"},
        {"name": "Tom", "appearance": "35, brown hair.", "wardrobe": "grey coat, blue scarf", "gender": "man",
         "look": "the man with brown hair", "outfit_items": ["grey coat", "blue scarf"], "voice": "low"}],
    "locations": [{"name": "bakery", "description": "A small bakery with a wooden counter.", "layout": "The counter is at the back."}],
    "props": [{"name": "the tray", "description": "a metal tray of croissants"}],
    "scenes": [{"location": "bakery", "time": "morning", "first_words": "INT. BAKERY - MORNING Mia sets a tray", "summary": "Mia serves Tom.",
                "people": ["Mia", "Tom"]}],
}

MIA_TRAY = {"name": "Mia", "position": "behind the counter", "holding": "the tray"}
MIA_FREE = {"name": "Mia", "position": "behind the counter", "holding": "nothing"}
TOM_FREE = {"name": "Tom", "position": "in front of the counter", "holding": "nothing"}
TOM_BAG = {"name": "Tom", "position": "in front of the counter", "holding": "a paper bag"}


def scene_shots(last_setup="A", with_mia_line=True):
    return {
        "setups": [{"id": "A", "size": "wide", "framing": "Wide static shot of the counter.", "full_view": True},
                   {"id": "B", "size": "close-up", "framing": "Close-up of the customer.", "full_view": False}],
        "opening_state": {"people": [MIA_TRAY, TOM_FREE], "objects": [{"name": "the tray", "where": "in Mia's hands"}]},
        "shots": [
            {"setup": "A", "visible": ["Mia"], "first_frame": "Mia holds the tray.", "action": "Static camera. Mia sets the tray on the counter.",
             "last_frame": "The tray is on the counter.", "seconds": 4,
             "state_after": {"people": [MIA_FREE, TOM_FREE], "objects": [{"name": "the tray", "where": "on the counter"}]}},
            {"setup": "B", "visible": ["Tom"], "first_frame": "Tom smiles.", "action": "Static camera. Tom speaks.", "last_frame": "Tom smiles.",
             "seconds": 2, "line": {"speaker": "Tom", "text": "One croissant, please.", "manner": "smiling"},
             "state_after": {"people": [MIA_FREE, TOM_FREE], "objects": [{"name": "the tray", "where": "on the counter"}]}},
            {"setup": "A", "visible": ["Mia", "Tom"], "first_frame": "Both at the counter.", "action": "Static camera. Mia hands Tom a paper bag.",
             "last_frame": "Tom holds the bag.", "seconds": 4,
             "state_after": {"people": [MIA_FREE, TOM_BAG], "objects": [{"name": "the tray", "where": "on the counter"}]}},
            {"setup": last_setup, "visible": ["Mia", "Tom"] if last_setup == "A" else ["Tom"], "first_frame": "Mia smiles.",
             "action": "Static camera. Mia speaks." if with_mia_line else "Static camera. Tom nods.", "last_frame": "Both smile.", "seconds": 3,
             "line": {"speaker": "Mia", "text": "Fresh out of the oven."} if with_mia_line and last_setup == "A" else None,
             "state_after": {"people": [MIA_FREE, TOM_BAG], "objects": [{"name": "the tray", "where": "on the counter"}]}},
        ],
    }


def _textured(seed, size=(160, 90)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def _tiny_mp4(path, seed, frames=6, size=(64, 36)):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
    rng = np.random.default_rng(seed)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    writer.release()


class FakeImages:
    def __init__(self, name):
        self.name, self.calls = name, []

    async def generate_single_image(self, prompt, reference_image_paths=None, size=None, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths or [])})
        return ImageOutput(fmt="pil", ext="png", data=_textured(len(self.calls) + (100 if self.name == "edit" else 0)))


class FakeVideos:
    def __init__(self, tmp):
        self.calls, self.tmp = [], tmp

    async def generate_single_video(self, prompt, reference_image_paths=None, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths or []), "duration": kwargs.get("duration")})
        path = os.path.join(self.tmp, f"gen_{len(self.calls)}.mp4")
        _tiny_mp4(path, len(self.calls))
        with open(path, "rb") as f:
            return VideoOutput(fmt="bytes", ext="mp4", data=f.read())


class Planner:
    """Answers each planning role from its system prompt."""

    def __init__(self, director_answers, qa_answer="yes"):
        self.director_answers = list(director_answers)
        self.director_calls = []
        self.qa_answers = [qa_answer]

    def __call__(self, messages):
        system = messages[0].content
        if "You are the showrunner" in system:
            return AIMessage(content=json.dumps(BIBLE))
        if "You are a film director" in system:
            self.director_calls.append(messages[1].content)
            answer = self.director_answers.pop(0) if len(self.director_answers) > 1 else self.director_answers[0]
            return AIMessage(content=json.dumps(answer))
        if "You are a script supervisor" in system:
            return AIMessage(content=json.dumps({"issues": []}))
        if "You are a film editor" in system:
            return AIMessage(content=json.dumps({"transitions": []}))
        answer = self.qa_answers.pop(0) if len(self.qa_answers) > 1 else self.qa_answers[0]
        return AIMessage(content=json.dumps({"answers": [{"id": i, "answer": answer, "evidence": "seen"} for i in range(1, 9)]}))


class NoFaces:
    available = False


def _ok():
    return Verdict(checks=[CheckResult(name="fine", passed=True)])


def _bad(detail="wrong"):
    return Verdict(checks=[CheckResult(name="wrong", passed=False, detail=detail)])


class FilmPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _pipeline(self, planner=None, clip_verdicts=None, **options):
        self.planner = planner or Planner([scene_shots()])
        images, edits, videos = FakeImages("image"), FakeImages("edit"), FakeVideos(self.tmp.name)
        work = os.path.join(self.tmp.name, "run")
        pipeline = FilmPipeline(RunnableLambda(self.planner), images, videos, work, edit_generator=edits, progress=lambda m: None,
                                face_id=NoFaces(), **options)
        clips = list(clip_verdicts or [])

        async def check_picture(*args, **kwargs):
            return _ok()

        async def check_clip(*args, **kwargs):
            return (clips.pop(0) if clips else _ok()), {"longest_still_seconds": 0.0}

        def assemble_film(edl):
            path = os.path.join(work, "final_video.mp4")
            open(path, "wb").close()
            return path

        pipeline.check_picture = check_picture
        pipeline.check_clip = check_clip
        pipeline.assemble_film = assemble_film
        return pipeline, images, edits, videos, work

    def test_cuts_start_from_assets_and_same_camera_shots_continue(self):
        pipeline, images, edits, videos, work = self._pipeline()
        asyncio.run(pipeline(script=SCRIPT))
        shot = lambda n, name: os.path.join(work, "shots", str(n), name)
        plate = os.path.join(work, "locations", "bakery", "plate.png")
        mia = os.path.join(work, "character_portraits", "0_Mia", "front.png")
        tom = os.path.join(work, "character_portraits", "1_Tom", "front.png")

        # shot 1 (wide master, first use): composed from the plate and Mia's sheet; the tray is put down, so it gets an end keyframe
        first = [c for c in images.calls if "In the picture: Mia holds the tray." in c["prompt"]][0]
        self.assertEqual(first["refs"], [plate, mia])
        self.assertEqual(videos.calls[0]["refs"], [shot(0, "first_frame.png"), shot(0, "last_frame.png")])
        self.assertEqual(videos.calls[0]["duration"], 4)
        # shot 2 (close-up, new camera): composed from the master's latest frame and Tom's sheet; nothing changes, so no end keyframe
        close = [c for c in images.calls if "In the picture: Tom smiles." in c["prompt"]][0]
        self.assertEqual(close["refs"], [shot(0, "clip_last_frame.png"), tom])
        self.assertEqual(videos.calls[1]["refs"], [shot(1, "first_frame.png")])
        self.assertEqual(videos.calls[1]["duration"], 3)  # two seconds were planned; the three-word line needs three
        self.assertIn("[Speaker] Tom (smiling): One croissant, please.", videos.calls[1]["prompt"])
        # shot 3 (back to the master): the master's own latest frame is edited, with a sheet only for Tom, who is new in it
        back = [c for c in edits.calls if c["refs"][:1] == [shot(0, "clip_last_frame.png")]][0]
        self.assertEqual(back["refs"], [shot(0, "clip_last_frame.png"), tom])
        self.assertEqual(len(videos.calls[2]["refs"]), 2)
        # shot 4 (same camera as shot 3): one continuous take from the real last frame of shot 3
        last_of_3 = video_frames(shot(2, "video.mp4"))[-1]
        start_of_4 = cv2.imread(shot(3, "first_frame.png"))
        self.assertLess(float(np.abs(last_of_3.astype(int) - start_of_4.astype(int)).mean()), 1.0)
        self.assertEqual(videos.calls[3]["refs"], [shot(3, "first_frame.png")])

        edl = json.load(open(os.path.join(work, "edit.json"), encoding="utf-8"))
        self.assertEqual([e["join"] for e in edl], ["start", "cut", "cut", "continuous"])
        card = json.load(open(os.path.join(work, "scorecard.json"), encoding="utf-8"))
        self.assertEqual(card["stages"]["clips"], {"made": 4, "passed_first_try": 4, "passed_in_the_end": 4, "tries": 4, "first_try_rate": 1.0})
        self.assertEqual(card["stages"]["character sheets"]["made"], 2)
        self.assertEqual(card["stages"]["location plates"]["made"], 1)
        self.assertEqual(json.load(open(os.path.join(work, "needs_human.json"), encoding="utf-8")), [])
        self.assertEqual(len(json.load(open(os.path.join(work, "storyboard.json"), encoding="utf-8"))), 4)

    def test_missing_script_line_goes_back_to_the_director(self):
        planner = Planner([scene_shots(with_mia_line=False), scene_shots()])
        pipeline, *_ = self._pipeline(planner)
        film = asyncio.run(pipeline.plan_film(SCRIPT, "", "Realistic"))
        self.assertEqual(len(planner.director_calls), 2)
        self.assertIn('The script line of Mia is missing or not word for word: "Fresh out of the oven."', planner.director_calls[1])
        self.assertEqual(film.issues_left, [])
        self.assertEqual(film.scenes[0].shots[3].line.text, "Fresh out of the oven.")

    def test_problems_the_director_never_fixes_are_listed(self):
        pipeline, *_ = self._pipeline(Planner([scene_shots(with_mia_line=False)]), inspect_rounds=1)
        film = asyncio.run(pipeline.plan_film(SCRIPT, "", "Realistic"))
        self.assertEqual(len(film.issues_left), 1)
        self.assertIn("Fresh out of the oven.", film.issues_left[0])

    def test_a_clip_that_never_passes_is_kept_and_listed_for_a_person(self):
        pipeline, _i, _e, videos, work = self._pipeline(clip_verdicts=[_bad("Tom's coat is missing"), _bad("a"), _bad("b")])
        asyncio.run(pipeline(script=SCRIPT))
        self.assertEqual(len(videos.calls), 6)  # three tries for shot 1, one each for the rest: the film is still finished
        self.assertIn("Important: Tom's coat is missing", videos.calls[1]["prompt"])
        self.assertEqual(len(videos.calls[2]["refs"]), 1)  # the last try uses the first frame only
        self.assertTrue(os.path.exists(os.path.join(work, "shots", "0", "video.mp4")))
        needs = json.load(open(os.path.join(work, "needs_human.json"), encoding="utf-8"))
        self.assertEqual([n["file"] for n in needs], ["shots/0/video.mp4"])
        card = json.load(open(os.path.join(work, "scorecard.json"), encoding="utf-8"))
        self.assertEqual(card["stages"]["clips"]["passed_first_try"], 3)
        self.assertEqual(card["stages"]["clips"]["passed_in_the_end"], 3)
        self.assertEqual(card["failed_checks"], {"clips: wrong": 3})

    def test_a_shot_that_does_not_match_across_a_cut_is_made_again_once(self):
        planner = Planner([scene_shots(last_setup="B", with_mia_line=False)], qa_answer="no")
        planner.qa_answers = ["no", "yes"]  # the first look at the cuts finds a mismatch, the second does not
        pipeline, _i, _e, videos, work = self._pipeline(planner, inspect_rounds=0)
        asyncio.run(pipeline(script=SCRIPT))
        # cut from shot 2 (Tom) to shot 3 (Mia and Tom): Tom is on both sides, so that cut is compared and shot 3 is redone
        self.assertEqual(len(videos.calls), 5)
        self.assertTrue([d for d in os.listdir(os.path.join(work, "shots", "2")) if d.startswith("_redo_")])
        redo_frame = json.load(open(os.path.join(work, "shots", "2", "first_frame_candidates", "selection.json"), encoding="utf-8"))
        self.assertIn("Continuity with the shot before", redo_frame["candidates"][0]["prompt"])

    def test_a_mismatch_that_cannot_be_redone_is_listed(self):
        pipeline, _i, _e, videos, work = self._pipeline(Planner([scene_shots()], qa_answer="no"))
        asyncio.run(pipeline(script=SCRIPT))
        self.assertEqual(len(videos.calls), 4)  # shot 3 is followed by a continuous take, so it is not redone
        needs = json.load(open(os.path.join(work, "needs_human.json"), encoding="utf-8"))
        self.assertEqual([n["what"] for n in needs], ["cut from shot 2 to shot 3"])

    def test_measured_face_score_fails_a_wrong_face_and_overrules_the_model_on_a_right_one(self):
        class Faces:
            available = True

            def __init__(self, score, size=200):
                self.score, self.size = score, size

            def scores(self, frame, refs):
                return {name: (self.score, self.size) for name in refs}

        pipeline, *_ = self._pipeline()
        pipeline._face_refs = {"Mia": np.ones(4)}
        frame = np.zeros((36, 64, 3), dtype=np.uint8)

        pipeline.face_id = Faces(0.1)
        verdict = Verdict(checks=[])
        self.assertEqual(pipeline._face_checks(verdict, [frame], ["Mia", "Tom"], 0.3), {"judged": {"Mia": 0.1}, "small": {}})
        self.assertFalse(verdict.passed)

        pipeline.face_id = Faces(0.1, size=70)  # a small face in a wide shot scores too noisily: recorded, decides nothing
        verdict = Verdict(checks=[])
        self.assertEqual(pipeline._face_checks(verdict, [frame], ["Mia"], 0.3), {"judged": {}, "small": {"Mia": 0.1}})
        self.assertTrue(verdict.passed)

        pipeline.face_id = Faces(0.8)
        verdict = Verdict(checks=[CheckResult(name="Mia looks like their portrait", passed=False, kind="person")])
        pipeline._face_checks(verdict, [frame], ["Mia"], 0.3)
        self.assertTrue(verdict.passed)

    def test_spoken_line_is_compared_with_the_script(self):
        class Hears:
            def __init__(self, text):
                self.text = text

            async def transcribe(self, path):
                return self.text

        pipeline, *_ = self._pipeline()
        shot = SceneShots.model_validate(scene_shots()).shots[1]
        pipeline.transcriber = Hears("One croissant please")
        verdict = Verdict(checks=[])
        self.assertEqual(asyncio.run(pipeline._speech_check(verdict, "x.mp4", shot))["match"], 1.0)
        self.assertTrue(verdict.passed)
        pipeline.transcriber = Hears("I would like some bread")
        verdict = Verdict(checks=[])
        asyncio.run(pipeline._speech_check(verdict, "x.mp4", shot))
        self.assertFalse(verdict.passed)
        self.assertAlmostEqual(speech_match("Fresh out of the oven.", "fresh out of the oven"), 1.0)
        self.assertLess(speech_match("Fresh out of the oven.", "thank you"), 0.2)

    def test_film_is_cut_together_with_cuts_fades_and_dissolves(self):
        pipeline, *_ = self._pipeline()
        del pipeline.assemble_film  # use the real one
        paths = []
        for i in range(4):
            path = os.path.join(self.tmp.name, f"clip_{i}.mp4")
            _tiny_mp4(path, i, frames=24)
            paths.append(path)
        edl = [{"shot": i, "clip": p, "join": j, "keep": [[0.0, 1.0]]}
               for i, (p, j) in enumerate(zip(paths, ["start", "cut", "fade", "dissolve"]))]
        final = pipeline.assemble_film(edl)
        frames = video_frames(final)
        self.assertTrue(80 <= len(frames) <= 96)  # four seconds minus the half-second dissolve overlap

    def test_plan_checks_made_in_code(self):
        self.assertEqual(script_lines(SCRIPT, ["Mia", "Tom"]), [("Tom", "One croissant, please."), ("Mia", "Fresh out of the oven.")])
        two = "INT. HALL - DAY\nAna opens the door.\n\nINT. OFFICE - LATER\nAna types."
        briefs = [SceneBrief(location="hall", first_words="INT. HALL - DAY Ana opens the door.", summary="", people=["Ana"]),
                  SceneBrief(location="office", first_words="INT. OFFICE - LATER Ana types.", summary="", people=["Ana"])]
        parts, exact = split_script(two, briefs)
        self.assertTrue(exact)
        self.assertTrue(parts[1].startswith("INT. OFFICE"))
        self.assertNotIn("OFFICE", parts[0])

        data = scene_shots()
        data["shots"][2]["setup"] = "B"  # the hand-over filmed in the close-up
        scene = FilmScene(location="bakery", script_text=SCRIPT, **data)
        issues = scene_issues(scene, ["Mia", "Tom"], 3)
        self.assertTrue(any("Shot 3 changes where someone is or what someone holds" in i for i in issues))
        self.assertEqual(scene_issues(FilmScene(location="bakery", script_text=SCRIPT, **scene_shots()), ["Mia", "Tom"], 3), [])

    def test_clip_length_is_set_per_shot(self):
        workflow = {"6": {"inputs": {"text": ""}}, "196": {"inputs": {"Xi": 10, "Xf": 10}}, "78": {"inputs": {"image": ""}}}
        gen = VideoGeneratorComfyUI(base_url="http://127.0.0.1:1", workflow=copy.deepcopy(workflow),
                                    nodes={"prompt": "6.text", "first_frame": "78.image", "duration": ["196.Xi", "196.Xf"]},
                                    overrides={"always": {"196.Xi": 6, "196.Xf": 6}})
        seen = []

        async def fake_run(wf, uploads, exts):
            seen.append(wf)
            return b"x", "mp4"

        gen._run = fake_run
        asyncio.run(gen.generate_single_video("a", ["frame.png"], duration=3))
        asyncio.run(gen.generate_single_video("a", ["frame.png"]))
        self.assertEqual((seen[0]["196"]["inputs"]["Xi"], seen[0]["196"]["inputs"]["Xf"]), (3, 3))
        self.assertEqual(seen[1]["196"]["inputs"]["Xi"], 6)


if __name__ == "__main__":
    unittest.main()
