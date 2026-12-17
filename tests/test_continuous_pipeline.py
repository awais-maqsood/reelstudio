import asyncio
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
from pipelines.continuous_pipeline import (
    CheckResult, ContinuousPipeline, QualityStop, StoryPlan, Verdict, colour_shift, contact_sheets, match_colour, still_runs, video_frames, _pil_to_bgr,
)

PLAN = {
    "style": "Realistic",
    "characters": [{"name": "Mia", "appearance": "28, black hair.", "wardrobe": "red apron over a white shirt"},
                   {"name": "Tom", "appearance": "35, brown hair.", "wardrobe": "grey coat, blue scarf"}],
    "scenes": [{
        "location": "A small bakery.", "master_shot": "Wide static shot with the counter and the door.",
        "opening_frame": "Mia stands behind the counter.", "present_at_start": ["Mia"],
        "opening_checks": [{"question": "Is Mia behind the counter?", "expected": True}],
        "beats": [
            {"action": "Static camera. Mia sets a tray on the counter.", "end_state": "The tray is on the counter.",
             "present_after": ["Mia"], "checks": [{"question": "Is the tray on the counter?", "expected": True}], "lines": [], "sound": "clink"},
            {"action": "Static camera. Tom enters through the door.", "end_state": "Tom stands at the counter.",
             "present_after": ["Mia", "Tom"], "checks": [{"question": "Is Tom at the counter?", "expected": True}],
             "lines": [{"speaker": "Tom", "text": "One croissant, please.", "manner": "smiling"}], "sound": ""},
        ],
    }],
}


def _textured(seed, size=(160, 90)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def _tiny_mp4(path, seed, frames=6):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (64, 36))
    rng = np.random.default_rng(seed)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (36, 64, 3), dtype=np.uint8))
    writer.release()


class FakeImages:
    def __init__(self, name):
        self.name, self.calls = name, []

    async def generate_single_image(self, prompt, reference_image_paths=None, size=None, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths or []), "size": size})
        return ImageOutput(fmt="pil", ext="png", data=_textured(len(self.calls) + (100 if self.name == "edit" else 0)))


class FakeVideos:
    def __init__(self, tmp):
        self.calls, self.tmp = [], tmp

    async def generate_single_video(self, prompt, reference_image_paths=None, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths or [])})
        path = os.path.join(self.tmp, f"gen_{len(self.calls)}.mp4")
        _tiny_mp4(path, len(self.calls))
        with open(path, "rb") as f:
            return VideoOutput(fmt="bytes", ext="mp4", data=f.read())


def _planner():
    def reply(messages):
        system = messages[0].content
        if "You turn film-plan text into a precise state" in system:
            return AIMessage(content=json.dumps({"entries": []}))
        if "You check one beat of a film plan" in system:
            return AIMessage(content=json.dumps({"answer": "no", "reason": ""}))
        if "You review yes/no questions" in system:
            return AIMessage(content=json.dumps({"sets": []}))
        if "outfit_items" in messages[0].content and "film director" not in messages[0].content:
            return AIMessage(content=json.dumps({"characters": [
                {"name": "Mia", "gender": "woman", "look": "the young woman with black hair", "outfit_items": ["red apron", "white shirt"]},
                {"name": "Tom", "gender": "man", "look": "the man with brown hair", "outfit_items": ["grey coat", "blue scarf"]}]}))
        return AIMessage(content=json.dumps(PLAN))
    return RunnableLambda(reply)


def _ok():
    return Verdict(checks=[CheckResult(name="fine", passed=True)])


def _bad(detail):
    return Verdict(checks=[CheckResult(name="wrong", passed=False, detail=detail)])


class ContinuousPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _pipeline(self, picture_verdicts=None, clip_verdicts=None, **options):
        images, edits, videos = FakeImages("image"), FakeImages("edit"), FakeVideos(self.tmp.name)
        work = os.path.join(self.tmp.name, "run")
        pipeline = ContinuousPipeline(_planner(), images, videos, work, edit_generator=edits, progress=lambda m: None, **options)
        pictures = list(picture_verdicts or [])
        clips = list(clip_verdicts or [])

        async def check_picture(*args, **kwargs):
            return pictures.pop(0) if pictures else _ok()

        async def check_clip(*args, **kwargs):
            return (clips.pop(0) if clips else _ok()), {"longest_still_seconds": 0.0}

        pipeline.check_picture = check_picture
        pipeline.check_clip = check_clip
        pipeline.assemble = lambda clip_paths, chained: json.dumps({"clips": clip_paths, "chained": chained})
        return pipeline, images, edits, videos, work

    def test_each_shot_starts_from_the_previous_clips_last_frame(self):
        pipeline, images, edits, videos, work = self._pipeline()
        result = json.loads(asyncio.run(pipeline(script="x")))
        self.assertEqual(result["chained"], [False, True])
        last_of_clip_0 = video_frames(os.path.join(work, "shots", "0", "video.mp4"))[-1]
        start_of_shot_1 = cv2.imread(os.path.join(work, "shots", "1", "first_frame.png"))
        self.assertLess(float(np.abs(last_of_clip_0.astype(int) - start_of_shot_1.astype(int)).mean()), 1.0)
        self.assertEqual(videos.calls[1]["refs"], [os.path.join(work, "shots", "1", "first_frame.png"),
                                                   os.path.join(work, "shots", "1", "last_frame.png")])
        # end frames come from the edit model, starting from the shot's own start frame
        self.assertEqual(len(edits.calls), 2)
        self.assertEqual(edits.calls[1]["refs"][0], os.path.join(work, "shots", "1", "first_frame.png"))
        self.assertTrue(edits.calls[1]["prompt"].startswith("Picture 1 is a frame from a film."))
        self.assertIn("[Speaker] Tom (smiling): One croissant, please.", videos.calls[1]["prompt"])

    def test_failed_checks_are_sent_back_as_instructions(self):
        # 2 portraits pass, the opening frame fails once then passes
        pipeline, images, *_rest = self._pipeline([_ok(), _ok(), _bad("the tray must lie on the counter"), _ok()])
        asyncio.run(pipeline(script="x"))
        opening = [c for c in images.calls if "One sharp frame of a film" in c["prompt"]]
        self.assertEqual(len(opening), 2)
        self.assertIn("Must fix from the previous try: the tray must lie on the counter", opening[1]["prompt"])

    def test_run_stops_instead_of_building_on_a_failed_picture(self):
        many = Verdict(checks=[CheckResult(name=f"x{i}", passed=False) for i in range(3)])
        pipeline, _images, _edits, videos, work = self._pipeline([_ok(), _ok(), many, _bad("Mia wears Tom's coat"), many], image_attempts=3)
        with self.assertRaises(QualityStop) as stop:
            asyncio.run(pipeline(script="x"))
        self.assertIn("Mia wears Tom's coat", stop.exception.failures)
        self.assertEqual(videos.calls, [])  # nothing was rendered from the failed frame
        self.assertFalse(os.path.exists(os.path.join(work, "shots", "0", "first_frame.png")))
        stopped = json.load(open(os.path.join(work, "stopped.json"), encoding="utf-8"))
        self.assertEqual(stopped["what"], "shot 1 opening frame")
        self.assertTrue(os.path.isdir(stopped["attempts_kept_in"]))

    def test_attempt_with_fewest_failures_is_kept_when_allowed(self):
        many = Verdict(checks=[CheckResult(name=f"x{i}", passed=False) for i in range(3)])
        pipeline, _images, _edits, _videos, work = self._pipeline([_ok(), _ok(), many, _bad("one"), many], image_attempts=3, allow_imperfect=True)
        asyncio.run(pipeline(script="x"))
        record = json.load(open(os.path.join(work, "shots", "0", "first_frame_candidates", "selection.json"), encoding="utf-8"))
        self.assertEqual(record["selected_index"], 1)
        self.assertFalse(record["accepted"])

    def test_portraits_only_for_people_who_arrive(self):
        pipeline, _images, edits, _videos, work = self._pipeline()
        asyncio.run(pipeline(script="x"))
        tom = os.path.join(work, "character_portraits", "1_Tom", "front.png")
        mia = os.path.join(work, "character_portraits", "0_Mia", "front.png")
        # shot 1: only Mia, who is already in the picture -> no portrait; shot 2: Tom arrives -> only Tom's portrait
        self.assertEqual(edits.calls[0]["refs"][1:], [])
        self.assertEqual(edits.calls[1]["refs"][1:], [tom])
        self.assertNotIn(mia, edits.calls[1]["refs"])
        self.assertIn("must NOT wear grey coat, blue scarf", edits.calls[1]["prompt"])

    def test_names_are_replaced_by_looks_for_the_checker(self):
        pipeline, *_ = self._pipeline()
        plan = StoryPlan.model_validate(PLAN)
        asyncio.run(pipeline._complete_characters(plan))
        text = pipeline._unname(plan, "Is Mia holding Tom's bag?")
        self.assertNotIn("Mia", text)
        self.assertNotIn("Tom", text)

    def test_rejected_clip_is_rendered_again(self):
        pipeline, _i, _e, videos, _w = self._pipeline(clip_verdicts=[_bad("the picture freezes for 3.0 seconds"), _ok()])
        asyncio.run(pipeline(script="x"))
        self.assertEqual(len(videos.calls), 3)  # shot 1 twice, shot 2 once
        self.assertIn("Important: the picture freezes for 3.0 seconds", videos.calls[1]["prompt"])

    def test_rerun_reuses_finished_files(self):
        pipeline, images, edits, videos, work = self._pipeline()
        asyncio.run(pipeline(script="x"))
        again, images2, edits2, videos2, _ = self._pipeline()
        again.working_dir = work
        asyncio.run(again(script="x"))
        self.assertEqual((len(images2.calls), len(edits2.calls), len(videos2.calls)), (0, 0, 0))

    def test_colour_matching_removes_drift(self):
        ref = Image.new("RGB", (64, 36), (200, 120, 60))
        warm = Image.new("RGB", (64, 36), (240, 150, 40))
        self.assertGreater(colour_shift(_pil_to_bgr(ref), _pil_to_bgr(warm)), 5)
        self.assertLess(colour_shift(_pil_to_bgr(ref), _pil_to_bgr(match_colour(warm, ref))), 1.5)

    def test_frozen_stretch_is_found_and_trimmed(self):
        rng = np.random.default_rng(0)
        moving = [rng.integers(0, 255, (36, 64, 3), dtype=np.uint8) for _ in range(30)]
        still = [moving[-1].copy() for _ in range(48)]
        frames = moving + still + [rng.integers(0, 255, (36, 64, 3), dtype=np.uint8) for _ in range(30)]
        runs = still_runs(frames)
        self.assertEqual(len(runs), 1)
        pipeline, *_ = self._pipeline()
        kept = pipeline._keep_ranges(frames, 24.0)
        total = sum(e - s for s, e in kept)
        self.assertLess(total, len(frames) / 24.0 - 1.5)  # about two seconds of frozen picture removed

    def test_contact_sheets_number_frames_in_order(self):
        frames = [np.full((36, 64, 3), i * 10, np.uint8) for i in range(20)]
        sheets = contact_sheets(frames, count=8, tile_width=64)
        self.assertEqual(len(sheets), 2)
        self.assertEqual(sheets[0].size, (128, 72))


if __name__ == "__main__":
    unittest.main()


class RunLockTests(unittest.TestCase):
    def test_second_run_in_the_same_folder_is_refused(self):
        import subprocess
        import sys
        from pipelines.continuous_pipeline import RunLock

        with tempfile.TemporaryDirectory() as folder:
            other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                with open(os.path.join(folder, "run.lock"), "w") as f:
                    f.write(str(other.pid))
                with self.assertRaises(RuntimeError):
                    with RunLock(folder):
                        pass
            finally:
                other.kill()
                other.wait()
            # the other run has ended: its stale lock no longer blocks
            with RunLock(folder):
                self.assertTrue(os.path.exists(os.path.join(folder, "run.lock")))
            self.assertFalse(os.path.exists(os.path.join(folder, "run.lock")))


class GhostingTests(unittest.TestCase):
    def _scene(self):
        rng = np.random.default_rng(1)
        return rng.integers(60, 200, (135, 240, 3), dtype=np.uint8)

    def test_cross_fade_is_detected(self):
        from pipelines.continuous_pipeline import ghosting
        bg = self._scene()
        a, b = bg.copy(), bg.copy()
        a[30:110, 30:70] = 250   # person on the left
        b[30:110, 170:210] = 10  # person on the right
        frames = [(a * (1 - w) + b * w).astype(np.uint8) for w in np.linspace(0, 1, 40)]
        score, _ = ghosting(frames)
        self.assertGreater(score, 0.88)

    def test_real_movement_is_not_a_cross_fade(self):
        from pipelines.continuous_pipeline import ghosting
        bg = self._scene()
        frames = []
        for x in np.linspace(30, 170, 40).astype(int):
            f = bg.copy()
            f[30:110, x:x + 40] = 250  # the same person walking across
            frames.append(f)
        score, _ = ghosting(frames)
        self.assertLess(score, 0.5)
