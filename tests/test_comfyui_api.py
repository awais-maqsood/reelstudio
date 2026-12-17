import asyncio
import io
import json
import socket
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from aiohttp import web
from PIL import Image

from tools.comfyui_api import ComfyUIError, ImageGeneratorComfyUI, VideoGeneratorComfyUI

FLUX_WORKFLOW = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    "27": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]}},
}
LTX_WORKFLOW = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
    "72": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    "78": {"class_type": "LoadImage", "inputs": {"image": "old_first.png"}},
    "79": {"class_type": "LoadImage", "inputs": {"image": "old_last.png"}},
    "90": {"class_type": "ModeSwitch", "inputs": {"mode": 0}},
}


_real_sleep = asyncio.sleep


async def _fast_sleep(_seconds):
    await _real_sleep(0.01)


def _png_bytes(size=(64, 36)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 10, 10)).save(buf, format="PNG")
    return buf.getvalue()


class FakeComfy:
    def __init__(self, output_kind: str, fail: bool = False):
        self.output_kind = output_kind
        self.fail = fail
        self.queued = []
        self.uploads = []
        self.polls = 0
        self.drop_polls = 0

    def app(self):
        app = web.Application()
        app.router.add_post("/upload/image", self.upload)
        app.router.add_post("/prompt", self.prompt)
        app.router.add_get("/history/{pid}", self.history)
        app.router.add_get("/view", self.view)
        return app

    async def upload(self, request):
        data = await request.post()
        self.uploads.append(data["image"].filename)
        return web.json_response({"name": data["image"].filename, "subfolder": "", "type": "input"})

    async def prompt(self, request):
        body = await request.json()
        self.queued.append(body["prompt"])
        return web.json_response({"prompt_id": "p1", "number": 1, "node_errors": {}})

    async def history(self, request):
        self.polls += 1
        if self.polls <= self.drop_polls:
            request.transport.close()  # simulate a dropped tunnel
            return web.Response()
        if self.polls < 2:
            return web.json_response({})
        if self.fail:
            return web.json_response({"p1": {"outputs": {}, "status": {"status_str": "error", "completed": False,
                                     "messages": [["execution_error", {"exception_message": "CUDA OOM"}]]}}})
        if self.output_kind == "image":
            outputs = {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
        else:
            outputs = {"99": {"gifs": [{"filename": "out.mp4", "subfolder": "", "type": "output"}]}}
        return web.json_response({"p1": {"outputs": outputs, "status": {"status_str": "success", "completed": True}}})

    async def view(self, request):
        if request.query["filename"].endswith(".png"):
            return web.Response(body=_png_bytes())
        return web.Response(body=b"FAKE-MP4")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _serve(fake: FakeComfy):
    runner = web.AppRunner(fake.app())
    await runner.setup()
    port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner, f"http://127.0.0.1:{port}"


class ComfyUIAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.frame = Path(self.tmp.name) / "frame.png"
        self.frame.write_bytes(_png_bytes())

    def test_image_fills_prompt_seed_size_and_returns_pil(self):
        async def run():
            fake = FakeComfy("image")
            runner, url = await _serve(fake)
            try:
                gen = ImageGeneratorComfyUI(base_url=url, workflow=FLUX_WORKFLOW, poll_interval_seconds=0.01,
                                            nodes={"prompt": "6.text", "seed": "25.noise_seed",
                                                   "width": "27.width", "height": "27.height"})
                out = await gen.generate_single_image("a red fox", [str(self.frame)], size="1600x900")
                return fake, out
            finally:
                await runner.cleanup()

        fake, out = asyncio.run(run())
        sent = fake.queued[0]
        self.assertEqual(sent["6"]["inputs"]["text"], "a red fox")
        self.assertEqual((sent["27"]["inputs"]["width"], sent["27"]["inputs"]["height"]), (1600, 896))
        self.assertNotEqual(sent["25"]["inputs"]["noise_seed"], 0)
        self.assertEqual(FLUX_WORKFLOW["6"]["inputs"]["text"], "")  # template untouched
        self.assertEqual(fake.uploads, [])  # no reference slots configured
        self.assertEqual(out.fmt, "pil")

    def test_video_uploads_first_frame_and_applies_mode_override(self):
        async def run():
            fake = FakeComfy("video")
            runner, url = await _serve(fake)
            try:
                gen = VideoGeneratorComfyUI(base_url=url, workflow=LTX_WORKFLOW, poll_interval_seconds=0.01,
                                            nodes={"prompt": "6.text", "seed": "72.noise_seed",
                                                   "first_frame": "78.image", "last_frame": "79.image"},
                                            overrides={"image_to_video": {"90.mode": 1},
                                                       "first_last_frame": {"90.mode": 2}})
                one = await gen.generate_single_video("she walks", [str(self.frame)])
                two = await gen.generate_single_video("she turns", [str(self.frame), str(self.frame)])
                return fake, one, two
            finally:
                await runner.cleanup()

        fake, one, two = asyncio.run(run())
        first, second = fake.queued
        self.assertEqual(first["90"]["inputs"]["mode"], 1)
        self.assertTrue(first["78"]["inputs"]["image"].startswith("vimax_"))
        self.assertEqual(first["79"]["inputs"]["image"], "old_last.png")
        self.assertEqual(second["90"]["inputs"]["mode"], 2)
        self.assertTrue(second["79"]["inputs"]["image"].startswith("vimax_"))
        self.assertEqual((one.fmt, one.ext, one.data), ("bytes", "mp4", b"FAKE-MP4"))

    def test_reference_count_selects_override_and_renumbers_prompt(self):
        wf = {
            "40": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
            "10": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "20": {"class_type": "LoadImage", "inputs": {"image": "b.png"}},
            "55": {"class_type": "CFGGuider", "inputs": {"positive": ["23", 0]}},
            "51": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1, "height": 1}},
            "52": {"class_type": "Flux2Scheduler", "inputs": {"width": 1, "height": 1}},
        }

        async def run():
            fake = FakeComfy("image")
            runner, url = await _serve(fake)
            try:
                gen = ImageGeneratorComfyUI(
                    base_url=url, workflow=wf, poll_interval_seconds=0.01, reference_index_offset=1,
                    nodes={"prompt": "40.text", "width": ["51.width", "52.width"], "height": ["51.height", "52.height"],
                           "reference_images": ["10.image", "20.image"]},
                    overrides={"no_reference": {"55.positive": ["40", 0]}, "refs_1": {"55.positive": ["13", 0]}})
                await gen.generate_single_image("Bob should reference Image 0.", [str(self.frame)], size="1024x576")
                await gen.generate_single_image("A portrait, Image 0 unused.")
                await gen.generate_single_image("x", [str(self.frame)] * 3)
                return fake
            finally:
                await runner.cleanup()

        fake = asyncio.run(run())
        one, none, three = fake.queued
        self.assertEqual(one["40"]["inputs"]["text"], "Bob should reference Image 1.")
        self.assertEqual(one["55"]["inputs"]["positive"], ["13", 0])
        self.assertEqual(one["20"]["inputs"]["image"], "b.png")  # unused slot left alone
        self.assertEqual((one["51"]["inputs"]["width"], one["52"]["inputs"]["height"]), (1024, 576))
        self.assertEqual(none["55"]["inputs"]["positive"], ["40", 0])
        self.assertEqual(none["40"]["inputs"]["text"], "A portrait, Image 0 unused.")
        self.assertEqual(three["55"]["inputs"]["positive"], ["23", 0])  # truncated to 2 slots, default wiring
        self.assertTrue(three["20"]["inputs"]["image"].startswith("vimax_"))

    def test_video_variant_uses_its_own_workflow(self):
        flf = {
            "5536": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
            "149": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "5437": {"class_type": "LoadImage", "inputs": {"image": "b.png"}},
            "5628:5543": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
            "196": {"class_type": "mxSlider", "inputs": {"Xi": 10, "Xf": 10}},
        }

        async def run():
            fake = FakeComfy("video")
            runner, url = await _serve(fake)
            try:
                gen = VideoGeneratorComfyUI(
                    base_url=url, workflow=LTX_WORKFLOW, poll_interval_seconds=0.01,
                    nodes={"prompt": "6.text", "first_frame": "78.image"},
                    variants={"first_last_frame": {
                        "workflow": flf,
                        "nodes": {"prompt": "5536.text", "seed": "5628:5543.noise_seed",
                                  "first_frame": "149.image", "last_frame": "5437.image"},
                        "overrides": {"always": {"196.Xi": 6, "196.Xf": 6}}}})
                await gen.generate_single_video("one", [str(self.frame)])
                await gen.generate_single_video("two", [str(self.frame), str(self.frame)])
                return fake
            finally:
                await runner.cleanup()

        fake = asyncio.run(run())
        base, variant = fake.queued
        self.assertIn("78", base)
        self.assertIn("5628:5543", variant)
        self.assertEqual(variant["5536"]["inputs"]["text"], "two")
        self.assertEqual(variant["196"]["inputs"]["Xi"], 6)
        self.assertNotEqual(variant["5628:5543"]["inputs"]["noise_seed"], 0)
        self.assertTrue(variant["5437"]["inputs"]["image"].startswith("vimax_"))

    def test_polling_survives_dropped_connections(self):
        async def run():
            fake = FakeComfy("image")
            fake.drop_polls = 2
            runner, url = await _serve(fake)
            try:
                gen = ImageGeneratorComfyUI(base_url=url, workflow=FLUX_WORKFLOW, poll_interval_seconds=0.01,
                                            nodes={"prompt": "6.text"})
                with unittest.mock.patch("tools.comfyui_api.asyncio.sleep", new=_fast_sleep):
                    return fake, await gen.generate_single_image("x")
            finally:
                await runner.cleanup()

        fake, out = asyncio.run(run())
        self.assertEqual(out.fmt, "pil")
        self.assertEqual(len(fake.queued), 1)  # never queued twice
        self.assertEqual(fake.polls, 3)  # two dropped, third succeeds

    def test_execution_error_is_reported(self):
        async def run():
            fake = FakeComfy("image", fail=True)
            runner, url = await _serve(fake)
            try:
                gen = ImageGeneratorComfyUI(base_url=url, workflow=FLUX_WORKFLOW, poll_interval_seconds=0.01,
                                            nodes={"prompt": "6.text"})
                await gen.generate_single_image("x")
            finally:
                await runner.cleanup()

        with self.assertRaisesRegex(ComfyUIError, "CUDA OOM"):
            asyncio.run(run())

    def test_bad_node_and_ui_format_are_rejected_early(self):
        with self.assertRaisesRegex(ValueError, "not in the workflow"):
            ImageGeneratorComfyUI(base_url="http://x", workflow=FLUX_WORKFLOW, nodes={"prompt": "404.text"})
        with self.assertRaisesRegex(ValueError, "API format"):
            ImageGeneratorComfyUI(base_url="http://x", workflow={"nodes": [], "links": []})


if __name__ == "__main__":
    unittest.main()
