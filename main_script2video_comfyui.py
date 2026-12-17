"""Script2Video on your own GPU server (Qwen + Flux 2 Klein + LTX 2.5 via SSH tunnel).

Usage:  python -m uv run python main_script2video_comfyui.py [config_path]
Start the SSH tunnel first (see the comment at the top of the config file).
"""
import asyncio
import os
import sys

import yaml

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "configs/script2video_comfyui.local.yaml"

# Limits for images sent to the chat model come from the config's `llm_images` section:
#   max_side   shrink the copy sent to the model (keeps requests small)
#   max_images most images per request; extra ones are combined into labelled sheets
with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    _llm_images = (yaml.safe_load(_f) or {}).get("llm_images") or {}
os.environ.setdefault("VIMAX_LLM_IMAGE_MAX_SIDE", str(_llm_images.get("max_side", 768)))
if _llm_images.get("max_images"):
    os.environ.setdefault("VIMAX_LLM_MAX_IMAGES", str(_llm_images["max_images"]))
os.environ.setdefault("PYTHONUTF8", "1")

from pipelines.script2video_pipeline import Script2VideoPipeline

# SET YOUR OWN SCRIPT, USER REQUIREMENT, AND STYLE HERE
script = \
"""
INT. SMALL BAKERY - EARLY MORNING
Warm light fills a small neighbourhood bakery. Shelves of fresh bread line the wall behind a wooden counter.
Mia (28, female, shoulder-length black hair, red apron over a white shirt) slides a tray of golden croissants out of the oven and sets it on the counter.
Tom (35, male, short brown hair, grey wool coat, blue scarf) pushes the door open; the bell above it rings. He shakes rain off his coat and walks to the counter.
Tom: (smiling) Smells amazing. One croissant, please.
Mia: (handing him a paper bag) Fresh out of the oven.
"""
user_requirement = \
"""
Calm pacing. One main action per shot, so each shot can be shown in about 6 seconds.
Use about 5 shots. A character must enter the scene in their own shot before they
appear standing inside it. Only include dialogue that is written in the script.
"""
style = "Realistic, warm cinematic light"


async def main():
    pipeline = Script2VideoPipeline.init_from_config(config_path=CONFIG_PATH)
    await pipeline(script=script, user_requirement=user_requirement, style=style)


if __name__ == "__main__":
    asyncio.run(main())
