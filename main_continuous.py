r"""Make one continuous, checked video from any script.

Usage:
    .venv\Scripts\python.exe main_continuous.py                         (the example script below)
    .venv\Scripts\python.exe main_continuous.py --script my_story.txt   (any script in a text file)

Options:
    --name NAME           folder name for this story under .working_dir (default: from the script file name)
    --style TEXT          visual style (default: realistic film)
    --requirement TEXT    extra wishes, e.g. "about 20 seconds"
    --config PATH         config file (default: configs/script2video_comfyui.local.yaml)

Start the tunnel first:  .venv\Scripts\python.exe tunnel_keeper.py
Re-running the same command continues from the files already made.
"""
import argparse
import asyncio
import os
import re
import sys

os.environ.setdefault("PYTHONUTF8", "1")

from pipelines.continuous_pipeline import ContinuousPipeline, QualityStop

QUALITY_STOP_EXIT = 3  # run_continuous.sh does not restart after this


def keep_awake() -> None:
    """Stop Windows from sleeping while the run is going (released automatically when the process ends)."""
    if os.name == "nt":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

EXAMPLE_SCRIPT = """
INT. SMALL BAKERY - EARLY MORNING
Warm light fills a small neighbourhood bakery. Shelves of fresh bread line the wall behind a wooden counter.
Mia (28, female, shoulder-length black hair, red apron over a white shirt) slides a tray of golden croissants out of the oven and sets it on the counter.
Tom (35, male, short brown hair, grey wool coat, blue scarf) pushes the door open; the bell above it rings. He shakes rain off his coat and walks to the counter.
Tom: (smiling) Smells amazing. One croissant, please.
Mia: (handing him a paper bag) Fresh out of the oven.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", help="text file containing the script")
    parser.add_argument("--name", help="folder name for this story")
    parser.add_argument("--style", default="Realistic film still, natural cinematic light")
    parser.add_argument("--requirement", default="Keep each location in one continuous take.")
    parser.add_argument("--config", default="configs/script2video_comfyui.local.yaml")
    args = parser.parse_args()

    if args.script:
        with open(args.script, "r", encoding="utf-8") as f:
            script = f.read()
        default_name = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(args.script))[0])
    else:
        script = EXAMPLE_SCRIPT
        default_name = None
    working_dir = os.path.join(".working_dir", args.name or default_name) if (args.name or default_name) else None

    keep_awake()
    pipeline = ContinuousPipeline.init_from_config(args.config, working_dir=working_dir)
    print(f"Working folder: {pipeline.working_dir}", flush=True)
    try:
        asyncio.run(pipeline(script=script, user_requirement=args.requirement, style=args.style))
    except QualityStop as stop:
        print(f"STOPPED: {stop}", flush=True)
        sys.exit(QUALITY_STOP_EXIT)


if __name__ == "__main__":
    main()
