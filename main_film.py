r"""Make a film from any script: story bible -> short shots -> locked assets -> keyframes -> clips -> edit -> final check.

Usage:
    .venv\Scripts\python.exe main_film.py --script scripts\suite\01_dialogue.txt
    .venv\Scripts\python.exe main_film.py --suite scripts\suite          (every script in the folder, then one scorecard for all)
    .venv\Scripts\python.exe main_film.py --get-face-models              (one-time download for the measured face check)

Options:
    --name NAME           folder name for this film under .working_dir (default: from the script file name)
    --style TEXT          visual style (default: realistic film)
    --requirement TEXT    extra wishes, e.g. "about 30 seconds"
    --config PATH         config file (default: configs/script2video_comfyui.local.yaml)
    --retries N           start again this many times if the connection to the server drops (default 4)

Start the tunnel first:  .venv\Scripts\python.exe tunnel_keeper.py
Re-running the same command continues from the files already made.
Each film folder gets scorecard.json (how each stage did) and needs_human.json (what a person should look at).
"""
import argparse
import asyncio
import glob
import json
import os
import re
import sys
import time

os.environ.setdefault("PYTHONUTF8", "1")

from main_continuous import keep_awake
from pipelines.continuous_pipeline import QualityStop
from pipelines.film_pipeline import FilmPipeline

QUALITY_STOP_EXIT = 3


def run_one(script_path: str, name: str, args) -> str:
    with open(script_path, "r", encoding="utf-8") as f:
        script = f.read()
    working_dir = os.path.join(".working_dir", name)
    for attempt in range(1, args.retries + 2):
        pipeline = FilmPipeline.init_from_config(args.config, working_dir=working_dir)
        print(f"Working folder: {pipeline.working_dir}", flush=True)
        try:
            asyncio.run(pipeline(script=script, user_requirement=args.requirement, style=args.style))
            return working_dir
        except QualityStop:
            raise
        except RuntimeError as exc:
            if "Another run" in str(exc):
                raise
            problem = exc
        except Exception as exc:  # usually the tunnel or the server dropping; the files made so far are kept
            problem = exc
        if attempt > args.retries:
            raise problem
        print(f"Interrupted ({type(problem).__name__}: {str(problem)[:200]}). Starting again in 30 s (try {attempt + 1}).", flush=True)
        time.sleep(30)
    return working_dir


def suite_report(folders: list, out_path: str) -> str:
    """One table for all scripts: this is what to compare before and after a change."""
    rows, stages = [], ["character sheets", "location plates", "keyframes", "end keyframes", "clips"]
    lines = ["# Scorecard for the script suite", "",
             "First-try pass rate per stage (passed first time / made), and how many items need a person.", "",
             "| script | shots | " + " | ".join(stages) + " | spoken lines | needs a person |",
             "|---|---|" + "---|" * (len(stages) + 2)]
    totals = {s: [0, 0] for s in stages}
    for folder in folders:
        card_path = os.path.join(folder, "scorecard.json")
        if not os.path.exists(card_path):
            lines.append(f"| {os.path.basename(folder)} | not finished |" + " |" * (len(stages) + 2))
            continue
        with open(card_path, encoding="utf-8") as f:
            card = json.load(f)
        cells = []
        for s in stages:
            st = card["stages"].get(s)
            cells.append(f"{st['passed_first_try']}/{st['made']}" if st else "-")
            if st:
                totals[s][0] += st["passed_first_try"]
                totals[s][1] += st["made"]
        sp = card.get("spoken_lines")
        lines.append(f"| {os.path.basename(folder)} | {card['shots']} | " + " | ".join(cells)
                     + f" | {str(sp['matched']) + '/' + str(sp['lines']) if sp else '-'} | {card['needs_human']} |")
        rows.append(card)
    lines.append("| **all** | " + str(sum(c["shots"] for c in rows)) + " | "
                 + " | ".join(f"{a}/{b}" if b else "-" for a, b in totals.values()) + " | | " + str(sum(c["needs_human"] for c in rows)) + " |")
    failed = {}
    for card in rows:
        for name, count in card["failed_checks"].items():
            failed[name] = failed.get(name, 0) + count
    if failed:
        lines += ["", "## Checks that failed most, over all scripts", ""]
        lines += [f"- {name}: {count}" for name, count in sorted(failed.items(), key=lambda kv: -kv[1])[:15]]
    text = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", help="text file containing the script")
    parser.add_argument("--suite", help="folder of scripts to run one after another")
    parser.add_argument("--name", help="folder name for this film (with --suite: a prefix for every film)")
    parser.add_argument("--style", default="Realistic film still, natural cinematic light")
    parser.add_argument("--requirement", default="")
    parser.add_argument("--config", default="configs/script2video_comfyui.local.yaml")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--get-face-models", action="store_true", help="download the two face-check model files (about 39 MB) and exit")
    args = parser.parse_args()

    if args.get_face_models:
        from tools.face_id import download_models

        download_models("models/face")
        return
    if not args.script and not args.suite:
        parser.error("give --script FILE or --suite FOLDER")

    keep_awake()
    try:
        if args.suite:
            prefix = args.name or "suite"
            folders = []
            for path in sorted(glob.glob(os.path.join(args.suite, "*.txt"))):
                name = f"{prefix}_{re.sub(r'[^A-Za-z0-9_-]+', '_', os.path.splitext(os.path.basename(path))[0])}"
                print(f"\n=== {os.path.basename(path)} ===", flush=True)
                try:
                    folders.append(run_one(path, name, args))
                except QualityStop as stop:
                    print(f"STOPPED: {stop}", flush=True)
                    folders.append(os.path.join(".working_dir", name))
            out = os.path.join(".working_dir", f"{prefix}_scorecard.md")
            print("\n" + suite_report(folders, out))
            print(f"Saved: {out}")
        else:
            name = args.name or re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(args.script))[0])
            run_one(args.script, name, args)
    except QualityStop as stop:
        print(f"STOPPED: {stop}", flush=True)
        sys.exit(QUALITY_STOP_EXIT)


if __name__ == "__main__":
    main()
