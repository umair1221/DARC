#!/usr/bin/env python3
r"""One-sample test of DARC on SANA-WM.

Generates one short image-to-video clip from the demo image, prompt and camera path that ship with SANA-WM, either
with DARC or with the full model, through the official inference script. It prints how long the 60 Stage-1 steps took,
which is the part DARC accelerates, and after the second run the speed-up against the first. The refiner and the
decoder run unchanged and are not timed. Run it from the root of an NVlabs/Sana checkout set up as described in
Models/SANA-WM/README.md::

    python <DARC>/demo/sana_wm_one_sample.py              # with DARC
    python <DARC>/demo/sana_wm_one_sample.py --no_darc    # without DARC

The videos are written to outputs/darc_demo/darc and outputs/darc_demo/full. Other arguments of the official
inference_sana_wm.py, such as local weight paths, are passed through.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from darc.integrations import sana_wm

OFFICIAL_SCRIPT = Path("inference_video_scripts/wm/inference_sana_wm.py")
SAMPLE = "asset/sana_wm/demo_0"


def official_option(arguments: list[str], name: str, default: str) -> str:
    """Value of an option of the official script as given on the command line, or its official default."""
    for index, argument in enumerate(arguments):
        if argument == name and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return default


class Stage1Timer:
    """Records when the first Stage-1 transformer step starts and the last one ends, predicted steps included."""

    def __init__(self) -> None:
        self.first: float | None = None
        self.last: float | None = None

    def install(self) -> None:
        from diffusion.model.nets.sana_multi_scale_video_camctrl import SanaMSVideoCamCtrl

        forward = SanaMSVideoCamCtrl.forward

        def timed_forward(model, *args, **kwargs):
            if self.first is None:
                torch.cuda.synchronize()
                self.first = time.perf_counter()
            output = forward(model, *args, **kwargs)
            torch.cuda.synchronize()
            self.last = time.perf_counter()
            return output

        SanaMSVideoCamCtrl.forward = timed_forward


def main() -> None:
    parser = argparse.ArgumentParser(description="One-sample test of DARC on SANA-WM.")
    parser.add_argument("--no_darc", action="store_true", help="Run the full model instead of DARC.")
    parser.add_argument("--darc_eps", type=float, default=0.1,
                        help="Exposure budget epsilon. Larger means fewer model calls (default: 0.1).")
    parser.add_argument("--num_frames", type=int, default=81, help="Frames to generate (default: 81, 5 s at 16 fps).")
    parser.add_argument("--out", type=Path, default=Path("outputs/darc_demo"), help="Output folder.")
    args, official = parser.parse_known_args()

    if not OFFICIAL_SCRIPT.is_file():
        raise SystemExit("Run this script from the root of an NVlabs/Sana checkout.")
    sys.path.insert(0, os.getcwd())

    mode = "full" if args.no_darc else "darc"
    out = args.out / mode
    if not args.no_darc:
        steps = int(official_option(official, "--step", "60"))
        cfg_scale = float(official_option(official, "--cfg_scale", "5.0"))
        sana_wm.install(sana_wm.config(steps, args.darc_eps, cfg_scale=cfg_scale))
    timer = Stage1Timer()
    timer.install()

    from inference_video_scripts.wm.inference_sana_wm import main as sana_main

    sys.argv = [sys.argv[0], "--image", f"{SAMPLE}.png", "--prompt", f"{SAMPLE}.txt",
                "--camera", f"{SAMPLE}_pose.npy", "--intrinsics", f"{SAMPLE}_intrinsics.npy",
                "--num_frames", str(args.num_frames), "--output_dir", str(out), *official]
    sana_main()
    if timer.first is None:
        raise SystemExit("The Stage-1 transformer was never called.")

    result = {"mode": mode, "num_frames": args.num_frames, "stage1_seconds": round(timer.last - timer.first, 3)}
    if args.no_darc:
        print(f"[demo] full model: Stage-1 sampling {result['stage1_seconds']:.1f} s", flush=True)
    else:
        report = sana_wm.report()
        result.update(darc_eps=args.darc_eps, model_calls=report["model_calls"], steps=report["steps"],
                      schedule=report["schedule"])
        print(f"[demo] DARC: {report['model_calls']}/{report['steps']} Stage-1 calls, "
              f"Stage-1 sampling {result['stage1_seconds']:.1f} s", flush=True)
        print(f"[demo] schedule {report['schedule']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(result, indent=1))

    other_path = args.out / ("darc" if args.no_darc else "full") / "timing.json"
    if other_path.is_file():
        other = json.loads(other_path.read_text())
        darc, full = (other, result) if args.no_darc else (result, other)
        if darc["num_frames"] == full["num_frames"] and darc["stage1_seconds"] > 0:
            print(f"[demo] Stage-1 speed-up with DARC: {full['stage1_seconds'] / darc['stage1_seconds']:.2f}x",
                  flush=True)


if __name__ == "__main__":
    main()
