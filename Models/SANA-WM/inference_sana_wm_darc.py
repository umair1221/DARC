#!/usr/bin/env python3
r"""SANA-WM with DARC.

Runs the official SANA-WM inference script unchanged, with DARC installed on the Stage-1 transformer. Every argument
that is not a DARC option is passed through to ``inference_video_scripts/wm/inference_sana_wm.py``.

Run from the root of an NVlabs/Sana checkout, with the DARC repository installed::

    python <DARC>/Models/SANA-WM/inference_sana_wm_darc.py \
        --darc_eps 0.075 \
        --image asset/sana_wm/demo_0.png --prompt asset/sana_wm/demo_0.txt \
        --camera asset/sana_wm/demo_0_pose.npy --intrinsics asset/sana_wm/demo_0_intrinsics.npy \
        --num_frames 961 --output_dir results/sana_wm_darc
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from darc.integrations import sana_wm

OFFICIAL_SCRIPT = Path("inference_video_scripts/wm/inference_sana_wm.py")


def official_option(arguments: list[str], name: str, default: str) -> str:
    """Value of an option of the official script as given on the command line, or its official default."""
    for index, argument in enumerate(arguments):
        if argument == name and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return default


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, description="DARC options")
    parser.add_argument("--darc_eps", type=float, default=0.075,
                        help="Exposure budget epsilon. Larger means fewer model calls (default: 0.075).")
    parser.add_argument("--darc_span", type=int, default=10, help="Span cap m (default: 10).")
    parser.add_argument("--darc_report", type=Path, default=None, help="Write DARC's step-by-step report here.")
    parser.add_argument("--no_darc", action="store_true", help="Run the unaccelerated model through the same path.")
    options, official = parser.parse_known_args()

    if not OFFICIAL_SCRIPT.is_file():
        raise SystemExit("Run this script from the root of an NVlabs/Sana checkout.")
    if "-h" in official or "--help" in official:
        parser.print_help()
        print("\nAll other arguments are those of the official inference_sana_wm.py:\n")
    sys.path.insert(0, os.getcwd())

    # DARC needs the two sampler settings that shape its decisions: the step count and the CFG scale.
    steps = int(official_option(official, "--step", "60"))
    cfg_scale = float(official_option(official, "--cfg_scale", "5.0"))
    if not options.no_darc:
        sana_wm.install(sana_wm.config(steps, options.darc_eps, cfg_scale=cfg_scale,
                                       max_transport_span=options.darc_span))

    from inference_video_scripts.wm.inference_sana_wm import main as sana_main

    sys.argv = [sys.argv[0], *official]
    start = time.perf_counter()
    sana_main()
    seconds = time.perf_counter() - start
    if options.no_darc:
        print(f"[darc] unaccelerated run finished in {seconds:.1f} s", flush=True)
        return
    report = sana_wm.report()
    print(f"[darc] {report['model_calls']}/{report['steps']} model calls "
          f"({100 * report['call_ratio']:.0f}%), schedule {report['schedule']}, {seconds:.1f} s end to end", flush=True)
    if options.darc_report is not None:
        options.darc_report.parent.mkdir(parents=True, exist_ok=True)
        options.darc_report.write_text(json.dumps({**report, "end_to_end_seconds": seconds}, indent=1))


if __name__ == "__main__":
    main()
