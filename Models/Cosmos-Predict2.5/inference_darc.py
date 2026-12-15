#!/usr/bin/env python3
r"""Cosmos-Predict2.5 with DARC.

Same command line as the official ``examples/inference.py``, plus the DARC options below. The model is loaded once,
DARC is installed on its guided velocity function, and the samples run one at a time so that each gets its own DARC
report.

Run from the root of an nvidia-cosmos/cosmos-predict2.5 checkout, with the DARC repository installed::

    python <DARC>/Models/Cosmos-Predict2.5/inference_darc.py --darc-eps 0.25 \
        -i assets/base/robot_pouring.json -o outputs/darc --model 2B/post-trained
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

from darc.integrations import cosmos as cosmos_darc

OFFICIAL_SCRIPT = Path("examples/inference.py")


def parse_darc_options() -> argparse.Namespace:
    """Take the DARC options off the command line and leave the official arguments in ``sys.argv``."""
    parser = argparse.ArgumentParser(add_help=False, usage=argparse.SUPPRESS, description="DARC options")
    parser.add_argument("--darc-eps", type=float, default=0.25,
                        help="Exposure budget epsilon. Larger means fewer model calls (default: 0.25).")
    parser.add_argument("--darc-span", type=int, default=10, help="Span cap m (default: 10).")
    parser.add_argument("--darc-report", type=Path, default=None,
                        help="Append one JSON line per sample to this file.")
    parser.add_argument("--no-darc", action="store_true", help="Run the unaccelerated model.")
    options, official = parser.parse_known_args()
    if "-h" in official or "--help" in official:
        parser.print_help()
        print("\nAll other arguments are those of the official examples/inference.py:\n")
    sys.argv = [sys.argv[0], *official]
    return options


def official_arguments_model() -> type:
    """The ``Args`` model of the official ``examples/inference.py``, loaded from the checkout."""
    if not OFFICIAL_SCRIPT.is_file():
        raise SystemExit("Run this script from the root of a cosmos-predict2.5 checkout.")
    spec = importlib.util.spec_from_file_location("cosmos_official_inference", OFFICIAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Args


def main() -> None:
    options = parse_darc_options()
    official_args = official_arguments_model()

    import tyro
    from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir
    from cosmos_predict2.config import InferenceArguments, handle_tyro_exception, is_rank0

    init_environment()
    try:
        args = tyro.cli(official_args, description=__doc__, console_outputs=is_rank0(),
                        config=(tyro.conf.OmitArgPrefixes,))
    except Exception as error:  # the official script routes every parsing error through this handler
        handle_tyro_exception(error)
    samples = InferenceArguments.from_files(args.input_files, overrides=args.overrides)
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)

    from cosmos_predict2.inference import Inference

    inference = Inference(args.setup)
    handle = None
    if not options.no_darc:
        handle = cosmos_darc.install(inference.pipe.model, error_budget=options.darc_eps,
                                     max_transport_span=options.darc_span)
    for sample in samples:
        if handle is not None:
            handle.begin_sample(sample.name)
        start = time.perf_counter()
        inference.generate([sample], output_dir=args.setup.output_dir)
        seconds = time.perf_counter() - start
        if handle is None:
            print(f"[darc] {sample.name}: unaccelerated, {seconds:.1f} s", flush=True)
            continue
        report = handle.end_sample()
        print(f"[darc] {sample.name}: {report['model_calls']}/{report['steps']} guided calls "
              f"({100 * report['call_ratio']:.0f}%), {seconds:.1f} s, schedule {report['schedule']}", flush=True)
        if options.darc_report is not None:
            trajectories = report.pop("trajectory_reports")
            report["forecast_relative_rms"] = [t["forecast_relative_rms"] for t in trajectories]
            options.darc_report.parent.mkdir(parents=True, exist_ok=True)
            with options.darc_report.open("a") as stream:
                stream.write(json.dumps({**report, "seconds": seconds}) + "\n")
    cleanup_environment()


if __name__ == "__main__":
    main()
