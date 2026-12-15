#!/usr/bin/env python3
r"""MiniWorld with DARC.

Generates videos with MiniWorld's streaming diffusion-forcing sampler while DARC decides, at every outer step,
whether the in-flight window calls the model. Needs a MiniWorld checkout at commit e484206 with
``miniworld_darc.patch`` applied (the patch adds an opt-in ``darc`` argument and leaves the default path unchanged).

Arguments before ``--`` belong to this script, the rest are MiniWorld's own ``miniworld.sample`` arguments. Run from
the root of the MiniWorld checkout::

    python <DARC>/Models/MiniWorld/sample_darc.py --darc_eps 0.2 --start 0 --end 4 --out outputs/droid_darc -- \
        --dataset droid --checkpoint checkpoints/miniworld/droid.pt --total_len 64 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from darc.integrations.window import WindowDarc


def to_uint8(video: torch.Tensor) -> np.ndarray:
    """Frames (T, H, W, C) in [-1, 1] as uint8."""
    return ((video.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()


def parse_arguments() -> tuple[argparse.Namespace, list[str]]:
    """This script's options and the arguments that go to ``miniworld.sample``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--darc_eps", type=float, default=0.2,
                        help="Exposure budget epsilon. Larger means fewer model calls (default: 0.2).")
    parser.add_argument("--darc_span", type=int, default=10, help="Span cap m (default: 10).")
    parser.add_argument("--no_darc", action="store_true", help="Run the unaccelerated sampler.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder.")
    parser.add_argument("--start", type=int, default=0, help="First dataset index to generate.")
    parser.add_argument("--end", type=int, default=None, help="One past the last dataset index (default: all).")
    parser.add_argument("--seed", type=int, default=20260923,
                        help="Noise seed. Sample i uses seed + i (default: the seed of our runs).")
    arguments = sys.argv[1:]
    split = arguments.index("--") if "--" in arguments else len(arguments)
    options = parser.parse_args(arguments[:split])
    miniworld_arguments = arguments[split + 1:]
    if not miniworld_arguments:
        parser.error("pass MiniWorld's own sample arguments after --")
    return options, miniworld_arguments


def main() -> None:
    options, miniworld_arguments = parse_arguments()

    from miniworld import sample as miniworld_sample
    from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
    from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, vae_encode

    sys.argv = ["miniworld.sample", *miniworld_arguments]
    args = miniworld_sample.parse_args()
    device, dtype = torch.device("cuda"), torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = False

    dataset = miniworld_sample.build_dataset(args)
    miniworld_sample.resolve_conditioning(args, dataset)
    vae = load_wan22_vae(args)
    weights, meta = miniworld_sample.read_checkpoint(args.checkpoint)
    args.latent_frames = miniworld_sample.resolve_latent_frames(weights, meta, args)
    args.wm_model = miniworld_sample.resolve_wm_model(meta, args)
    denoiser = miniworld_sample.build_denoiser(args).to(device).eval()
    miniworld_sample.load_weights(weights, denoiser)
    del weights
    if int(meta.get("trained_num_frames", 0)) > 0:
        denoiser.trained_num_frames = int(meta["trained_num_frames"])

    options.out.mkdir(parents=True, exist_ok=True)
    end = len(dataset) if options.end is None else min(options.end, len(dataset))
    for index in range(options.start, end):
        batch = dataset[index]
        videos = batch["videos"].unsqueeze(0).to(device)
        poses, actions = batch.get("poses"), batch.get("actions")
        poses = poses.unsqueeze(0).to(device) if poses is not None else None
        actions = actions.unsqueeze(0).to(device) if actions is not None else None
        darc = None
        if not options.no_darc:
            darc = WindowDarc(error_budget=options.darc_eps, max_transport_span=options.darc_span)
            darc.begin_sample(str(index))
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            latents = vae_encode(vae, rearrange(videos, "b t h w c -> b c t h w").contiguous())
            _, channels, frames, height, width = latents.shape
            cond_seq = build_cond_seq_for_batch(
                cfg=ConditioningConfig(args.use_pose_cond, args.use_action_cond, args.pose_enc_freq),
                poses=poses, actions=actions, t_latent=frames, h_lat=height, w_lat=width)
            generator = torch.Generator(device=device).manual_seed(options.seed + index)
            noise = torch.randn((1, channels, frames, height, width), generator=generator, device=device,
                                dtype=torch.float32).to(latents.dtype)
            _, prediction = denoiser.generate_eval_latents_streaming(
                latents, cond_seq, total_len=args.total_len, history_len=args.history_len,
                max_cache_chunks=args.stream_max_cache_chunks, inflight_chunks=args.stream_inflight_chunks,
                sink_frames=args.stream_sink_size, stream_decoder=StreamingVAEDecoder(vae), noise=noise,
                darc=darc)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        frames_uint8 = to_uint8(prediction[0].permute(1, 2, 3, 0))
        stem = options.out / f"{index:04d}"
        miniworld_sample.write_video(os.fspath(stem.with_suffix(".mp4")), torch.from_numpy(frames_uint8),
                                     fps=args.save_fps)
        np.save(stem.with_suffix(".npy"), frames_uint8)
        report = darc.end_sample() if darc is not None else {"method": "unaccelerated"}
        stem.with_suffix(".json").write_text(json.dumps({**report, "seconds": seconds}, indent=1))
        calls = f"{report['model_calls']}/{report['steps']} window calls" if darc is not None else "every step calls"
        print(f"[darc] sample {index}: {calls}, {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
