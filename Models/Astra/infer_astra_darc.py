#!/usr/bin/env python3
r"""Astra with DARC on Sekai clips.

Astra (https://github.com/EternalEvan/Astra) generates a clip as consecutive windows of new latent frames on top of a
FramePack context. Every window is its own 50-step flow-matching trajectory, so DARC starts afresh per window. The
first and last step of each window always call the model. Astra's Sekai path runs without CFG.

Inputs are the encoded clips written by ``prepare_sekai.py`` (latents of the first frames, camera poses, caption)::

    python <DARC>/Models/Astra/infer_astra_darc.py --astra /path/to/Astra --manifest data/sekai_encoded.jsonl \
        --data data --wan checkpoints/Wan-AI/Wan2.1-T2V-1.3B --dit checkpoints/Astra/diffusion_pytorch_model.ckpt \
        --darc_eps 0.02 --out outputs/astra_darc
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn as nn

from darc.integrations.window import WindowDarc

DEVICE = "cuda"
VAE_TILING = dict(tiled=True, tile_size=(34, 34), tile_stride=(18, 16))
MOE_CONFIG = {"num_experts": 3, "top_k": 1, "sekai_input_dim": 13, "nuscenes_input_dim": 8, "openx_input_dim": 13}


def build_pipeline(options: argparse.Namespace, astra):
    """Assemble the Astra pipeline as ``infer_demo.inference_moe_framepack_sliding_window`` does (its steps 1-5)."""
    from diffsynth import ModelManager, WanVideoAstraPipeline

    astra.replace_dit_model_in_manager()
    manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    manager.load_models([os.path.join(options.wan, "diffusion_pytorch_model.safetensors"),
                         os.path.join(options.wan, "models_t5_umt5-xxl-enc-bf16.pth"),
                         os.path.join(options.wan, "Wan2.1_VAE.pth")])
    pipe = WanVideoAstraPipeline.from_model_manager(manager, device=DEVICE)
    dim = pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    for block in pipe.dit.blocks:
        block.cam_encoder = nn.Linear(13, dim)
        block.projector = nn.Linear(dim, dim)
        block.cam_encoder.weight.data.zero_()
        block.cam_encoder.bias.data.zero_()
        block.projector.weight = nn.Parameter(torch.eye(dim))
        block.projector.bias = nn.Parameter(torch.zeros(dim))
    astra.add_framepack_components(pipe.dit)
    astra.add_moe_components(pipe.dit, {**MOE_CONFIG, "hidden_dim": dim * 2})
    pipe.dit.load_state_dict(torch.load(options.dit, map_location="cpu"), strict=False)
    pipe = pipe.to(DEVICE)
    dtype = next(pipe.dit.parameters()).dtype
    if hasattr(pipe.dit, "clean_x_embedder"):
        pipe.dit.clean_x_embedder = pipe.dit.clean_x_embedder.to(dtype=dtype)
    pipe.scheduler.set_timesteps(options.steps)
    return pipe, dtype


@torch.no_grad()
def generate(pipe, dtype, astra, clip: dict, prompt: str, noises: list[torch.Tensor],
             darc_settings: dict | None, total_frames: int) -> tuple[np.ndarray, list[dict]]:
    """Sliding-window rollout of one clip. With ``darc_settings`` None every step calls the model.

    Returns the decoded frames (T, H, W, 3) as uint8 and one DARC report per window.
    """
    quiet = contextlib.redirect_stdout(io.StringIO())      # Astra's helpers print per-window details
    first_latent = clip["latents"][:, 0:1].to(DEVICE, dtype=dtype)
    prompt_embedding = pipe.encode_prompt(prompt)
    with quiet:
        camera = astra.generate_sekai_camera_embeddings_sliding(
            clip["cam_emb"], 0, 1, total_frames, 0, use_real_poses=True, cam_type=1).to(DEVICE, dtype=dtype)
    timesteps, sigmas = pipe.scheduler.timesteps, pipe.scheduler.sigmas
    history, generated, reports = first_latent, [], []
    for window_index, latents in enumerate(noises):
        frames = latents.shape[2]
        with quiet:
            context = astra.prepare_framepack_sliding_window_with_camera_moe(history, frames, camera, "sekai")
        window_camera = context["camera_embedding"].unsqueeze(0)
        model_inputs = dict(
            cam_emb=window_camera, modality_inputs={"sekai": window_camera},
            latent_indices=context["latent_indices"].unsqueeze(0).cpu(),
            clean_latents=context["clean_latents"].unsqueeze(0),
            clean_latent_indices=context["clean_latent_indices"].unsqueeze(0).cpu(),
            clean_latents_2x=context["clean_latents_2x"].unsqueeze(0),
            clean_latent_2x_indices=context["clean_latent_2x_indices"].unsqueeze(0).cpu(),
            clean_latents_4x=context["clean_latents_4x"].unsqueeze(0),
            clean_latent_4x_indices=context["clean_latent_4x_indices"].unsqueeze(0).cpu(),
            **prompt_embedding, **pipe.prepare_extra_input(latents))
        latents = latents.clone()
        darc = None
        if darc_settings is not None:
            darc = WindowDarc(**darc_settings)
            darc.begin_sample(f"window{window_index}")
        for index, timestep in enumerate(timesteps):
            model_timestep = timestep.unsqueeze(0).to(DEVICE, dtype=dtype)

            def velocity(_latents=latents, _timestep=model_timestep, _inputs=model_inputs):
                return pipe.dit(_latents, timestep=_timestep, **_inputs)[0]

            if darc is None:
                latents = pipe.scheduler.step(velocity(), timestep, latents)
                continue
            if index == 0:
                forced = "window_first_step"
            elif index == len(timesteps) - 1:
                forced = "window_last_step"
            else:
                forced = None
            next_sigma = float(sigmas[index + 1]) if index + 1 < len(sigmas) else 0.0
            output = darc.step(step=index, num_steps=len(timesteps), window=(0, frames), state=latents,
                               velocity_fn=velocity, step_size=abs(next_sigma - float(sigmas[index])),
                               forced=forced, timestep=model_timestep)
            latents = pipe.scheduler.step(output, timestep, latents)
        if darc is not None:
            reports.append(darc.end_sample())
        new_frames = latents.squeeze(0)
        history = torch.cat([history, new_frames], 1)
        generated.append(new_frames)
    video = pipe.decode_video(torch.cat([first_latent, *generated], 1).unsqueeze(0), **VAE_TILING)
    frames = ((video[0].float().permute(1, 2, 3, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1) * 255).round()
    return frames.astype(np.uint8), reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--astra", required=True, help="Path to the Astra checkout.")
    parser.add_argument("--manifest", required=True, help="JSONL written by prepare_sekai.py.")
    parser.add_argument("--data", required=True, help="Folder the manifest's 'pth' paths are relative to.")
    parser.add_argument("--wan", required=True, help="Wan2.1-T2V-1.3B folder (DiT, T5, VAE).")
    parser.add_argument("--dit", required=True, help="Astra DiT checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder.")
    parser.add_argument("--darc_eps", type=float, default=0.02,
                        help="Exposure budget epsilon. Larger means fewer model calls (default: 0.02).")
    parser.add_argument("--darc_span", type=int, default=10, help="Span cap m (default: 10).")
    parser.add_argument("--no_darc", action="store_true", help="Run the unaccelerated model.")
    parser.add_argument("--seed", type=int, default=20260924,
                        help="Window noise seed. The clip of rank r uses seed + r (default: the seed of our runs).")
    parser.add_argument("--steps", type=int, default=50, help="Denoising steps per window.")
    parser.add_argument("--total", type=int, default=24, help="Latent frames generated after the condition latent.")
    parser.add_argument("--fpg", type=int, default=8, help="Latent frames per sliding window.")
    options = parser.parse_args()

    sys.path[:0] = [options.astra, os.path.join(options.astra, "scripts")]
    import infer_demo as astra

    pipe, dtype = build_pipeline(options, astra)
    darc_settings = None
    if not options.no_darc:
        darc_settings = {"error_budget": options.darc_eps, "max_transport_span": options.darc_span}
    options.out.mkdir(parents=True, exist_ok=True)
    with open(options.manifest) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        clip = torch.load(Path(options.data) / row["pth"], weights_only=False, map_location="cpu")
        generator = torch.Generator(device=DEVICE).manual_seed(options.seed + int(row["rank"]))
        channels, _, height, width = clip["latents"].shape
        window_sizes, remaining = [], options.total
        while remaining > 0:
            window_sizes.append(min(options.fpg, remaining))
            remaining -= window_sizes[-1]
        noises = [torch.randn((1, channels, size, height, width), generator=generator, device=DEVICE,
                              dtype=torch.float32).to(dtype) for size in window_sizes]
        torch.cuda.synchronize()
        start = time.perf_counter()
        frames, reports = generate(pipe, dtype, astra, clip, row["prompt"], noises, darc_settings, options.total)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        stem = options.out / f"{int(row['rank']):03d}"
        imageio.mimwrite(stem.with_suffix(".mp4"), frames, fps=15, quality=8)
        np.save(stem.with_suffix(".npy"), frames)
        steps = sum(r["steps"] for r in reports) or options.steps * len(window_sizes)
        calls = sum(r["model_calls"] for r in reports) if reports else steps
        stem.with_suffix(".json").write_text(json.dumps(
            {"id": row["id"], "seconds": seconds, "steps": steps, "model_calls": calls, "windows": reports}, indent=1))
        print(f"[darc] {row['id']}: {calls}/{steps} model calls, {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
