#!/usr/bin/env python3
"""Encode Sekai game-drone clips into the condition files that ``infer_astra_darc.py`` reads.

Every clip has 300 frames at 30 fps with one camera pose per frame. For each clip this script

* samples every ``--stride``-th frame and pose (2 gives 15 fps), so that Astra's mapping from latent ``i`` to pose
  ``4 i`` stays frame-exact,
* resizes the first ``--enc-frames`` sampled frames to 832x480 exactly as Astra's ``InlineVideoEncoder`` does and
  VAE-encodes them (tiled) to latents of shape (C, T, H, W),
* keeps the first ``--gt-frames`` resized frames as uint8 (T, H, W, 3) for comparisons with the real video.

It writes ``<data>/sekai_encoded/<id>.pth``, ``<data>/sekai_gt/<id>.npy`` and the manifest
``<data>/sekai_encoded.jsonl``. The input manifest lists clips as ``{"id", "game", "video", "poses", "rank"}`` with
paths relative to ``<data>`` (``sekai_subset36.jsonl`` in this folder is our 36-clip evaluation set), and
``<data>/sekai-game-drone.csv`` holds the captions::

    python prepare_sekai.py --astra /path/to/Astra --data data --wan checkpoints/Wan-AI/Wan2.1-T2V-1.3B
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 832, 480
SOURCE_FPS = 30
VAE_TILING = dict(tiled=True, tile_size=(34, 34), tile_stride=(18, 16))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--astra", required=True, help="Path to the Astra checkout.")
    parser.add_argument("--manifest", type=Path, default=HERE / "sekai_subset36.jsonl", help="Clips to encode.")
    parser.add_argument("--data", type=Path, required=True, help="Folder with the Sekai clips, poses and captions.")
    parser.add_argument("--wan", required=True, help="Wan2.1-T2V-1.3B folder (for its VAE).")
    parser.add_argument("--stride", type=int, default=2, help="Keep every n-th frame and pose (default: 2).")
    parser.add_argument("--enc-frames", type=int, default=149, help="Sampled frames to encode (4k + 1).")
    parser.add_argument("--gt-frames", type=int, default=97, help="Sampled frames to keep as uint8 (4k + 1).")
    options = parser.parse_args()
    if (options.enc_frames - 1) % 4 or (options.gt_frames - 1) % 4:
        parser.error("--enc-frames and --gt-frames must be of the form 4k + 1")

    sys.path.insert(0, options.astra)
    from diffsynth import ModelManager
    from diffsynth.pipelines.wan_video_recammaster import WanVideoAstraPipeline
    from torchvision.transforms import v2

    data = options.data
    with open(data / "sekai-game-drone.csv", newline="") as stream:
        captions = {row["videoFile"][:-4]: row["caption"] for row in csv.DictReader(stream)}
    with open(options.manifest) as stream:
        clips = [json.loads(line) for line in stream if line.strip()]
    encoded_dir, frames_dir = data / "sekai_encoded", data / "sekai_gt"
    encoded_dir.mkdir(exist_ok=True)
    frames_dir.mkdir(exist_ok=True)

    manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    manager.load_models([os.path.join(options.wan, "Wan2.1_VAE.pth")])
    pipe = WanVideoAstraPipeline.from_model_manager(manager, device="cuda").to("cuda")
    normalize = v2.Compose([v2.ToTensor(), v2.Normalize([0.5] * 3, [0.5] * 3)])

    manifest = []
    for clip in clips:
        clip_id = clip["id"]
        encoded_path, frames_path = encoded_dir / f"{clip_id}.pth", frames_dir / f"{clip_id}.npy"
        reader = VideoReader(str(data / clip["video"]), ctx=cpu(0))
        camera = np.load(data / clip["poses"])
        extrinsics = camera["extrinsic"].astype(np.float32)
        if len(extrinsics) != len(reader):
            raise ValueError(f"{clip_id}: {len(extrinsics)} poses for {len(reader)} frames")
        indices = np.arange(0, len(reader), options.stride)
        if len(indices) < options.enc_frames:
            raise ValueError(f"{clip_id}: only {len(indices)} sampled frames, need {options.enc_frames}")
        if not (encoded_path.exists() and frames_path.exists()):
            start = time.time()
            raw = reader.get_batch(indices[: options.enc_frames].tolist()).asnumpy()
            images = [Image.fromarray(frame).convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR) for frame in raw]
            frames = torch.stack([normalize(image) for image in images], 1)       # (C, T, H, W) in [-1, 1]
            with torch.no_grad():
                latents = pipe.encode_video(frames.unsqueeze(0).to("cuda", torch.bfloat16), **VAE_TILING)[0].cpu()
            torch.save({"latents": latents,
                        "cam_emb": {"extrinsic": extrinsics[indices], "intrinsic": camera["intrinsic"]},
                        "prompt": captions[clip_id],
                        "meta": {"id": clip_id, "stride": options.stride, "src_fps": SOURCE_FPS,
                                 "fps": SOURCE_FPS / options.stride, "enc_frames": options.enc_frames}},
                       encoded_path)
            np.save(frames_path, np.stack([np.asarray(image) for image in images[: options.gt_frames]]))
            print(f"[prepare] {clip_id}: latents {tuple(latents.shape)}, {len(indices)} poses, "
                  f"{time.time() - start:.1f} s", flush=True)
        manifest.append({**clip, "pth": str(encoded_path.relative_to(data)), "gt": str(frames_path.relative_to(data)),
                         "prompt": captions[clip_id],
                         "pth_sha256": hashlib.sha256(encoded_path.read_bytes()).hexdigest()[:16]})
    with open(data / "sekai_encoded.jsonl", "w") as stream:
        for row in manifest:
            stream.write(json.dumps(row) + "\n")
    print(f"[prepare] wrote {len(manifest)} clips to {data / 'sekai_encoded.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
