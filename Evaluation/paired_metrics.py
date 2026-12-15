#!/usr/bin/env python3
r"""Paired fidelity of accelerated videos to the unaccelerated output of the same sample and seed.

Every accelerated method in the paper is scored against the full model's own video, frame by frame: PSNR, SSIM and
LPIPS (AlexNet), averaged over frames and then over videos. Frames that are copied from the input (the conditioning
frame of image-to-video models) are excluded with ``--skip_frames``.

    python Evaluation/paired_metrics.py --reference outputs/unaccelerated --method outputs/darc \
        --skip_frames 1 --out outputs/darc_paired.json

Videos are matched by file name (``.mp4`` or ``.npy`` with uint8 frames of shape T x H x W x 3).
Requirements: ``pip install -e ".[eval]"`` (numpy, lpips, scikit-image, imageio with PyAV).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_video(path: Path) -> np.ndarray:
    """Frames (T, H, W, 3) as uint8 from an ``.mp4`` or ``.npy`` file."""
    if path.suffix == ".npy":
        return np.load(path)
    import imageio.v3 as iio
    return np.asarray(iio.imread(path, plugin="pyav"))


class Scorer:
    """PSNR, SSIM and LPIPS of one video against its reference, averaged over frames."""

    def __init__(self, device: str = "cpu") -> None:
        import lpips
        import torch
        self.torch, self.device = torch, device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval().to(device)

    def __call__(self, ref: np.ndarray, out: np.ndarray) -> dict[str, float]:
        from skimage.metrics import structural_similarity
        if ref.shape != out.shape:
            raise ValueError(f"shape mismatch {ref.shape} vs {out.shape}")
        mse = ((ref.astype(np.float64) - out.astype(np.float64)) ** 2).reshape(len(ref), -1).mean(1)
        psnr = float(np.mean(10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))))
        ssim = float(np.mean([structural_similarity(a, b, channel_axis=2, data_range=255)
                              for a, b in zip(ref, out, strict=True)]))
        torch = self.torch

        def to_tensor(frames: np.ndarray):
            return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(self.device)

        with torch.no_grad():
            lpips = torch.cat([self.lpips(to_tensor(ref[i:i + 8]), to_tensor(out[i:i + 8])).flatten()
                               for i in range(0, len(ref), 8)])
        return {"psnr": psnr, "ssim": ssim, "lpips": float(lpips.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True, help="Folder with the unaccelerated videos.")
    parser.add_argument("--method", type=Path, required=True, help="Folder with the accelerated videos.")
    parser.add_argument("--skip_frames", type=int, default=0, help="Leading frames to exclude (copied input frames).")
    parser.add_argument("--device", default="cpu", help="Device for LPIPS (default: cpu).")
    parser.add_argument("--out", type=Path, default=None, help="Write the per-video and mean scores to this JSON.")
    args = parser.parse_args()

    names = sorted(f.name for f in args.method.iterdir()
                   if f.suffix in (".mp4", ".npy") and (args.reference / f.name).exists())
    if not names:
        raise SystemExit("No video names in common between the two folders.")
    scorer = Scorer(args.device)
    per_video = {}
    for name in names:
        reference, method = load_video(args.reference / name), load_video(args.method / name)
        scores = per_video[name] = scorer(reference[args.skip_frames:], method[args.skip_frames:])
        print(f"{name}: PSNR {scores['psnr']:.2f}  SSIM {scores['ssim']:.3f}  LPIPS {scores['lpips']:.4f}", flush=True)
    mean = {key: float(np.mean([scores[key] for scores in per_video.values()])) for key in ("psnr", "ssim", "lpips")}
    print(f"\n{len(names)} videos: PSNR {mean['psnr']:.2f}  SSIM {mean['ssim']:.3f}  LPIPS {mean['lpips']:.4f}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"mean": mean, "skip_frames": args.skip_frames, "per_video": per_video},
                                       indent=1))


if __name__ == "__main__":
    main()
