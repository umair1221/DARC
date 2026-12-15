# Astra + DARC

[Astra](https://github.com/EternalEvan/Astra) extends a clip window by window. Every window of new latent frames is a
separate 50-step flow-matching trajectory on top of a fixed FramePack context of earlier frames, so DARC starts afresh
in every window. The first and last step of each window always call the model. Astra's Sekai path runs without CFG,
so one call is one DiT forward. The defect charge is 1 / (1 - t/1000) of the step's timestep.

## Setup

```bash
git clone https://github.com/EternalEvan/Astra.git
git -C Astra checkout 3fb82e1939bfcf87d6e27a7da57d8b55ff9cb393     # the version our results were produced with
# environment and checkpoints as in the Astra README (Wan2.1-T2V-1.3B folder and the Astra DiT checkpoint)
pip install -e /path/to/DARC
```

## Data

We evaluate on 36 Sekai game-drone clips (`sekai_subset36.jsonl`, one entry per clip with its video and pose files).
`prepare_sekai.py` samples every second frame (15 fps), resizes to 832×480 as Astra's encoder does, VAE-encodes the
frames and stores latents, poses and the caption per clip. It expects the clips, their pose files and
`sekai-game-drone.csv` (the captions) under the `--data` folder.

```bash
python /path/to/DARC/Models/Astra/prepare_sekai.py --astra Astra --data data --wan <Wan2.1-T2V-1.3B>
```

## Run

```bash
python /path/to/DARC/Models/Astra/infer_astra_darc.py --astra Astra --data data \
    --manifest data/sekai_encoded.jsonl --wan <Wan2.1-T2V-1.3B> --dit <astra_dit.ckpt> \
    --darc_eps 0.02 --out outputs/sekai_darc
```

| Option | Default | Meaning |
| :--- | :---: | :--- |
| `--darc_eps` | 0.02 | Exposure budget ε. Larger means fewer model calls. |
| `--darc_span` | 10 | Span cap m. |
| `--no_darc` | off | Run the unaccelerated model with the same noise. |
| `--seed` | 20260924 | Window noise seed. The clip of rank r uses seed + r. |
| `--steps` | 50 | Denoising steps per window. |
| `--total`, `--fpg` | 24, 8 | Latent frames to generate and latent frames per window. |

Each clip writes `<rank>.mp4`, `<rank>.npy` (uint8 frames) and `<rank>.json` (DARC's schedule per window).

## Settings of our results

Each clip generates 24 latent frames in three windows of 8 with the defaults above, which decode to 96 new RGB frames
at 832×480 and 15 fps (the written video also keeps the conditioning frame, 97 frames in all). ε between 0.015 and
0.02 gave 2.47× on Sekai with about a third of the model calls.
