# MiniWorld + DARC

[MiniWorld](https://github.com/Zhao-Yian/MiniWorld) generates long videos with streaming diffusion forcing. A FIFO
window of latent chunks is denoised together, with chunks at different noise levels, and the window slides as chunks
finish. DARC makes one decision per outer step for the whole in-flight window, on the guided window velocity.

* Anchors are tagged with the global latent frame where they start and are re-expressed on the current window, so
  the overlap survives a slide.
* The first and last outer step and every step where a chunk takes its first or final denoising step always call the
  model.
* The defect charge is the mean of 1 / (1 - t) over the frames of the window that are still noisy.

## Setup

```bash
git clone https://github.com/Zhao-Yian/MiniWorld.git && cd MiniWorld
git checkout e484206bbd4360ae56ed8abad51c83f2457ac092     # the version our results were produced with
git apply /path/to/DARC/Models/MiniWorld/miniworld_darc.patch
pip install -e /path/to/DARC
```

The patch makes two small changes. It adds an optional `darc` argument to
`DiffusionForcingDenoiser.generate_eval_latents_streaming` (sampling is unchanged when it is not given), and it lets
`read_checkpoint` load the released checkpoints, which are bare state dictionaries. Download the DROID and
RealEstate10K 1B checkpoints and the Wan2.2 VAE as described by MiniWorld.

## Run

Arguments before `--` are DARC's, the rest go to MiniWorld's own `miniworld.sample` parser. Run it from the MiniWorld
root. The command below is the DROID setting of our results.

```bash
python /path/to/DARC/Models/MiniWorld/sample_darc.py --darc_eps 0.2 --out outputs/droid_darc --start 0 --end 40 -- \
    --dataset droid --data_root <droid_100_lerobot> --checkpoint <MiniWorld_1b_droid.pt> \
    --vae_checkpoint <Wan2.2_VAE.pth> --sample_dir outputs/droid_darc --wm_model 1B --total_len 64 \
    --num_sampling_steps 100 --cfg_scale 2.0 --df_chunk_size 2 --df_ardiff_step 5 \
    --stream_inflight_chunks 8 --stream_max_cache_chunks 24 --stream_sink_size 1
```

| Option | Default | Meaning |
| :--- | :---: | :--- |
| `--darc_eps` | 0.2 | Exposure budget ε. Larger means fewer window calls. |
| `--darc_span` | 10 | Span cap m. |
| `--no_darc` | off | Run the unaccelerated sampler. |
| `--out` | required | Output folder. |
| `--start`, `--end` | 0, all | Range of dataset indices to generate. |
| `--seed` | 20260923 | Noise seed. Sample i uses seed + i. |

Each sample writes `<index>.mp4`, `<index>.npy` (uint8 frames) and `<index>.json` (DARC's schedule and call count).

## Settings of our results

Every clip has 253 RGB frames (`--total_len 64`) and uses the sampling settings above with the default seed. ε
between 0.15 and 0.2 gave 2.26× on DROID and ε between 0.3 and 1.0 gave 2.35× on RealEstate10K. The clip lists are in
[`Evaluation/benchmarks/`](../../Evaluation/README.md).
