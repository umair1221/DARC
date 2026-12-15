# SANA-WM + DARC

[SANA-WM](https://github.com/NVlabs/Sana) is a camera-controlled world model that denoises a whole video jointly in 60
flow-matching steps, followed by a refiner stage. DARC accelerates the 60 Stage-1 steps. It wraps the Stage-1
transformer (`SanaMSVideoCamCtrl.forward`), so the sampler, the timestep grid, the refiner and the decoder run exactly
as released.

## Setup

```bash
git clone https://github.com/NVlabs/Sana.git && cd Sana
git checkout 3009aebfcd3f79c308a5f9d66319eef60b119be7     # the version our results were produced with
bash ./environment_setup.sh sana && conda activate sana     # official environment
pip install -e /path/to/DARC
```

Weights are fetched on first use from `Efficient-Large-Model/SANA-WM_bidirectional`, as in the official instructions.

## Run

`inference_sana_wm_darc.py` takes every argument of the official `inference_video_scripts/wm/inference_sana_wm.py`
plus the DARC options. Run it from the Sana root. The command below generates the 20-second demo that ships with
SANA-WM.

```bash
python /path/to/DARC/Models/SANA-WM/inference_sana_wm_darc.py \
    --darc_eps 0.075 --darc_report results/darc/report.json \
    --image asset/sana_wm/demo_0.png --prompt asset/sana_wm/demo_0.txt \
    --camera asset/sana_wm/demo_0_pose.npy --intrinsics asset/sana_wm/demo_0_intrinsics.npy \
    --num_frames 321 --output_dir results/darc
```

| Option | Default | Meaning |
| :--- | :---: | :--- |
| `--darc_eps` | 0.075 | Exposure budget ε. Larger means fewer Stage-1 calls. |
| `--darc_span` | 10 | Span cap m. |
| `--darc_report` | none | JSON with the call schedule and the per-step decisions. |
| `--no_darc` | off | Run the unaccelerated model through the same entry point. |

DARC reads the run's `--step` (default 60) and `--cfg_scale` (default 5.0) from the SANA-WM arguments. With CFG it
predicts the transformer's stacked [uncond, cond] output and measures its defects on the guided output the sampler
uses.

The run prints the schedule, for example `EEEEEETETETETTTETTTE...` (`E` is a model call, `T` a predicted output).

## Settings of our results

SANA-Bench videos are 60 seconds long (961 frames at 16 fps). Every SANA-Bench run, with and without DARC, used

```text
--num_frames 961 --fps 16 --step 60 --cfg_scale 5.0 --flow_shift 8.0 --sampling_algo flow_euler_ltx \
--seed 42 --refiner_seed 42 --no_action_overlay
```

With ε between 0.055 and 0.075 DARC makes about 17 to 19 of the 60 Stage-1 calls on these videos, which is 2.28×
faster end to end on an H200. VBench-I2V used ε between 0.10 and 0.15. The scene and prompt lists are in
[`Evaluation/benchmarks/`](../../Evaluation/README.md).
