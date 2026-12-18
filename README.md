<h1 align="center">DARC: Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=7lPelnWkM5"><img src="https://img.shields.io/badge/ICLR-2027-0F766E.svg" alt="Accepted at ICLR 2027"></a>
  <a href="https://openreview.net/pdf?id=7lPelnWkM5"><img src="https://img.shields.io/badge/Paper-OpenReview-8C1B13.svg" alt="Paper on OpenReview"></a>
  <a href="https://arxiv.org/abs/2612.29444"><img src="https://img.shields.io/badge/arXiv-2612.29444-B31B1B.svg" alt="arXiv 2612.29444"></a>
  <a href="https://umair1221.github.io/DARC-page/"><img src="https://img.shields.io/badge/Project-Page-126B74.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch 2.1+">
</p>

<p align="center">
  <b>
    Umair Nawaz<sup>1</sup>, Ufaq Khan<sup>1</sup>, Abdelrahman M Shaker<sup>1</sup>, Muhammad Haris Khan<sup>1</sup>,<br>
    Salman Khan<sup>1</sup>, Fahad Shahbaz Khan<sup>1,2</sup>
  </b>
  <br>
  <sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp;&nbsp; <sup>2</sup>Linköping University
  <br><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/iclr2027_dark.svg">
    <img src="assets/iclr2027_light.svg" width="338" alt="Accepted at ICLR 2027">
  </picture>
</p>

<p align="center">
  <a href="assets/teaser.mp4">
    <img src="assets/teaser_preview.gif" width="100%" alt="DARC teaser. A real SANA-WM run in which DARC calls the network at 18 of 60 denoising steps, the same 60-second video generated 2.24 times faster than the full model, and the quality scores of the full model and DARC on seven benchmarks.">
  </a>
  <br>
  <sub>▶ <a href="assets/teaser.mp4"><b>Watch the full teaser (62 s)</b></a></sub>
</p>

<p align="center">
  <strong>DARC</strong> is a <strong>training-free, plug-and-play</strong> controller that decides, at every denoising
  step of a video world model, whether to call the model or to predict its output. Across four families of world
  models and seven benchmarks it runs <strong>2.26-3.35× faster on an H200</strong> and
  <strong>2.4-3.0× faster on the edge Jetson AGX Thor with 59-70% less energy</strong>, with near-reference quality.
</p>

---

## 📖 Overview

Video world models spend almost all of their time in repeated calls to a large diffusion transformer. Caching skips
some of those calls, but every skipped call is replaced by an approximation that moves the trajectory, and the error
of that approximation cannot be seen at the step where it is made, because seeing it would need the very call that
was skipped.

DARC turns every fresh call into feedback. Each call is used twice. It becomes a new **anchor** for predicting the
next outputs, and it **measures** how wrong the forecast made just before it was. That measured defect, together with
inexpensive geometry of the current latent state, accumulates into an exposure score. When the score would reach a
budget ε, DARC **reanchors** with another fresh call.

| Component | What it does |
| :--- | :--- |
| **Predict** | Forecasts the complete model output from the last two fresh outputs, placed by where the current latent state sits on the chord between the anchor states. A calibrated blend between holding the last output and extrapolating keeps the forecast stable. |
| **Measure** | At each fresh call, compares the saved forecast with the true output (a relative RMS defect) and refits the blend in the representation the solver actually consumes. |
| **Reanchor** | Charges each predicted step with the last measured defect, scaled by the step size, by how far the state has turned away from the anchor chord, and by the signal left in the state at that noise level. A fresh call happens when the charge would reach ε, or once m steps have passed since the last call. |

In symbols, a predicted step at noise level σ adds

```text
d · Δσ · (1 + r_chord + min(q, 1)) / (1 - σ)
```

to the exposure, where d is the last measured defect (raised when holding and extrapolating disagree by more
while the blend leans on extrapolation), Δσ the step size, r_chord the share of the state's movement
that leaves the anchor chord, and q the gap between where the state and the schedule place the step. The first three
steps and the last step always call the model.

DARC never runs an extra network pass on a predicted step, and it leaves the checkpoint, the timestep grid and the
solver update exactly as released. The only setting that changes between models is ε, the speed knob. Everything else
is shared (span cap m = 10, unit weights).

---

## 📂 Repository layout

```text
DARC/
├── darc/                        # the method (model-agnostic PyTorch, no other dependency)
│   ├── controller.py            # DarcConfig, DarcController
│   └── integrations/            # thin hooks for each model family
│       ├── sana_wm.py           #   SANA-WM Stage-1 transformer
│       ├── cosmos.py            #   Cosmos-Predict2.5 guided velocity
│       └── window.py            #   sliding-window and diffusion-forcing models (MiniWorld, Astra)
├── Models/                      # runnable entry points on top of each official model repository
│   ├── SANA-WM/
│   ├── Cosmos-Predict2.5/
│   ├── MiniWorld/
│   └── Astra/
├── Evaluation/                  # paired fidelity scorer and benchmark sample lists
├── demo/                        # one-sample SANA-WM test, with and without DARC
├── assets/                      # teaser and demo videos with their previews
└── tests/                       # CPU tests (no model weights needed)
```

---

## ⚙️ Installation

DARC itself only needs PyTorch. Install it into the environment of the world model you want to accelerate, from the
root of this repository.

```bash
pip install -e .                 # add ".[eval]" for the evaluation scripts
```

Each world model is set up exactly as its authors describe, at the commit our results were produced with. The README
in the matching `Models/` folder gives the commit and the commands.

---

## 🚀 Quick start

### Try it on one sample

The quickest test generates one short SANA-WM clip with DARC and once more without it. It uses the demo image, prompt
and camera path that ship with SANA-WM, so no dataset is needed, and makes an 81-frame clip (5 s at 16 fps, the length
of our VBench-I2V runs). Set up SANA-WM as described in [`Models/SANA-WM`](Models/SANA-WM/README.md), then run from
the Sana root

```bash
python /path/to/DARC/demo/sana_wm_one_sample.py               # with DARC
python /path/to/DARC/demo/sana_wm_one_sample.py --no_darc     # without DARC
```

Each run writes `outputs/darc_demo/<darc|full>/output_generated.mp4` and prints how long the 60 Stage-1 steps took,
which is the part DARC accelerates. The refiner and the decoder run unchanged in both. The DARC run also prints its
model calls and its schedule (`E` for a model call, `T` for a predicted output), and the second run prints the
speed-up against the first. To see how close the two videos are, score one against the other (this needs the `eval`
extra).

```bash
python /path/to/DARC/Evaluation/paired_metrics.py --reference outputs/darc_demo/full --method outputs/darc_demo/darc \
    --skip_frames 1
```

On one H200, DARC made 13 of the 60 Stage-1 calls and Stage-1 took 10.5 s against 38.5 s for the full model, 3.7×
faster. The two videos matched at PSNR 38.9 dB, SSIM 0.967 and LPIPS 0.018. `--darc_eps` sets the budget (default 0.1,
larger means fewer model calls) and `--num_frames` the clip length.

<p align="center">
  <a href="assets/demo_sana_wm.mp4">
    <img src="assets/demo_sana_wm_preview.gif" width="100%" alt="The demo clip generated by the full SANA-WM model on the left and with DARC on the right, side by side. A black sports car drives across a dry lakebed, and the two videos look the same.">
  </a>
  <br>
  <sub>The demo clip from that run, the full model on the left and DARC on the right. The keys in the corner are
  SANA-WM's camera-control overlay. <a href="assets/demo_sana_wm.mp4">Open the video</a></sub>
</p>

### Use DARC in any sampling loop

```python
from darc import DarcConfig, DarcController

darc = DarcController(DarcConfig(num_steps=len(timesteps), error_budget=0.1))
for t, sigma in zip(timesteps, sigmas):            # t on a 0-1000 scale, sigma = noise level of the step
    darc.begin_step(t, sigma=sigma)
    decision = darc.decide(latents)
    if decision.action == "exact":
        output = model(latents, t)
        darc.commit_exact(latents, output, decision)
    else:
        output = decision.prediction                 # no network call
        darc.commit_transport(decision)
    latents = solver.step(output, t, latents)         # the solver update is unchanged

print(darc.report()["model_calls"], darc.schedule)   # e.g. 18, "EEETTTTETTTTTE..."
```

If the model returns stacked `[unconditional, conditional]` outputs, set `stacked_cfg=True` and the guidance scale,
and DARC measures its defects on the guided output the solver sees.

### Run the supported world models

| Model | Command (details in `Models/<model>/README.md`) |
| :--- | :--- |
| **SANA-WM** | `python Models/SANA-WM/inference_sana_wm_darc.py --darc_eps 0.075 <official SANA-WM arguments>` |
| **Cosmos-Predict2.5** | `python Models/Cosmos-Predict2.5/inference_darc.py --darc-eps 0.25 <official Cosmos arguments>` |
| **MiniWorld** | `python Models/MiniWorld/sample_darc.py --darc_eps 0.2 --out <dir> -- <MiniWorld arguments>` |
| **Astra** | `python Models/Astra/infer_astra_darc.py --darc_eps 0.02 --astra <repo> --manifest <clips> ...` |

Every runner prints the share of steps that called the model and DARC's schedule (`E` for a model call, `T` for a
predicted output), and has a switch that runs the unaccelerated model through the same path for comparison.

### Choosing ε

A larger ε gives fewer model calls and a faster run. To reach a given speed on a new model or new content, run two or
three values of ε on a few samples and pick by measured speed. The [settings](#settings) below are a good place to
start.

---

## 📊 Results

The numbers in this section are from the paper. Every method is compared only with the full model on the same
benchmark and the same device.

### Speed and energy on an H200

End-to-end time and GPU energy per video. DARC is the fastest and the most energy-efficient cache on every benchmark.
Every other cache runs at its released settings.

| Benchmark | Model | Full model | DARC | Speed-up | Energy | Fastest prior cache |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| SANA-Bench | SANA-WM | 986.2 s | 431.7 s | **2.28×** | -60.8% | WorldCache, 2.0× |
| VBench-I2V | SANA-WM | 39.9 s | 11.9 s | **3.35×** | -65.0% | WorldCache, 2.0× |
| VBench-T2V | Cosmos-Predict2.5-2B | 289.6 s | 104.3 s | **2.78×** | -64.3% | WorldCache, 2.2× |
| PAI-Bench-G | Cosmos-Predict2.5-2B | 55.0 s | 23.1 s | **2.38×** | -32.0% | WorldCache, 2.2× |
| DROID | MiniWorld-1B | 71.0 s | 31.4 s | **2.26×** | -53.5% | EasyCache, 1.8× |
| RealEstate10K | MiniWorld-1B | 72.2 s | 30.7 s | **2.35×** | -44.7% | EasyCache, 1.6× |
| Sekai | Astra | 70.0 s | 28.3 s | **2.47×** | -61.8% | EasyCache, 1.8× |

### Quality at matched speed

Each prior cache runs at a different speed at its released settings, so the paper also tunes every one of them to
DARC's speed on each benchmark and measures how close each method stays to the full model's own video for the same
sample and seed. DARC is the closest on all seven benchmarks and all three metrics. *Best prior* is the best value
among EasyCache, WorldCache, FlowCache, NaviCache and RACER for each metric.

| Benchmark | Model | Speed | Best prior PSNR / SSIM / LPIPS | DARC PSNR / SSIM / LPIPS | ΔPSNR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SANA-Bench | SANA-WM | 2.28× | 20.79 / 0.699 / 0.159 | **21.88 / 0.710 / 0.139** | +1.09 dB |
| VBench-I2V | SANA-WM | 3.35× | 27.40 / 0.876 / 0.060 | **28.52 / 0.885 / 0.057** | +1.12 dB |
| VBench-T2V | Cosmos-Predict2.5-2B | 2.78× | 18.11 / 0.601 / 0.300 | **18.98 / 0.631 / 0.254** | +0.87 dB |
| PAI-Bench-G | Cosmos-Predict2.5-2B | 2.38× | 18.88 / 0.621 / 0.237 | **19.58 / 0.661 / 0.207** | +0.70 dB |
| DROID | MiniWorld-1B | 2.26× | 38.69 / 0.985 / 0.0049 | **39.99 / 0.991 / 0.0039** | +1.30 dB |
| RealEstate10K | MiniWorld-1B | 2.35× | 29.91 / 0.909 / 0.066 | **31.33 / 0.920 / 0.057** | +1.42 dB |
| Sekai | Astra | 2.47× | 31.02 / 0.864 / 0.150 | **32.35 / 0.885 / 0.109** | +1.33 dB |

### Across hardware

DARC's savings carry over to the hardware world models are deployed on. End-to-end speed-up and energy change per
video, each against the full model on the same device.

| Model | Jetson AGX Thor | RTX 3090 Ti | RTX A6000 | A100 40 GB |
| :--- | :---: | :---: | :---: | :---: |
| SANA-WM | 2.4× / -59.0% | 2.6× / -61.6% | 2.7× / -63.5% | 2.7× / -62.3% |
| Cosmos-Predict2.5-2B | 2.5× / -61.5% | 2.9× / -64.3% | 2.6× / -62.2% | 3.2× / -68.1% |
| MiniWorld-1B | 3.0× / -69.5% | 3.2× / -70.2% | 3.6× / -73.5% | 2.7× / -63.6% |
| Astra | 2.8× / -64.6% | 3.1× / -65.1% | 2.6× / -62.6% | 3.8× / -71.0% |

DARC is the most energy-efficient method in all 16 model and device settings and the fastest in 15. A fresh call
costs the same energy with or without DARC, so the savings come from the calls it skips.

The paper reports the full quality tables of every method at released settings and at matched speed.

### Settings

ε is the only value that changes between models. Values in the ranges below give the speeds of the first table on an
H200, with every other setting at its default.

| Model | Benchmark | ε | Model calls |
| :--- | :--- | :---: | :---: |
| SANA-WM | SANA-Bench | 0.055-0.075 | about 30% |
| SANA-WM | VBench-I2V | 0.10-0.15 | about 22% |
| Cosmos-Predict2.5-2B | VBench-T2V | 0.21-0.25 | about 35% |
| Cosmos-Predict2.5-2B | PAI-Bench-G | 0.3-0.4 | about 33% |
| MiniWorld-1B | DROID | 0.15-0.2 | about 43% |
| MiniWorld-1B | RealEstate10K | 0.3-1.0 | about 41% |
| Astra | Sekai | 0.015-0.02 | about 32% |

---

## 🧪 Evaluation

[`Evaluation/`](Evaluation/README.md) contains the paired fidelity scorer (PSNR, SSIM, LPIPS against the full model)
and the sample lists of every benchmark subset we report.

---

## ✅ Tests

The controller and all three integrations are covered by CPU tests that need no model weights.

```bash
pip install -e ".[dev]"
pytest
```

---

## 🙏 Acknowledgements

DARC runs on top of these open world models, and we thank their authors.

- **[SANA-WM](https://github.com/NVlabs/Sana)**, NVIDIA
- **[Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5)**, NVIDIA
- **[MiniWorld](https://github.com/Zhao-Yian/MiniWorld)**
- **[Astra](https://github.com/EternalEvan/Astra)**
- **[VBench](https://github.com/Vchitect/VBench)** and **PAI-Bench** for evaluation

---

## 📝 Citation

```bibtex
@inproceedings{nawaz2027darc,
  title     = {Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring},
  author    = {Nawaz, Umair and Khan, Ufaq and Shaker, Abdelrahman M and Khan, Muhammad Haris and Khan, Salman and Khan, Fahad Shahbaz},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=7lPelnWkM5}
}
```

## 📄 License

Apache 2.0, see [LICENSE](LICENSE). Each world model keeps its own license.
