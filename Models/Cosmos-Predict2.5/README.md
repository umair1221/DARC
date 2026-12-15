# Cosmos-Predict2.5 + DARC

[Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) samples a rectified flow with classifier-free
guidance. DARC wraps the guided velocity that the sampler consumes, after the conditional and unconditional branches
have been combined. One fresh call therefore costs both DiT forwards of CFG and a predicted step costs none, and the
UniPC solver, its timesteps and the decoder are unchanged. DARC reads the number of solver steps from the model's
scheduler (36 for the default 35-step request of the 2B model).

## Setup

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.5.git && cd cosmos-predict2.5
git checkout 18d7de53040f2e1ecb349c688f4b9eb895766aa1     # the version our results were produced with
# follow docs/setup.md (uv sync --extra=<cuda> --active, checkpoints)
pip install -e /path/to/DARC
```

## Run

`inference_darc.py` has the same command line as the official `examples/inference.py`, plus the DARC options. Run it
from the Cosmos root. The model is loaded once and the samples run one by one.

```bash
python /path/to/DARC/Models/Cosmos-Predict2.5/inference_darc.py --darc-eps 0.25 \
    -i assets/base/robot_pouring.json -o outputs/darc --model 2B/post-trained
```

| Option | Default | Meaning |
| :--- | :---: | :--- |
| `--darc-eps` | 0.25 | Exposure budget ε. Larger means fewer guided calls. |
| `--darc-span` | 10 | Span cap m. |
| `--darc-report` | none | Appends one JSON line per sample (calls, schedule, defects). |
| `--no-darc` | off | Unaccelerated run through the same entry point. |

For every sample the run prints the guided calls, the time and the schedule (`E` is a model call, `T` a predicted
output). Autoregressive generation samples one trajectory per chunk, and their schedules are joined by `|`.

## Settings of our results

Both benchmarks use the 2B post-trained model with 35 steps and guidance 7. ε between 0.21 and 0.25 gave 2.78× on
VBench-T2V (1280×704, 93 frames), and ε between 0.3 and 0.4 gave 2.38× on PAI-Bench-G image-to-world (768×432,
93 frames). The prompts and seeds are in [`Evaluation/benchmarks/`](../../Evaluation/README.md).
