# Evaluation

The main question for an accelerated world model is how close its video stays to the full model's own video for the
same sample and seed. This folder has the scorer for that, and the sample lists of every benchmark subset we report.
Install its dependencies with `pip install -e ".[eval]"` from the repository root.

## Paired fidelity

`paired_metrics.py` scores a folder of accelerated videos against the unaccelerated videos of the same samples, frame
by frame. PSNR, SSIM and LPIPS (AlexNet) are averaged over frames and then over videos. Frames copied from the input,
such as the conditioning frame of image-to-video models, are excluded with `--skip_frames`.

```bash
python Evaluation/paired_metrics.py --reference outputs/full --method outputs/darc --skip_frames 1 \
    --out outputs/darc_paired.json
```

## Benchmarks and sample lists

| File | Benchmark | Model | Samples |
| :--- | :--- | :--- | :---: |
| `sanabench160.jsonl` | SANA-Bench (60 s camera-controlled scenes) | SANA-WM | 160 |
| `sanabench_heldout32.jsonl` | held-out subset of SANA-Bench | SANA-WM | 32 |
| `vbench_i2v_sub17.jsonl` | VBench-I2V, every third prompt | SANA-WM | 17 |
| `vbench_t2v_sub30.jsonl` | VBench-T2V, every tenth prompt | Cosmos-Predict2.5-2B | 30 |
| `pai_bench_g_sub105.jsonl` | PAI-Bench-G image-to-world, every tenth sample, all seven domains | Cosmos-Predict2.5-2B | 105 |
| `droid_eval40.jsonl` | DROID-100 successful episodes long enough for 253 frames | MiniWorld-1B | 40 |
| `re10k_eval32.txt` | RealEstate10K-Mini evaluation clips | MiniWorld-1B | 32 |
| `../Models/Astra/sekai_subset36.jsonl` | Sekai game-drone clips | Astra | 36 |

Each list keeps the sample ids, seeds and prompts of the runs, without any local paths. The datasets themselves come
from their official sources ([VBench](https://github.com/Vchitect/VBench), PAI-Bench, DROID, RealEstate10K, Sekai).

## Visual quality

Our VBench Quality scores use the official [VBench](https://github.com/Vchitect/VBench) in
custom-input mode with its seven quality dimensions (subject consistency, background consistency, temporal
flickering, motion smoothness, dynamic degree, aesthetic quality, imaging quality) and VBench's own normalisation and
weights. VBench-I2V uses the official VBench-I2V protocol and weights with its nine dimensions. Video-image subject
consistency, video-image background consistency and camera motion form the I2V score, and subject consistency,
background consistency, motion smoothness, dynamic degree, aesthetic quality and imaging quality form the Quality
score. Total is (Quality + I2V) / 2, with camera motion weighted 0.1.
