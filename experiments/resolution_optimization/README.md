# EmpaAva Resolution Optimization Experiment

## Objective

Investigate whether reducing avatar rendering resolution can
improve generation efficiency while maintaining visual quality.

## Experimental Setup

- Renderer: GaussianAvatar
- Avatar ID: 306
- Frames: 44
- Playback frame rate: 25 FPS
- Repetitions: 5
- Warm-up frames: 5
- Identical avatar model, motion sequence and camera configuration

## Results

| Setting | Resolution | Mean rendering time | Time reduction | Rendering FPS | SSIM | PSNR |
|---|---|---:|---:|---:|---:|---:|
| R100 | 550x802 | 4.431 s | 0.00% | 9.93 | 1.0000 | Reference |
| R80 | 440x642 | 3.014 s | 31.98% | 14.61 | 0.9940 | 43.109 dB |
| R60 | 330x482 | 1.898 s | 57.16% | 23.23 | 0.9830 | 36.635 dB |
| R40 | 220x320 | 1.138 s | 74.32% | 38.75 | 0.9647 | 33.022 dB |

## Conclusion

For this sequence, R60 reduced mean rendering time by 57.16%
relative to R100, with a mean SSIM of 0.9830. R40 was faster
but showed the largest difference from R100.

## Scope and Limitations

Each timing run covers 44 frames, including the local render requests
and PNG output. The table averages five runs per setting after five
warm-up frames per run. FPS is the mean of the five per-run rates.
The timings exclude dialogue, speech synthesis and motion generation.

For image quality, the script uses the first run only. It resizes the
lower-resolution PNGs to 550 × 802 using bilinear interpolation and
compares each frame with its R100 counterpart. SSIM and PSNR are
averages over those 44 comparisons. The results cover one avatar and
one motion sequence.

## Contents

- [scripts/](scripts/) contains the timing and image quality scripts.
- [results/rendering/](results/rendering/) contains [20 run summaries](results/rendering/metrics.csv) and [880 frame timings](results/rendering/frame_times.csv).
- [results/quality/](results/quality/) contains [quality summaries](results/quality/quality_summary.csv) and [132 frame comparisons](results/quality/quality_per_frame.csv).

## Running the experiment

The CSVs can be inspected directly. To repeat the measurements, run
the scripts from this directory with a local GaussianAvatar renderer
serving `/render_frame`. Set `GAUSSIAN_PORT` if the port differs from
8792. Supply authorized inputs at `$GS_ROOT/media/306/point_cloud.ply`,
`$RES_EXP/inputs/flame_motion.npz` and `$RES_EXP/inputs/camera.json`.
The renderer must have access to the same paths. Use a separate
writable directory for `RES_EXP` to keep new runs apart from the CSVs.

```bash
export GS_ROOT=/path/to/renderer
export RES_EXP=/path/to/experiment-workdir
python scripts/benchmark_resolution.py --repeats 5 --warmup 5
```

For quality evaluation, install NumPy, Pillow and SciPy. Set
`FORMAL_RUN` to the timestamped results directory printed by the
benchmark. It must contain all four `repeat_01/frames/` directories.
The supplied evaluation script expects exactly 44 reference frames.

```bash
export FORMAL_RUN="$RES_EXP/results/<run_id>"
python scripts/evaluate_quality.py
```
