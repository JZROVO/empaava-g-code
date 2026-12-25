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

| Setting | Resolution | Generation Time | Time Reduction | Rendering FPS | SSIM | PSNR |
|---|---|---:|---:|---:|---:|---:|
| R100 | 550x802 | 4.431 s | 0.00% | 9.93 | 1.0000 | Reference |
| R80 | 440x642 | 3.014 s | 31.98% | 14.61 | 0.9940 | 43.109 dB |
| R60 | 330x482 | 1.898 s | 57.16% | 23.23 | 0.9830 | 36.635 dB |
| R40 | 220x320 | 1.138 s | 74.32% | 38.75 | 0.9647 | 33.022 dB |

## Conclusion

Reducing rendering resolution improves avatar generation
efficiency while maintaining visual similarity. R60 provides
a favorable balance between rendering speed and image quality,
reducing rendering time by 57.16% while maintaining an SSIM
of 0.983.

## Scope and Limitations

The measured latency covers the avatar frame rendering workflow,
including request and image output overhead, rather than the
complete conversational pipeline.

The results are based on a single avatar and motion sequence.

## Contents

- scripts/: Benchmark and image quality evaluation code.
- results/: Experimental measurements.
- videos/: Generated videos at different resolutions.
