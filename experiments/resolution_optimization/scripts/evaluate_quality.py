import os
import csv
import math
import statistics
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(os.environ["RES_EXP"])
RUN = Path(os.environ["FORMAL_RUN"])

OUT = ROOT / "results" / (
    "quality_" + RUN.name
)
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["R80", "R60", "R40"]

def load_image(path, size=None):
    with Image.open(path) as img:
        img = img.convert("RGB")

        if size is not None:
            img = img.resize(
                size,
                Image.Resampling.BILINEAR
            )

        return np.asarray(
            img, dtype=np.float64
        )

def psnr(x, y):
    mse = np.mean((x - y) ** 2)

    if mse == 0:
        return float("inf")

    return 10 * math.log10(
        255.0 ** 2 / mse
    )

def ssim(x, y):

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    scores = []

    for channel in range(3):

        a = x[:, :, channel]
        b = y[:, :, channel]

        def gf(z):
            return gaussian_filter(
                z,
                sigma=1.5,
                truncate=3.5,
                mode="reflect"
            )

        mu_a = gf(a)
        mu_b = gf(b)

        var_a = gf(a * a) - mu_a ** 2
        var_b = gf(b * b) - mu_b ** 2

        cov_ab = gf(a * b) - mu_a * mu_b

        numerator = (
            (2 * mu_a * mu_b + c1)
            * (2 * cov_ab + c2)
        )

        denominator = (
            (mu_a ** 2 + mu_b ** 2 + c1)
            * (var_a + var_b + c2)
        )

        score_map = numerator / denominator

        # Exclude the 5-pixel window boundary.
        scores.append(
            np.mean(score_map[5:-5, 5:-5])
        )

    return float(np.mean(scores))

ref_dir = RUN / "R100/repeat_01/frames"

ref_files = sorted(ref_dir.glob("*.png"))

assert len(ref_files) == 44

rows = []
summary = []

print("===== Image Quality Evaluation =====")
print("Reference:", ref_dir)
print("Frames:", len(ref_files))

for group in GROUPS:

    target_dir = RUN / group / "repeat_01/frames"

    group_rows = []

    for ref_path in ref_files:

        target_path = target_dir / ref_path.name

        ref = load_image(ref_path)

        height, width = ref.shape[:2]

        target = load_image(
            target_path,
            size=(width, height)
        )

        row = {
            "group": group,
            "frame": ref_path.stem,
            "ssim": ssim(ref, target),
            "psnr_db": psnr(ref, target),
        }

        rows.append(row)
        group_rows.append(row)

    ssim_values = [
        r["ssim"] for r in group_rows
    ]

    psnr_values = [
        r["psnr_db"] for r in group_rows
    ]

    result = {
        "group": group,
        "frames": len(group_rows),
        "mean_ssim": statistics.mean(ssim_values),
        "std_ssim": statistics.stdev(ssim_values),
        "min_ssim": min(ssim_values),
        "mean_psnr_db": statistics.mean(psnr_values),
        "std_psnr_db": statistics.stdev(psnr_values),
        "min_psnr_db": min(psnr_values),
    }

    summary.append(result)

    print(
        f"{group} | "
        f"SSIM: {result['mean_ssim']:.6f} | "
        f"PSNR: {result['mean_psnr_db']:.3f} dB",
        flush=True
    )

for filename, data in [
    ("quality_per_frame.csv", rows),
    ("quality_summary.csv", summary)
]:
    with open(OUT / filename, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

print("Results:", OUT)
