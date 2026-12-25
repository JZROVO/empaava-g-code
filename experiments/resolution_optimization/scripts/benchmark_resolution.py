import os
import json
import time
import csv
import statistics
import urllib.request
import argparse
import random
from pathlib import Path
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=1)
parser.add_argument("--warmup", type=int, default=5)
args = parser.parse_args()

ROOT = Path(os.environ["RES_EXP"])
GS_ROOT = Path(os.environ["GS_ROOT"])
PORT = os.environ.get("GAUSSIAN_PORT", "8792")

URL = f"http://127.0.0.1:{PORT}/render_frame"

POINT_PATH = GS_ROOT / "media/306/point_cloud.ply"
MOTION_PATH = ROOT / "inputs/flame_motion.npz"
CAMERA_PATH = ROOT / "inputs/camera.json"

RESOLUTIONS = [
    ("R100", 550, 802),
    ("R80", 440, 642),
    ("R60", 330, 482),
    ("R40", 220, 320),
]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT = ROOT / "results" / RUN_ID
OUT.mkdir(parents=True, exist_ok=False)

for path in [POINT_PATH, MOTION_PATH, CAMERA_PATH]:
    if not path.is_file():
        raise FileNotFoundError(path)

def render(frame, width, height, output):
    payload = {
        "point_path": str(POINT_PATH),
        "motion_path": str(MOTION_PATH),
        "camera_json": str(CAMERA_PATH),
        "output_image": str(output),
        "frame": frame,
        "width": width,
        "height": height,
    }

    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()

    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.loads(response.read())

    elapsed = time.perf_counter() - start

    if not output.is_file():
        raise RuntimeError(f"Missing image: {output}")

    if result.get("width") != width:
        raise RuntimeError("Unexpected image width")

    if result.get("height") != height:
        raise RuntimeError("Unexpected image height")

    return elapsed, result

def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (
        values[hi] - values[lo]
    ) * (index - lo)

print("===== Resolution Benchmark =====")
print("Run ID:", RUN_ID)
print("Repeats:", args.repeats)
print("Warm-up:", args.warmup)

# Initial probe: load the fixed motion and obtain frame count.
_, probe = render(
    0, 550, 802, OUT / "probe.png"
)

FRAME_COUNT = int(probe["frame_count"])
assert FRAME_COUNT > 0

print("Frame count:", FRAME_COUNT)

rows = []
frame_rows = []
rng = random.Random(42)

for repeat in range(args.repeats):

    order = RESOLUTIONS.copy()
    rng.shuffle(order)

    for name, width, height in order:

        group = OUT / name / f"repeat_{repeat + 1:02d}"
        frames = group / "frames"
        frames.mkdir(parents=True)

        print(
            f"\n[{name}] {width}x{height} "
            f"Repeat {repeat + 1}/{args.repeats}",
            flush=True
        )

        # Warm-up: excluded from measured latency.
        for i in range(args.warmup):
            render(
                i % FRAME_COUNT,
                width,
                height,
                group / "warmup.png"
            )

        times = []
        start = time.perf_counter()

        for frame in range(FRAME_COUNT):

            elapsed, result = render(
                frame,
                width,
                height,
                frames / f"{frame:06d}.png"
            )

            times.append(elapsed)

            frame_rows.append({
                "group": name,
                "repeat": repeat + 1,
                "frame": frame,
                "latency_ms": elapsed * 1000,
            })

        total = time.perf_counter() - start

        row = {
            "group": name,
            "repeat": repeat + 1,
            "width": width,
            "height": height,
            "pixels": width * height,
            "frames": FRAME_COUNT,
            "total_s": total,
            "mean_ms": statistics.mean(times) * 1000,
            "median_ms": statistics.median(times) * 1000,
            "p95_ms": percentile(times, 0.95) * 1000,
            "first_frame_ms": times[0] * 1000,
            "fps": FRAME_COUNT / total,
            "png_size_mb": sum(
                p.stat().st_size
                for p in frames.glob("*.png")
            ) / 1024**2,
        }

        rows.append(row)

        print(
            f"Total: {total:.3f}s | "
            f"Mean: {row['mean_ms']:.2f}ms | "
            f"FPS: {row['fps']:.2f}",
            flush=True
        )

        # Save after every completed group.
        for filename, data in [
            ("metrics.csv", rows),
            ("frame_times.csv", frame_rows),
        ]:
            with open(OUT / filename, "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(data[0])
                )
                writer.writeheader()
                writer.writerows(data)

print("\n===== Summary =====")

baseline = statistics.mean(
    r["total_s"] for r in rows
    if r["group"] == "R100"
)

for name, width, height in RESOLUTIONS:

    selected = [
        r for r in rows if r["group"] == name
    ]

    mean_time = statistics.mean(
        r["total_s"] for r in selected
    )

    fps = statistics.mean(
        r["fps"] for r in selected
    )

    reduction = (1 - mean_time / baseline) * 100

    print(
        f"{name:5s} | {width:4d}x{height:<4d} | "
        f"{mean_time:7.3f}s | "
        f"{fps:6.2f} FPS | "
        f"Reduction: {reduction:6.2f}%"
    )

print("\nResults:", OUT)
