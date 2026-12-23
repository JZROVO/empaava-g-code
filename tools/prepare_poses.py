"""Extract only the selected pose vectors from an authorized local B0 input."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    single = ("closed", "near", "relax", "round", "rest")
    pairs = ("round_bank", "teeth")
    for key in single + pairs:
        parser.add_argument("--" + key.replace("_", "-"), type=int, required=True,
                            nargs=2 if key in pairs else None, metavar="FRAME")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("Output must end in .npz")
    with np.load(args.motion, allow_pickle=False) as archive:
        expr, jaw = archive["expr"], archive["jaw_pose"]
    if expr.ndim != 2 or expr.shape[1] < 50 or jaw.shape != (len(expr), 3):
        parser.error("Expected expr (T, >=50) and jaw_pose (T, 3)")
    if expr.dtype.kind != "f" or jaw.dtype.kind != "f":
        parser.error("Expected floating-point motion")
    poses = {}
    for key in single + pairs:
        index = getattr(args, key)
        if np.any(np.asarray(index) < 0) or np.any(np.asarray(index) >= len(expr)):
            parser.error(f"Frame out of range for {key}")
        a = np.concatenate((expr[index, :50], jaw[index]), axis=-1)
        if not np.isfinite(a).all():
            parser.error(f"Non-finite pose {key}")
        poses[key] = a.astype(np.float32 if key == "closed" else np.float64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **poses)
    print("Saved local poses", args.output)


if __name__ == "__main__":
    main()
