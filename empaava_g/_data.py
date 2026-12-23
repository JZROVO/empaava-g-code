"""Load public statistics and user-provided poses separately."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


ASSETS = Path(__file__).with_name("assets")
CFG = json.loads((ASSETS / "settings.json").read_text(encoding="utf-8"))
POSES = ("closed", "near", "relax", "round", "rest", "round_bank", "teeth")


@lru_cache(maxsize=1)
def _poses(path):
    check(path, "Set EMPAAVA_G_POSES to a local pose NPZ. See tools/prepare_poses.py.")
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in POSES:
            check(name in archive.files, f"Missing pose {name}")
            a = archive[name]
            expected = (2, 53) if name in ("round_bank", "teeth") else (53,)
            check(a.shape == expected and a.dtype.kind == "f", f"Invalid pose {name}")
            check(np.isfinite(a).all(), f"Non-finite pose {name}")
            a.flags.writeable = False
            result[name] = a
    return result


class _Values(dict):
    def __missing__(self, key):
        if key not in POSES:
            raise KeyError(key)
        return _poses(os.environ.get("EMPAAVA_G_POSES"))[key]


with np.load(ASSETS / "statistics.npz", allow_pickle=False) as archive:
    CAL = _Values(archive)
for value in CAL.values():
    value.flags.writeable = False
Z = _Values({k: CAL[k] for k in ("step", "H", "bias", "J", "gm", "ge")})
