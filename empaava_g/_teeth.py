"""Sibilant contact geometry."""

import numpy as np

from . import _geometry as geom
from ._data import CAL, CFG, check
from ._geometry import ease

V = CFG["teeth"]


def correct(x, cues):
    a = weights(x, cues)
    y = x.copy()
    if not a.any():
        return y
    mix = V["settings"]["T"][1]
    p, q = CAL["teeth"]
    aim = mix * p + (1 - mix) * q
    # Retain a small amount of within-token variation rather than hold a still pose.
    aim = (
        aim
        + np.clip((geom.predict(x)[:, 0] - 0.085) * 0.10, -0.004, 0.004)[:, None]
        * geom.vec[0]
    )
    y += a[:, None] * (aim - y)
    check(
        np.isfinite(y).all()
        and abs(y[:, 50:]).max() < 0.4
        and abs(y[:, :50]).max() < 12,
        "bounds",
    )
    check(np.array_equal(y[a == 0], x[a == 0]), "outside")
    return y


def weights(x, cues):
    gain, _, pre, post = V["settings"]["T"]
    t = np.arange(len(x)) / 25.0
    a = np.zeros_like(t)
    g, w = (geom.predict(x) * 205.0).T
    for e in cues:
        if e["phone"] not in ("S", "Z"):
            continue
        i, j = e["first"], e["last"]
        # Protect already compact gestures, especially in a short voiced consonant.
        need = ease((np.mean(x[i : j + 1, 50]) - 0.038) / 0.025)
        need = max(need, ease((np.mean(g[i : j + 1]) - 14.0) / 7.0))
        support = ease((t - i / 25 + pre) / pre) * ease((j / 25 + post - t) / post)
        a = np.maximum(a, gain * need * support * (1.0 if e["acoustic"] else 0.55))
    # A seal, quiet first frame or a neighbouring round gesture must not be overwritten.
    a *= ease((g - 4.0) / 5.0) * ease((w - 95.0) / 18.0)
    a[[0, -1]] = 0
    a[a < 1.0e-6] = 0.0
    return a
