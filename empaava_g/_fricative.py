"""Labiodental approach before a vowel."""

import numpy as np

from . import _geometry as geom
from ._data import CFG
from ._geometry import ease

V = CFG["fricative"]


def correct(x, r):
    t = np.arange(len(x)) / 25
    residual = np.zeros_like(t)
    gap = geom.predict(x)[:, 0]
    for l, h in r["points"]:
        c = (l + h) / 2 + V["lag"] * 0.5
        # Smooth onset and slightly longer release. Preserve the existing vowel trajectory outside this window.
        dt = t - c
        reach = np.clip(0.12 + 0.25 * (h - l), 0.13, 0.16)
        weight = ease((dt + reach) / (reach - 0.017)) * ease((0.185 - dt) / 0.165)
        depth = np.clip(gap - V["floor"], 0, 0.118)
        residual = np.maximum(residual, weight * depth)
    # Limit high-frequency changes without changing previously established lip seals.
    residual = V["gain"]["L"] * np.convolve(
        np.pad(residual, 2), [0.07, 0.24, 0.38, 0.24, 0.07], mode="valid"
    )
    residual = np.minimum(residual, np.maximum(0, gap - 0.017))
    for f, ph, dur in r["seals"]:
        residual *= ease((np.abs(t * 25 - f) - 1.5) / 2)
    return x - residual[:, None] * geom.vec[0]
