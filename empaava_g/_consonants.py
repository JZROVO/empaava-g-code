"""F/V contact and TR protrusion in a calibrated residual basis."""

import numpy as np

from . import _geometry as geom
from ._data import CAL, check
from ._sibilant import geometry


def targets(ph):
    for i, (p, a, b) in enumerate(ph):
        if p in ("F", "V"):
            yield i, p, a, b
        elif p == "T" and i + 1 < len(ph):
            q, u, v = ph[i + 1]
            if q == "R" and abs(u - b) < 0.001:
                yield i, "TR", a, v


def mask(ph, n, cues, windows):
    keep = np.zeros(n, bool)
    keep[:3] = True
    keep[-3:] = True
    for e in cues:
        keep[e["first"] : e["last"] + 1] = True
    for p, u, v in ph:
        c = round(12.5 * (u + v))
        if p in ("UW", "OW", "W", "CH", "SH"):
            keep[c] = True
        if p in ("B", "P", "M"):
            keep[max(0, c - 3) : c + 1] = True
    return keep


def weights(x, ph, cues, windows, gain=1.0):
    g, w = geometry(x).T
    n = len(x)
    t = np.arange(n)
    keep = mask(ph, n, cues, windows)
    dist = np.minimum.reduce([abs(t - j) for j in np.flatnonzero(keep)])
    available = np.minimum(1.0, dist / 2.0)
    matrix = np.zeros((n, 4))
    for i, p, a, b in targets(ph):
        tr = p == "TR"
        c = (a + b) * 12.5 - (0.16 if tr else 0.54)
        j = round(c)
        if not 2 <= j < n - 2:
            continue
        # Move into the consonant early, peak near the acoustic centre,
        # and taper naturally toward the next vowel nucleus.
        half = min(1.35, max(0.0, (b - a) * 12.5 - 1.15))
        left = 3.35 if tr else 3.8
        right = 3.4 if tr else 3.7
        phase = np.clip((abs(t - c) - half) / np.where(t < c, left, right), 0.0, 1.0)
        pulse = 0.5 + 0.5 * np.cos(np.pi * phase)
        near = slice(max(0, j - 1), min(n, j + 2))
        aperture = np.interp(c, t, g)
        width = np.mean(w[near])
        if tr:
            # Narrow and advance a little without doubling an existing rounded pose.
            size = np.clip((width - 106.0) / 20.0, 0.0, 1.0)
            if ph[i + 2 : i + 3] and ph[i + 2][0] in ("UW", "OW", "W"):
                size *= 0.62
            delta = 12.8 * size * gain
            drop = min(6.5, max(0.0, aperture - 17.0)) * gain
            y = np.stack(
                [drop * pulse, delta * pulse, 0.0 * pulse, delta * pulse / 12.8], 1
            )
        else:
            # Most of the vertical work belongs to the lower lip.
            # Already compressed lips and transitions into a bilabial have little room.
            scale = 1.0 if p == "F" else 0.83
            drop = (
                np.clip(aperture - (11.4 if p == "F" else 12.6), 0.0, 16.5)
                * gain
                * scale
            )
            strength = scale * gain * np.clip((aperture - 8.0) / 12.0, 0.0, 1.0)
            y = np.stack(
                [drop * pulse, 1.8 * strength * pulse, strength * pulse, 0.0 * pulse], 1
            )
        matrix = np.maximum(matrix, y)
    matrix *= (0.65 * available + 0.35 * (~keep))[:, None]
    # Ease off at a protected frame; avoid violating the old opening cap.
    for i in range(4):
        matrix[:, i] = np.convolve(matrix[:, i], [0.105, 0.79, 0.105], mode="same")
    matrix *= np.minimum(1.0, dist / 1.08)[:, None]
    matrix[:, :2] = np.minimum(
        matrix[:, :2], np.maximum(0.0, np.c_[g - 10.0, w - 100.0])
    )
    matrix[:, 2] *= np.clip((g - 8.0) / 6.0, 0.0, 1.0)
    matrix[:, 3] *= np.clip((w - 100.0) / 9.0, 0.0, 1.0)
    matrix[keep | (g < 7.0)] = 0
    matrix[matrix.max(1) < 0.06] = 0.0
    return matrix


def apply(x, ph, cues, windows, gain, detail):
    mat = weights(x, ph, cues, windows, gain)
    y = x.copy()
    on = np.any(mat != 0.0, axis=1)
    # Project opening and width before adding the consonant-specific residual.
    y[on] -= mat[on, :2] @ geom.vec / 205.0
    if detail:
        bank = CAL["residual"]
        y[on] += detail * (mat[on, 2:] @ bank)
    check(
        np.max(np.abs(geometry(y) - geometry(x) + mat[:, :2])) < 0.0001,
        "projected shape",
    )
    check(
        np.isfinite(y).all()
        and np.max(abs(y[:, 50:])) < 0.4
        and np.max(abs(y[:, :50])) < 12,
        "bounds",
    )
    return y
