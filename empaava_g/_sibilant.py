"""Preserve vowel context on the approach to S/Z."""

import numpy as np

from . import _geometry as geom
from . import _teeth as teeth
from ._data import check


def geometry(x):
    return geom.predict(x) * 205.0


def selected(x, cues):
    inside = np.zeros(len(x), bool)
    keep = np.zeros_like(inside)
    guard = np.zeros_like(inside)
    w = teeth.weights(x, cues)
    for c in cues:
        if c["phone"] not in ("S", "Z"):
            continue
        p, q = c["first"], c["last"]
        keep[p : q + 1] = True
        if w[p : q + 1].max() >= 0.78 and c["acoustic"]:
            inside[p : q + 1] = True
        else:
            guard[max(0, p - 1) : q + 2] = True
    return inside, keep, guard, w


def support(x, cues):
    core, all_core, guard, w = selected(x, cues)
    g, b = geometry(x).T
    distance = np.full(len(x), 100)
    frames = np.arange(len(x))
    for j in np.flatnonzero(core):
        distance = np.minimum(distance, abs(frames - j))
    free = (distance <= 5) & (g >= 7.0) & (b >= 99.0) & ~guard
    free[:2] = False
    free[-2:] = False
    return core, all_core, w, free


def adjust(x, cues, width, amount, penalty):
    t = teeth.correct(x, cues)
    core, all_core, w, free = support(x, cues)
    if not core.any():
        return t
    gl, wl = geometry(x).T
    gt, wt = geometry(t).T
    # Only restore width displaced by T. Keep a bounded range of the source opening.
    dw = width * (wl - wt)
    dg = amount * np.clip(gl - 28.0, -9.0, 7.0) * w
    dg = np.minimum(dg, np.maximum(0.0, gl - gt))
    dg = np.maximum(dg, np.minimum(0.0, 10.0 - gt))
    delta = np.c_[dg, dw] @ geom.vec / 205.0
    y = t.copy()
    active = free & (w > 0)
    y[active] += delta[active]
    if penalty > 0:
        # Fitting the full trajectory gives a smooth approach even when the original moves
        # in the opposite direction. The central consonant frames are equality constraints.
        ids = np.flatnonzero(free & ~all_core)
        if len(ids):
            D = np.diff(np.eye(len(x)), n=2, axis=0)
            A = D[:, ids]
            anchor = np.where(w[ids] == 0, 4.0, 1.0)
            shift = np.linalg.solve(
                np.diag(anchor) + penalty * A.T @ A, -penalty * A.T @ (D @ y)
            )
            # Bound the compensation near a protected neighbour.
            dg, dw = (shift @ geom.proj[:-1] * 205.0).T
            scale = np.maximum.reduce(
                [
                    np.ones(len(ids)),
                    abs(dg) / 4.5,
                    abs(dw) / 4.0,
                    abs(shift[:, 50]) / 0.024,
                ]
            )
            y[ids] += shift / scale[:, None]
    check(np.array_equal(y[~free], t[~free]), "unchanged outside correction")
    check(
        np.isfinite(y).all()
        and np.max(abs(y[:, 50:])) < 0.4
        and np.max(abs(y[:, :50])) < 12,
        "limits",
    )
    return y
