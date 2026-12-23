"""Soft upper bound on opening and extreme rounding."""

import numpy as np

from . import _geometry as geom
from ._data import CFG
from ._geometry import ease

V = CFG["cap"]


def neutral():
    return 0.55 * geom.anchor("relax") + 0.45 * geom.anchor("near")


def lead(x, win, strength):
    # Reference changes are detected from motion only. No spelling or phone lookup.
    if win is None or len(x) < 17:
        return x.copy()
    g, w = (geom.predict(x) * V["scale"]).T
    v = np.linalg.norm(np.diff(np.c_[g[:13], w[:13]], axis=0), axis=1)
    gate = float(ease((max(v) - 2.95) / 1.45))
    if gate == 0:
        return x.copy()
    # If the mouth closes, hold that pose rather than smooth through it.
    stop = 15
    ids = np.arange(1, stop)
    ids = ids[(g[ids] > 0.5) & (np.maximum.accumulate(g)[ids] - g[ids] < 4.0)]
    if not len(ids):
        return x.copy()
    D = np.diff(np.eye(stop + 2), axis=0)
    B = np.diff(D, axis=0)
    H = strength * gate * (B.T @ B + 0.58 * D.T @ D)
    y = x.copy()
    y[ids] += np.linalg.solve(
        np.eye(len(ids)) + H[np.ix_(ids, ids)], -H[ids] @ x[: stop + 2]
    )
    # Anticipate fast horizontal expansion using a fraction of the
    # upcoming two frames, preserving the time of the vertical opening.
    expansion = np.maximum(w[ids + 2] - w[ids] - 4.0, 0)
    shift = gate * np.minimum(expansion * 0.32, 2.7) * ease((stop - ids) / 4.0)
    y[ids] += shift[:, None] * geom.vec[1] / V["scale"]
    return y


def threshold(y, params):
    # A large jaw excursion and a visibly open mouth must coincide to
    # receive the lower threshold. A smaller jaw keeps the normal range.
    residual = y[:, 50] - geom.predict(y)[:, 0] * geom.vec[0, 50]
    return params["knee"] - params["jaw"] * ease((residual - 0.026) / 0.040)


def shape(y, params):
    # All scalars in canonical units (205 times interocular ratio), not rendered pixels.
    scale = V["scale"]
    g, w = (geom.predict(y) * scale).T
    z = np.maximum(0, g - threshold(y, params))
    # Positive slope preserves contrast within a large vowel. No clipping plateau.
    weight = 1 - params["slope"]
    span = params["span"]
    reduce = weight * (z + span * np.expm1(-z / span))
    if params["shoulder"] and np.any(reduce > 0):
        # Carry part of a peak's correction over its shoulders. Preserve the
        # local variation between adjacent large vowels and protect closures.
        padded = np.pad(reduce, 4, mode="edge")
        envelope = np.maximum.reduce(
            [
                padded[j : j + len(g)] * np.exp(-0.5 * ((j - 4) / 3.8) ** 2)
                for j in range(9)
            ]
        )
        allowed = 0.40 * np.maximum(g - 13.0, 0)
        reduce += params["shoulder"] * np.minimum(allowed, envelope - reduce)
    # Avoid lifting the lips near a consonant closure. Recover the same predicted
    # aperture after moving the whole expression out of the pursed pose.
    h = np.maximum(0, params["start_width"] - w)
    add = params["release"] * h * h / (h + 3.0) * ease((g - 6.0) / 9.0)
    ref = neutral()
    refwidth = geom.predict(ref)[1] * scale
    mix = np.clip(add / np.maximum(refwidth - w, 1.0), 0, 0.76)
    out = y + mix[:, None] * (ref - y)
    out += ((g - reduce) / scale - geom.predict(out)[:, 0])[:, None] * geom.vec[0]
    out[(add == 0) & (reduce == 0)] = y[(add == 0) & (reduce == 0)]
    return out
