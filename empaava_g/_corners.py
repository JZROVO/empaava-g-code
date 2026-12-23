"""Lateral release and prominence-dependent corner correction."""

import numpy as np

from . import _geometry as geom
from ._data import CAL, CFG
from ._geometry import ease

V = CFG["release"]


def ramp(u):
    z = 0.24
    return np.where(
        u < z,
        u * u / (2 * z),
        np.where(u > 1 - z, 1 - z - (1 - u) ** 2 / (2 * z), u - z / 2),
    ) / (1 - z)


def release(path, k, retain):
    # A is a short low-pass control over the same interval.
    n = len(path)
    t = np.linspace(0.0, 1.0, n)
    if k == "A":
        g = np.arange(n)
        mat = np.exp(-0.5 * ((g[:, None] - g[None, :]) / 1.4) ** 2)
        out = (mat / mat.sum(1, keepdims=True)) @ path
    else:
        d = path[-1] - path[0]
        if d @ d < 1e-8:
            return path.copy()
        prev = np.maximum.accumulate(np.clip((path - path[0]) @ d / (d @ d), 0, 1))
        phase = np.interp(
            ramp(t),
            [0, 0.06, 0.18, 0.30, 0.40, 0.56, 0.72, 0.90, 1],
            [0, 0.078, 0.22, 0.40, 0.50, 0.61, 0.73, 0.89, 1],
        )
        # Move on the same 3D trajectory. Restore most of H's vertical aperture
        # independently so a slower lateral return need not delay closure.
        ids = np.interp(phase, prev, np.arange(n))
        lo = np.minimum(ids.astype(int), n - 2)
        out = path[lo] + (ids - lo)[:, None] * (path[lo + 1] - path[lo])
        gap = geom.predict(path)[:, 0] - geom.predict(out)[:, 0]
        out += retain * np.clip(gap, -0.036, 0.036)[:, None] * geom.vec[0]
    out[[0, -1]] = path[[0, -1]]
    return out


def intervals(r, k, w):
    # Use the measured end of the vowel, not the end of the video.
    pre, post, _, _, _ = V["styles"][k]
    for p, l, h, a, b in r["segments"]:
        if p != "UW" or h - l < 0.190:
            continue
        first = round((b - pre) * 25)
        last = min(round((b + post) * 25), r["n"] - 1)
        # Never anticipate a new labial closure through a locked frame.
        lock = np.flatnonzero(w[first : last + 1] > 0.65)
        if len(lock):
            last = first + int(lock[0])
        if last - first >= 4:
            yield first, last


def change(r, k, x, w):
    pre, post, retain, lift, narrow = V["styles"][k]
    y = x.copy()
    for i, j in intervals(r, k, w):
        y[i : j + 1] = release(x[i : j + 1], k, retain)
    t = np.arange(len(x)) / 25.0
    pred = geom.predict(x)
    for a, b, c in r["tails"]:
        # Restrict corrections to genuinely flat transitions. No spelling lookup.
        tail = (t >= b - 0.04) & (t <= c + 0.04)
        if not np.any(tail):
            continue
        severity = np.max(
            ease((0.096 - pred[tail, 0]) / 0.065) * ease((pred[tail, 1] - 0.49) / 0.075)
        )
        if severity < 0.18:
            continue
        onset = max(a - 0.066, (a + b) / 2 - 0.136)
        e = (
            ease((t - onset) / max(0.075, b - onset - 0.015))
            * ease((c + 0.140 - t) / 0.152)
            * severity
        )
        e *= np.clip(1 - 1.7 * w, 0, 1)
        room = np.clip(0.144 - pred[:, 0], 0, lift)
        excess = np.clip(pred[:, 1] - 0.471, 0, narrow)
        y += (e * room)[:, None] * geom.vec[0] - (e * excess)[:, None] * geom.vec[1]
    y[w > 0.65] = x[w > 0.65]
    return y


def blur(v):
    return np.convolve(
        np.pad(v, 2, mode="edge"), [0.06, 0.24, 0.4, 0.24, 0.06], mode="valid"
    )


def gates(r, x, w):
    n = len(x)
    t = np.arange(n) / 25.0
    gap, width = geom.predict(x).T
    allowed = (
        ease((t - 0.035) / 0.12)
        * ease((t[-1] - t - 0.035) / 0.12)
        * np.clip(1 - w * 1.9, 0, 1)
    )
    # Reserve the entire rounded movement, its release and long rounded syllable pairs.
    for p, a, b in r["seq"]:
        if p in ("UW", "OW", "IY", "Z"):
            allowed *= ease(
                np.maximum(a - 0.125 - t, t - b - (0.27 if p == "UW" else 0.120))
                / 0.083
            )
    for p, a, b in r["seq"]:
        if p in ("M", "B", "P", "V", "F"):
            allowed *= ease(np.maximum(a - 0.035 - t, t - b - 0.025) / 0.085)
    if r["rest"] is not None:
        allowed *= ease((r["rest"] - 0.04 - t) / 0.135)
    strength = np.zeros(n)
    accent = np.zeros(n)
    mass = np.zeros(n)
    for p, a, b, g in r["speech"]:
        if p in ("OW", "UW", "IY"):
            continue
        bell = ease((t - a + 0.162) / 0.152) * ease((b + 0.241 - t) / 0.176)
        strength = np.maximum(strength, bell)
        accent += bell * g
        mass += bell
    accent /= np.maximum(mass, 0.01)
    z = blur(ease((gap - 0.042) / 0.092) * ease((width - 0.487) / 0.117) * strength)
    # Fade the correction as the jaw opens, since the native droop decreases there.
    z *= 1 - 0.32 * ease((gap - 0.162) / 0.069)
    return allowed, z * allowed, accent


def design(r, x, w, before_release):
    _, gate, prom = gates(r, x, w)
    out = x.copy()
    direction = CAL["corner"]
    out += gate[:, None] * direction
    gap = geom.predict(x)[:, 0]
    raw_delta = (prom - 0.42) * 0.037
    correction = (
        blur(np.clip(raw_delta, -0.017, 0.020) * ease((gap - 0.070) / 0.080)) * gate
    )
    out += correction[:, None] * geom.vec[0]
    # Reweight only the additional vertical component inherited from the release stage.
    # The sideways narrowing and the UW release are unchanged.
    n = len(x)
    for l, h, end in r["tails"]:
        g = next(
            v
            for phone, lo, hi, v in r["speech"]
            if phone == "AY" and abs(l - lo) < 0.002
        )
        base = before_release
        t = np.arange(n) / 25.0
        mask = (t >= l - 0.075) & (t <= end + 0.145)
        uplift = change(r, "N", base, w) - change(r, "A", base, w)
        # N and A use different releases. Isolate just the projection on the two directions.
        coeff = (uplift @ np.linalg.pinv(geom.vec))[:, 0]
        factor = 0.18 + 0.82 * g
        keep = np.maximum(1.0 - ease((t - h - 0.004) / 0.115) * (0.56 * (1 - g)), 0.4)
        out -= ((1.0 - factor * keep) * np.clip(coeff, 0, 0.052) * mask * (w < 0.5))[
            :, None
        ] * geom.vec[0]
    out[w > 0.65] = x[w > 0.65]
    return out
