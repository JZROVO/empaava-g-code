"""Calibrated aperture/width proxy and constrained temporal solver."""

import numpy as np

from ._data import CAL, CFG, check

S = CFG["solver"]
kernel = CAL["kernel"]
proj = CAL["proj"]
vec = CAL["vec"]


def anchor(name):
    return CAL[name]


def blur(x):
    # Symmetric kernel at 25 fps, extend the endpoints. No shift of the audio clock.
    p = np.pad(x, [(3, 3)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return sum(c * p[j : j + len(x)] for j, c in enumerate(kernel))


def solve(target, importance, locked):
    """Banded solve for position fidelity + squared velocity + squared acceleration."""
    n = len(target)
    u, v = S["velocity"], S["acceleration"]
    d = importance.copy()
    b = np.full(n - 1, -u)
    c = np.full(n - 2, v)
    d[:-1] += u
    d[1:] += u
    d[:-2] += v
    d[1:-1] += 4 * v
    d[2:] += v
    b[:-1] -= 2 * v
    b[1:] -= 2 * v
    rhs = importance[:, None] * target
    for off, diag in [(1, b), (2, c)]:
        rhs[off:] -= (diag * locked[:-off])[:, None] * target[:-off]
        rhs[:-off] -= (diag * locked[off:])[:, None] * target[off:]
        diag[locked[:-off] | locked[off:]] = 0.0
    d[locked] = 1.0
    rhs[locked] = target[locked]
    for j in range(n - 1):
        f = b[j] / d[j]
        d[j + 1] -= f * b[j]
        rhs[j + 1] -= f * rhs[j]
        if j < n - 2:
            g = c[j] / d[j]
            b[j + 1] -= g * b[j]
            d[j + 2] -= g * c[j]
            rhs[j + 2] -= g * rhs[j]
    for j in range(n - 1, -1, -1):
        if j < n - 2:
            rhs[j] -= c[j] * rhs[j + 2]
        if j < n - 1:
            rhs[j] -= b[j] * rhs[j + 1]
        rhs[j] /= d[j]
    return rhs


def ease(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def predict(x):
    return x @ proj[:-1] + proj[-1]


def narrow(x, w, gain=1):
    gap, width = predict(x).T
    d = np.clip(width - 0.626, 0, 0.174) * (0.78 * gain) * ease((width - 0.613) / 0.105)
    d *= np.clip(1 - w * 1.8, 0.0, 1.0)
    # Preserve vertical clearance. Mildly reopen previously stretched segments.
    return x + (d[:, None] * (0.07 * vec[0] - vec[1]))


def design(r, a, w):
    n = r["n"]
    t = np.arange(n) / 25
    locked = w > 0.65
    x = narrow(a[:n].astype(float), w, 1.0)
    rounded, near, rest = [anchor(name) for name in ("round", "near", "relax")]
    W = np.zeros((n, 4))
    # Asymmetric time courses with a localized peak and articulatory release.
    for phone, l, h in r["cues"]:
        dur = h - l
        idx = {"UW": 0, "OW": 0, "W": 0, "IY": 1, "Z": 2}[phone]
        left, right = {
            "UW": (0.29, 0.68),
            "OW": (0.57, 0.74),
            "W": (0.26, 0.5),
            "IY": (0.24, 0.54),
            "Z": (0.34, 0.65),
        }[phone]
        rise, fall = (0.137, 0.144)
        u = t + 0.044
        p = ease((u - l - dur * left + rise) / rise) * ease(
            (h - u - dur * (1 - right) + fall) / fall
        )
        force = {"W": 0.77, "UW": 0.996, "OW": 0.986, "IY": 0.977, "Z": 0.91}[phone]
        scale = np.interp(dur, [0.05, 0.155], [0.72, 1])
        W[:, idx] = np.maximum(W[:, idx], p * force * scale)
    if r["rest"] is not None:
        # Crossfade directly into rest instead of bouncing via the original pose.
        g = ease((t - r["rest"] + 0.058) / 0.185)
        W[:, 3] = g * 0.96
        W[:, :3] *= 1 - g[:, None]
    W /= np.maximum(1.0, W.sum(axis=1, keepdims=True))
    W *= np.clip(1 - 1.72 * w, 0, 1)[:, None]
    total = W.sum(1)
    z = near - 0.054 * vec[1] - 0.020 * vec[0]
    iy = near + 0.037 * vec[1] + 0.003 * vec[0]
    aim = x * (1 - total[:, None]) + W @ np.stack([rounded, iy, z, rest])
    # Restore the release following B/P/M and retain a small dynamic opening component.
    pulse = np.zeros(n)
    for f, _, span in r["seals"]:
        pulse = np.maximum(
            pulse,
            np.interp(np.arange(n) - f, [0.7, 2.45, 4.5], [0, 1, 0], left=0, right=0),
        )
    gap = predict(aim)[:, 0]
    lift = np.clip(0.18 - gap, 0, 0.105) * pulse * (1 - 0.66 * total)
    retained = predict(x)[:, 0] - predict(blur(blur(blur(x))))[:, 0]
    delta = lift + 0.36 * W[:, 0] * np.clip(retained, -0.048, 0.062)
    delta[locked] = 0.0
    aim += delta[:, None] * vec[0]
    # Fit high-curvature targets more closely only during labial gestures.
    strength = 1.35 + 4.9 * total**3 + 4.2 * pulse + 1.9 * w
    out = solve(aim, strength, locked)
    check(np.array_equal(out[locked], a[:n][locked]), "contact")
    return out
