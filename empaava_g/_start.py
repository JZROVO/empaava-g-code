"""Pre-speech motion and onset smoothing."""

import wave

import numpy as np

from ._data import CFG, check
from ._geometry import ease

V = CFG["start"]


def timing(r):
    with wave.open(str(r["wav"])) as f:
        check(
            f.getnchannels() == 1
            and f.getsampwidth() == 2
            and f.getframerate() == 24000,
            "audio format",
        )
        audio = np.frombuffer(f.readframes(12000), "<i2").astype(float) / 32768
    level = np.sqrt((audio.reshape(50, -1) ** 2).mean(1))
    return window(r, level)


def window(r, level):
    p, on, off = r["seq"][0]
    mask = level > 10 ** (V["low_db"] / 20)
    active = np.flatnonzero(mask)
    if not len(active):
        return None
    # Conservative bound: stop treating speech as silence at the earlier cue.
    start = min(on, float(active[0]) / 100)
    if start < V["min_silence_s"]:
        return None
    end = min(0.40, max(on, start + V["blend_s"]))
    right = int(np.ceil(end * 25 - 1.0e-7))
    left = max(1, int(np.floor((start - V["lead_s"]) * 25 + 1.0e-7)))
    if right - left < 3:
        return None
    return start, left, right


def correct(x, rest, win):
    if win is None:
        return x.copy()
    onset, left, right = win
    check(left >= 1 and left + 2 < right < len(x) - 1, "window")
    out = x.copy()
    # Smooth the approach to two fixed original frames. Penalize early departure
    # from rest, but leave room for visible anticipation before acoustic onset.
    t = np.arange(right + 2) / 25
    out[: left + 1] = rest
    ids = np.arange(left + 1, right)
    D = np.diff(np.eye(len(t)), n=2, axis=0)
    B = D[:, ids]
    phase = ease((t[ids] - t[left]) / (t[right] - t[left]))
    guide = rest + (x[right] - rest) * phase[:, None]
    # Small local cue retains preparatory rounding, without copying the original maximum.
    w = V["early_weight"] * phase
    guide += w[:, None] * (x[ids] - guide)
    lam = V["curvature"]
    rhs = guide - out[ids] - lam * B.T @ (D @ out[: right + 2])
    out[ids] += np.linalg.solve(np.eye(len(ids)) + lam * (B.T @ B), rhs)
    check(
        np.isfinite(out).all()
        and np.max(abs(out[:, 50:])) < 0.4
        and np.max(abs(out[:, :50])) < 12,
        "bounds",
    )
    return out


def soften(y, win, phone):
    if phone == "W" or win is None:
        return y
    out = y.copy()
    _, left, right = win
    # Round vowels close rapidly after first contact. Include the following
    # three frames in the constraint so the approach can anticipate the rounding.
    stop = right + (4 if phone == "OW" else 2)
    start = max(0, left - 1)
    ix = np.arange(start + 1, stop)
    X = y[: stop + 2]
    # Carry the measured T targets with lower weight at the most abrupt point
    # of the release. Keep poses at the two boundaries fixed.
    velocity = np.diff(np.eye(len(X)), axis=0)
    curve = np.diff(velocity, axis=0)
    w = 5.0 if phone != "OW" else 5.8
    smooth = 1.35
    weight = np.ones(len(velocity)) * w
    middle = (np.arange(len(velocity)) + 0.5) / 25
    weight *= 1 + 0.65 * np.exp(-(((middle - 0.14) / 0.048) ** 2))
    M = velocity.T @ (weight[:, None] * velocity) + smooth * (curve.T @ curve)
    out[ix] += np.linalg.solve(np.eye(len(ix)) + M[np.ix_(ix, ix)], -M[ix] @ X)
    return out
