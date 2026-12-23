"""Reduce persistent expressions while preserving round sounds."""

import numpy as np

from . import _face as face
from ._data import Z, check
from ._face import predict


def filter_expression(x, r, limits, diagnostics=False):
    h = predict(x)
    gap, width, drop = h[:, :3].T
    eye = h[:, 3:5].mean(1)
    blur = face.smooth
    gate = face.soft
    t = np.arange(len(x)) / 25
    rest, high, _ = np.asarray(limits["pooled"])
    # Wider vowels and mobile lips must not be mistaken for a persistent held grin.
    raised = gate((-blur(drop, 3.0) + 0.5) / 2.9)
    wide = gate((blur(width, 3.0) - rest[1] - 2.0) / 6.0)
    held = gate((blur(gap, 3.0) - 12.0) / 9.0)
    activity = blur(wide * (0.5 * raised + 0.5 * held), 1.4) * gate(
        (blur(width, 5.0) - rest[1] - 1.8) / 6.5
    )
    protect = gate((gap - 4.0) / 7.0)
    front = np.zeros(len(x))
    for q in r["phones"]:
        p = q["phone"]
        start = float(q["start"]) - 0.04
        end = float(q["end"]) - 0.04
        a = gate((t - start + 0.065) / 0.065) * gate((end - t + 0.065) / 0.065)
        if p in ("B", "M", "P", "OW", "UW", "W", "AW", "OY", "UH"):
            protect *= 1 - a
        if p in ("IY", "IH", "EY"):
            front = np.maximum(front, a)
    for start, end in r["pauses"]:
        protect *= gate(np.maximum(start - t, t - end) / 0.08)
    protect *= gate((t - float(r["phones"][0]["start"]) + 0.06) / 0.08) * gate(
        (float(r["phones"][-1]["end"]) - t) / 0.12
    )
    wlim = (1 - front) * limits["by_group"]["other"][1] + front * limits["by_group"][
        "front"
    ][1]
    upper = blur(np.maximum(width - wlim, 0), 0.95)
    extra = blur(np.maximum(gap - high[0], 0), 0.9)
    delta = np.zeros_like(h)
    # Low-frequency bias only. Keep part of the smile, especially on front vowels.
    pull = (
        activity
        * np.minimum(9.0, np.maximum(0.0, blur(width, 2.0) - rest[1] + 1.5))
        * (1 - 0.36 * front)
    )
    delta[:, 1] -= 0.70 * pull
    delta[:, 2] += activity * np.clip(-blur(drop, 1.0) - 0.6, 0, 2.7) * 0.52
    delta[:, 1] -= 0.82 * upper
    delta[:, 0] -= 0.68 * extra
    delta[:, 5] = 0.50 * delta[:, 0]
    delta[:, 7] = 0.27 * delta[:, 0]
    delta[:, 1] = np.maximum(delta[:, 1], -np.clip(width - rest[1] + 0.6, 0, 7.5))
    delta[:, :] *= protect[:, None]
    blend = np.zeros(len(h))
    # Coordinate the raised cheek and lid along the face response Jacobian.
    # Require a sustained eye opening or a simultaneous smile, suppress changes during blinks.
    stare = gate((blur(eye, 3.0) - 21.45) / 1.22)
    risk = blur(np.maximum(activity, stare * gate((blur(width, 2.0) - 117) / 7.0)), 1.5)
    amp = gate((eye - 18) / 2) * risk * blur(np.clip(eye - 20.1, 0, 3.2), 1.35) * 0.75
    delta[:, 3:5] -= amp[:, None]
    delta[:, 6] += 0.36 * amp
    delta[:, 8] += 0.115 * (-delta[:, 1]) - 0.15 * amp
    blend = 0.15 * activity * protect
    y = x.copy()
    y[:, :50] += blend[:, None] * (Z["rest"][:50] - x[:, :50])
    raw = h + delta - predict(y)
    corr = raw @ Z["ge"]
    corr += 0.85 * (raw - corr @ Z["J"][:50]) @ Z["ge"]
    y[:, :50] += corr * Z["step"][:50]
    # Preserve protected closures and round sounds in the prediction space as well.
    protected = protect == 0
    basis = Z["H"][:50, :3]
    deviation = (predict(y) - h)[protected, :3]
    y[protected, :50] -= (deviation @ np.linalg.pinv(basis)) * Z["step"][:50]
    idle = (np.max(abs(delta), axis=1) == 0) & (blend == 0)
    y[idle] = x[idle]
    check(
        np.isfinite(y).all()
        and np.array_equal(y[:, 50:], x[:, 50:])
        and abs(y[:, :50]).max() < 12,
        "expression only",
    )
    if diagnostics:
        return y, np.c_[
            activity, protect, delta[:, 1], delta[:, 0], delta[:, 3], delta[:, 8]
        ]
    return y
