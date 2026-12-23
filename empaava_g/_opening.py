"""Reopen after a bilabial closure."""

import numpy as np

from ._data import Z, check
from ._face import predict

VOWELS = [
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
]


def windows(h, r):
    g = h[:, 0]
    for j, (p, v) in enumerate(zip(r["phones"], r["phones"][1:])):
        if p["phone"] not in ("B", "M", "P"):
            continue
        if v["phone"] not in VOWELS or float(v["start"]) - float(p["end"]) > 0.055:
            continue
        center = 0.5 * (float(p["start"]) + float(p["end"])) * 25 - 1
        idx = np.arange(
            max(0, int(np.ceil(center - 1.65))),
            min(len(g) - 1, int(np.floor(center + 1.65)) + 1),
        )
        if not len(idx):
            continue
        floor = min(g[idx])
        c = (
            int(idx[np.where(g[idx] <= min(4.0, floor + 1.7))[0][-1]])
            if floor <= 4
            else int(idx[g[idx].argmin()])
        )
        limit = min(len(g) - 1, c + 6, int(np.ceil(float(v["end"]) * 25 + 0.6)))
        peak = c
        while peak < limit and g[peak + 1] > g[peak] - 0.35:
            peak += 1
        peak = c + int(np.argmax(g[c : peak + 1]))
        a = np.maximum(0, g[c : peak + 1])
        speed = max(np.diff(a), default=0.0)
        valid = g[c] <= 4 and 3 <= peak - c <= 6 and a[-1] - a[0] >= 10 and speed > 6.0
        yield dict(
            position=j,
            word_no=int(p["word_no"]),
            phone=p["phone"],
            vowel=v["phone"],
            center=center,
            c=c,
            peak=peak,
            active=bool(valid),
            gap=float(g[c]),
            step=float(speed),
            span=float(a[-1] - a[0]),
        )


def adjust(x, r):
    h = predict(x)
    correction = np.zeros_like(h)
    for e in windows(h, r):
        if not e["active"]:
            continue
        c = e["c"]
        p = e["peak"]
        s = slice(c + 1, p)
        v = np.maximum(0, h[c : p + 1, 0])
        t = np.arange(1, p - c) / (p - c)
        # Spread displacement evenly over the existing number of frames.
        y = v[0] + (v[-1] - v[0]) * t
        y = np.clip(y, v[0] + 0.3, v[-1] - 0.2)
        out = np.clip(y - h[s, 0], -4.5, 4.5)
        correction[s, 0] = out * 0.75
    g = correction[:, 0]
    correction[:, 5] = 0.55 * g
    correction[:, 7] = 0.29 * g
    correction[:, 8] = 0.045 * g
    delta = correction + 0.78 * (correction - correction @ (Z["gm"] @ Z["J"]))
    y = x.copy()
    y[:, :51] += (delta @ Z["gm"]) * Z["step"][:51]
    check(
        np.isfinite(y).all()
        and abs(y[:, :50]).max() < 12
        and abs(y[:, 50:]).max() < 0.4
        and np.array_equal(y[:, 51:], x[:, 51:]),
        "bounds",
    )
    return y
