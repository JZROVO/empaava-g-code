"""Restore open-vowel contrast in proportion to measured prominence."""

import numpy as np

from ._data import CAL, check
from ._face import predict

DIRECTION = CAL["direction"]
RECOVERY = 0.80

OPEN = {"AE": 1.0, "AA": 0.92, "AW": 0.6, "AY": 0.53, "AH": 0.36, "EH": 0.46}


def clip(x):
    return np.clip(x, 0.0, 1.0)


def ease(x):
    t = clip(x)
    return t * t * (3 - 2 * t)


def locks(g, r):
    t = np.arange(len(g)) * 0.04
    mask = (
        (g < 5.0)
        | (t < float(r["phones"][0]["start"]) - 0.04)
        | (t >= float(r["phones"][-1]["end"]) - 0.02)
    )
    mask[:2] = True
    mask[-3:] = True
    for p in r["phones"]:
        a, b = float(p["start"]), float(p["end"])
        if p["phone"] in ("P", "B", "M"):
            mask |= (abs(t - ((a + b) * 0.5 - 0.04)) <= 0.065001) & (g <= 8.0)
            mask |= abs(t - ((a + b) * 0.5 - 0.04)) <= 0.021
        if p["phone"] in ("UW", "OW", "W", "UH", "OY", "S", "Z", "SH", "CH", "F", "V"):
            mask |= (t >= a - 0.04 - 1.0e-7) & (t < b - 0.04 - 1.0e-7)
    for a, b in r["pauses"]:
        mask |= (t >= a - 0.04) & (t <= b + 0.02)
    return mask


def propose(x, r, pair, speech):
    pre, post = pair
    g = predict(x)[:, 0]
    count = r["n"]
    ids = np.arange(count)
    t = ids * 0.04
    lock = locks(g, r)
    result = np.zeros(count)
    notes = []
    for ph, a, b, gain in speech:
        if ph not in OPEN:
            continue
        dur = b - a
        # Center on a real opening inside the aligned vowel. Preserve a diphthong's rounded tail.
        mask = (t >= a - 0.040001) & (t <= b + 0.000001)
        if ph in ("AY", "AW"):
            mask &= t <= a + 0.65 * dur
        if not mask.any():
            continue
        region = ids[mask]
        i = region[np.argmax(g[mask])]
        loss = max(0.0, pre[region].max() - post[region].max())
        size = clip((dur - 0.045) / 0.105)
        strength = OPEN[ph] * (0.68 + 0.32 * size + 0.32 * gain)
        # Give the nucleus of an audible open vowel room even at low emphasis.
        desired = min(
            max(0.0, pre[region].max() - g[i] + 1.0),
            loss * RECOVERY * strength,
            (12.0 + 7.0 * gain + 3.0 * size) * min(1.0, RECOVERY + 0.25),
            max(0.0, 49.0 - g[i]),
        )
        desired *= ease((g[i] - 9) / 12) * ease((dur - 0.035) / 0.045)
        if ph in ("AH", "EH"):
            desired *= 0.16 + 0.84 * gain
        radius = np.clip(2.6 + dur * 11.0, 3.4, 5.6)
        w = ease(1 - abs(ids - i) / radius)
        w *= ease((t - a + 0.12) / 0.10) * ease((b + 0.10 - t) / 0.10)
        if ph in ("AY", "AW"):
            w *= ease((b - t) / 0.07)
        w *= ease((g - 5.0) / 14)
        result = np.maximum(result, w * desired)
        notes.append((ph, a, b, gain, i, loss, desired))
    result[lock] = 0.0
    # Constrain added displacement at the two edges of each free interval.
    for seq in (range(1, count), range(count - 2, -1, -1)):
        inc = seq.step
        for j in seq:
            last = j - inc
            limit = 5.9 - 0.20 * max(0, g[j] - g[last])
            result[j] = min(result[j], result[last] + max(1.5, limit))
    result = np.convolve(result, [0.12, 0.76, 0.12], "same")
    result[lock] = 0.0
    result = np.minimum(result, np.maximum(0, 49.0 - g))
    result[result < 0.02] = 0
    out = x.copy()
    out[:, :50] += result[:, None] * DIRECTION
    check(
        np.array_equal(x[lock], out[lock])
        and np.isfinite(out).all()
        and np.max(abs(out[:, :50])) < 12,
        "restoration",
    )
    return out, result, notes
