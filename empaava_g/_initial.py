"""Locate the initial P burst and prepare lip closure."""

import wave

import numpy as np

from ._data import CAL, check
from ._face import predict

DIRECTION = CAL["direction"]


def release(r, wav):
    # First sustained rise near the expected P release, in 5 ms windows.
    with wave.open(str(wav)) as f:
        check(
            f.getframerate() == 24000
            and f.getsampwidth() == 2
            and f.getnchannels() == 1,
            "pcm",
        )
        audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float)
    y = audio[: len(audio) // 120 * 120].reshape(-1, 120)
    db = 10 * np.log10((np.mean(y * y, axis=1) + 1) / (np.max(abs(audio)) ** 2 + 1))
    edge = float(r["phones"][0]["end"])
    rise = np.flatnonzero((db[:-1] > -33) & (db[1:] > -35)) * 0.005
    rise = rise[(rise >= max(0, edge - 0.105)) & (rise <= min(0.245, edge + 0.035))]
    return round(float(rise[0]) if len(rise) else max(0.04, edge - 0.035), 4), bool(
        len(rise)
    )


def apply(x, r):
    out = x.copy()
    if r["phones"][0]["phone"] != "P":
        return out
    t0 = float(r["burst"])
    if not 0.065 <= t0 <= 0.23:
        return out
    g = predict(x)[:, 0]
    stop = int(np.clip(np.floor((t0 - 0.055) / 0.04 + 1.0e-7), 0, 3))
    # An adequate T closure should not be re-posed.
    if max(g[: stop + 1]) <= 1.5:
        return out
    delta = np.zeros(len(x))
    delta[: stop + 1] = np.minimum(0.0, -2.2 - g[: stop + 1])
    # Return to T without shifting the audio. Leave at least two intervals
    # for release and avoid swallowing a vowel between two P phones.
    end = stop + int(np.clip(np.floor((t0 - 0.04 * stop) / 0.04 + 0.5), 2, 3))
    end = min(end, 5)
    # If T peaks before the release, carry part of that lost excursion to
    # the release frame. Never erase the following consonant closure.
    peak = max(g[stop + 1 : end + 1])
    if end < 5 and g[end] > 3.0 and g[end] < peak:
        delta[end] = min(3.0, 0.70 * (peak - g[end]))
    for n in range(stop + 1, end):
        if g[n] <= 1.5:
            continue
        u = (n - stop) / (end - stop)
        desired = -0.65 + (max(1.0, g[end] + delta[end]) + 0.65) * u
        delta[n] = min(0.0, 0.90 * (desired - g[n]))
    delta = np.clip(delta, -24.0, 3.0)
    idx = abs(delta) > 1.0e-7
    out[idx, :50] += delta[idx, None] * DIRECTION
    check(
        np.isfinite(out).all()
        and abs(out[:, :50]).max() < 12
        and np.array_equal(out[:, 50:], x[:, 50:]),
        "scope",
    )
    check(np.array_equal(out[5:], x[5:]), "tail")
    return out
