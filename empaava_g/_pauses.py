"""Detect and soften silent intervals."""

import wave

import numpy as np

from ._data import check


def detect(wav, ph):
    with wave.open(str(wav)) as w:
        check(
            w.getnchannels() == 1
            and w.getsampwidth() == 2
            and w.getframerate() == 24000,
            "WAV",
        )
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
    e = np.sqrt(np.mean(np.pad(x, (0, -len(x) % 240)).reshape(-1, 240) ** 2, 1))
    check(e.max() > 0, "empty signal")
    events = []
    for a, b in zip(ph, ph[1:]):
        u, v = round(float(a["end"]) * 100), round(float(b["start"]) * 100)
        if a["word_no"] == b["word_no"] or v - u < 25:
            continue
        if len(e[u + 8 : v - 8]) == 0 or max(e[u + 8 : v - 8]) >= e.max() * 10 ** (
            -32 / 20
        ):
            continue
        events.append([u / 100, v / 100])
    return events


def smooth(z):
    s = np.clip(z, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def window(t, a, b, eye=False):
    span = b - a
    attack = min(span * 0.54, 0.235)
    release = min(span * 0.59, 0.28)
    # A gentle lead in the eyes; do not extend the lip control past the next onset.
    if eye:
        return smooth((t - a + 0.085) / (attack + 0.045)) * smooth(
            (b + 0.11 - t) / (release + 0.09)
        )
    return smooth((t - a + 0.075) / (attack + 0.045)) * smooth(
        (b + 0.025 - t) / (release + 0.025)
    )


def predict(x, z):
    return (x / z["step"]) @ z["H"] + z["bias"]


def adjust(x, events, settings, z):
    lip, eye, neutral, opening, eyetarget = settings
    timeline = np.arange(len(x)) / 25
    y = x.copy()
    gm, ge = z["gm"], z["ge"]
    for a, b in events:
        wh = window(timeline, a, b)[:, None]
        we = window(timeline, a, b, True)[:, None]
        h = predict(x, z)
        # Scale down gradually if the jaw is already at rest. Use one neutral prior, not phoneme labels.
        activated = smooth((np.median(h[(timeline >= a) & (timeline < b), 0]) - 5) / 14)
        if lip:
            target = h.copy()
            target[:, 0] = np.minimum(h[:, 0], opening)
            target[:, 1] = h[:, 1] + np.clip((118 - h[:, 1]) * 0.78, -18, 7)
            target[:, 2] = h[:, 2] + np.clip((-0.65 - h[:, 2]) * 0.94, -8, 5)
            g = target[:, 0] - h[:, 0]
            target[:, 5] = h[:, 5] + g * 0.55
            target[:, 7] = h[:, 7] + g * 0.20
            target[:, 8] = h[:, 8] + g * 0.045
            start = x * (1 - neutral) + neutral * z["rest"]
            delta = target - predict(start, z)
            desired = start.copy()
            desired[:, :51] += (delta @ gm) * z["step"][:51]
            y += activated * wh * lip * (desired - x)
        if eye:
            # Follow the measured left/right difference instead of forcing perfect symmetry.
            shown = predict(y, z)
            de = np.zeros_like(h)
            amp = np.clip(h[:, 3:5].mean(axis=1) - eyetarget * 60, 0, 4.8)
            de[:, 3:5] = -amp[:, None] - (shown[:, 3:5] - h[:, 3:5])
            de[:, 6] = amp * 0.38
            de[:, 8] = -amp * 0.14
            y[:, :50] += we * eye * (de @ ge) * z["step"][:50]
    check(
        np.isfinite(y).all()
        and abs(y[:, 50:]).max() < 0.4
        and abs(y[:, :50]).max() < 12,
        "bounds",
    )
    return y


def edges(x, y, r, events, k, z):
    """Release mouth opening ahead of corner tension and eye widening."""
    t = np.arange(len(x)) / 25.0
    first = float(r["phones"][0]["start"])
    neutral = z["rest"]
    h = predict(x, z)
    guard = np.zeros(len(t))
    if first >= 0.065 and h[0, 0] > 17:
        end = min(first + 0.095, float(r["phones"][1]["end"]) - 0.04)
        gain = smooth((end - t) / max(end, 0.04))[:, None]
        base = x * 0.24 + 0.76 * neutral
        aim = h.copy()
        aim[:, 0] = np.minimum(h[:, 0], 5.0)
        aim[:, 1] = 0.22 * h[:, 1] + 0.78 * 118
        aim[:, 2] = -0.5
        aim[:, 5] += 0.55 * (aim[:, 0] - h[:, 0])
        aim[:, 7] += 0.20 * (aim[:, 0] - h[:, 0])
        aim[:, 3:5] = 19.6
        base[:, :51] += ((aim - predict(base, z)) @ z["gm"]) * z["step"][:51]
        y += (base - x) * gain
        guard = smooth((first + 0.37 - t) / 0.22)
    for a, b in events:
        guard = np.maximum(
            guard, smooth((t - a + 0.24) / 0.21) * smooth((b + 0.27 - t) / 0.21)
        )
    # Local, gradual release, conditional on measured parameter response.
    p = predict(y, z)
    residual = np.zeros_like(h)
    strength = 0.86 if k == "X" else 0.98
    residual[:, 2] = -strength * np.maximum(p[:, 2] - 0.2, 0) * guard
    residual[:, 1] = -np.maximum(p[:, 1] - 126, 0) * guard * 0.58
    residual[:, 0] = -np.maximum(p[:, 0] - 26, 0) * guard * (0.16 if k == "X" else 0.34)
    residual[:, 3:5] = 0
    y[:, :51] += (residual @ z["gm"]) * z["step"][:51]
    p = predict(y, z)
    amp = np.maximum(p[:, 3:5].mean(1) - (20.6 if k == "X" else 20.85), 0) * guard
    de = np.zeros_like(h)
    de[:, 3:5] = -amp[:, None]
    de[:, 6] = amp * 0.38
    de[:, 8] = -amp * 0.14
    y[:, :50] += (de @ z["ge"]) * z["step"][:50]
    check(
        np.isfinite(y).all()
        and abs(y[:, 50:]).max() < 0.4
        and abs(y[:, :50]).max() < 12,
        "bounds",
    )
    return y
