"""Continuous speech gestures around protected closures."""

import numpy as np

from ._data import Z, check
from ._face import features, predict


def smooth(v):
    v = np.clip(v, 0, 1)
    return (3.0 - 2.0 * v) * v * v


def pulse(t, c, left, right):
    return smooth(1.0 - np.abs(t - c) / np.where(t < c, left, right))


def gestures(h, ph, pauses):
    # Each event returns an additive change in aperture and width, in the
    # calibrated 205-unit eye scale. Never match text or utterance IDs.
    t = np.arange(len(h)) / 25.0
    near = lambda c: int(np.argmin(abs(t - c)))
    a = [(p["phone"], float(p["start"]), float(p["end"])) for p in ph]
    z = np.zeros(len(h))

    def window(u, v):
        return (t >= u - 1e-6) & (t <= v + 1e-6)

    for j, (p, u, v) in enumerate(a):
        if p == "IY" and any(
            abs(start - v) < 0.04 and stop - start >= 0.24 for start, stop in pauses
        ):
            # Suppress the extra peak only if the preceding transition already
            # reached a smaller opening. Release before the pause minimum.
            front = window(u - 0.085, u + 0.015)
            tail = window(u + 0.03, v + 0.045)
            if not (front.any() and tail.any()):
                continue
            base = h[front, 0].min()
            lift = h[tail, 0].max() - base
            if lift < 3.5 or base < 10:
                continue
            env = pulse(t, v - 0.009, min(v - u + 0.065, 0.22), 0.155)
            yield (
                "E",
                u,
                v,
                -np.minimum(env * min(10.0, lift + 2.8), np.maximum(0, h[:, 0] - 9)),
                1.6 * env,
            )
        if (
            p == "AW"
            and j
            and a[j - 1][0] == "HH"
            and any(
                abs(stop - a[j - 1][1]) < 0.04 and stop - start >= 0.24
                for start, stop in pauses
            )
        ):
            b = a[j - 1][1]
            if not (0.055 <= v - u <= 0.24) or h[near(u), 0] < 23:
                continue
            if h[near(b), 1] - h[near(v - 0.03), 1] > 3.5:
                continue
            # Keep K's opening peak. Leave room at the start and carry the
            # contraction through the second half, instead of clamping width.
            early = pulse(t, u - 0.082, 0.146, 0.123)
            late = pulse(t, v - 0.018, 0.145, 0.134)
            width = 4.2 * early - 6.1 * late
            yield "H", b, v, -3.9 * pulse(t, v - 0.004, 0.104, 0.108), width
        if p in ("IH", "IY") and j + 3 < len(a):
            stop, glide, rounded = a[j + 1 : j + 4]
            if (
                stop[0] not in ("T", "D")
                or glide[0] != "Y"
                or rounded[0] != "UW"
                or rounded[2] - v > 0.32
            ):
                continue
            if j + 4 < len(a) and a[j + 4][0] in ("P", "B", "M", "F", "V"):
                continue
            y = window(u, rounded[2] - 0.025)
            if y.sum() < 4 or h[y, 0].min() < 11 or np.ptp(h[y, 0]) > 6:
                continue
            bridge = (stop[1] + stop[2]) * 0.5
            dip = pulse(t, bridge, 0.091, 0.114)
            after = pulse(t, rounded[1] + 0.017, 0.095, 0.100)
            yield (
                "D",
                u,
                rounded[2],
                -4.7 * dip + 2.45 * after,
                1.45 * pulse(t, u + 0.02, 0.077, 0.083) - 0.75 * after,
            )
        if p in ("EH", "AE", "AH") and j + 3 < len(a):
            stop, asp, rounded = a[j + 1 : j + 4]
            if (
                stop[0] not in ("T", "D", "K")
                or asp[0] != "HH"
                or rounded[0] not in ("OW", "UW")
            ):
                continue
            if not (0.0 < rounded[1] - v < 0.26 and 0.0 <= asp[1] - stop[2] < 0.035):
                continue
            y = window(stop[1], asp[1] + 0.072)
            if y.sum() < 2 or h[y, 0].min() < 23 or np.ptp(h[y, 0]) > 4:
                continue
            # Reduce the aperture at the consonant transition, preserve the
            # native rounding path and leave the final seal untouched.
            dip = pulse(
                t, asp[1] + 0.003, 0.089, min(0.127, rounded[1] - asp[1] + 0.015)
            )
            yield "G", u, rounded[1], -8.2 * dip, z


def correct(x, ph, pauses, settings):
    h = predict(x)
    y = x.copy()
    target = np.zeros_like(h)
    for kind, start, end, dg, dw in gestures(h, ph, pauses):
        scale = settings["EHDG".index(kind)]
        target[:, 0] += dg * scale
        target[:, 1] += dw * scale
    if not np.any(target):
        return y
    target[:, 0] = np.clip(
        target[:, 0], -np.maximum(0, h[:, 0] - 7), np.maximum(0, 33.0 - h[:, 0])
    )
    target[:, 1] = np.clip(
        target[:, 1], -np.maximum(0, h[:, 1] - 107), np.maximum(0, 134.0 - h[:, 1])
    )
    target[:, 5] = 0.55 * target[:, 0]
    target[:, 7] = 0.29 * target[:, 0]
    target[:, 8] = 0.045 * target[:, 0]
    # One residual pass reduces coupling, especially jaw-to-width leakage.
    B = Z["gm"] @ Z["J"]
    correction = target + 0.78 * (target - target @ B)
    y[:, :51] += (correction @ Z["gm"]) * Z["step"][:51]
    check(
        np.isfinite(y).all()
        and abs(y[:, :50]).max() < 12
        and abs(y[:, 50:]).max() < 0.4
        and np.array_equal(y[:, 51:], x[:, 51:]),
        "bounds",
    )
    return y


def control(data, r, k, protocol):
    n = r["n"]
    y = correct(features(data, n), r["phones"], r["pauses"], protocol["settings"][k])
    data["expr"][:n, :50] = y[:, :50]
    data["jaw_pose"][:n, 0] = y[:, 50]
    return data
