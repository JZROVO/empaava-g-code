"""Face projection and sustained expression correction."""

import numpy as np

from ._data import Z, check


def features(data, n):
    return np.c_[data["expr"][:n, :50], data["jaw_pose"][:n]].astype(float)


def predict(x):
    return (x / Z["step"]) @ Z["H"] + Z["bias"]


def soft(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def smooth(y, sigma):
    half = int(np.ceil(sigma * 3))
    v = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    return np.convolve(np.pad(y, half, mode="edge"), v / v.sum(), mode="valid")


def episodes(d, g):
    # A shift must persist. Short, articulatory excursions pass through.
    trend = smooth(d, g["sigma_frames"])

    def widen(v):
        spread = g["spread"]
        hold = np.lib.stride_tricks.sliding_window_view(
            np.pad(v, spread, mode="edge"), 2 * spread + 1
        ).max(1)
        return smooth(hold, 1.45)

    down = widen(soft((trend - g["down"]) / 1.15))
    up = widen(soft((-trend - g["up"]) / 2.0))
    return down, up, trend


def correct(x, g, s):
    h = predict(x)
    d = h[:, 2]
    dw, up, _ = episodes(d, g)
    w = np.maximum(dw, up)
    if not np.any(w) or s["strength"] == 0:
        return x.copy()
    # Smooth only the correction, not the original articulation. Preserve a little signed curvature.
    c = s["strength"] * smooth(
        up * np.maximum(-d - s["keep_up"], 0) - dw * np.maximum(d - s["keep_down"], 0),
        0.98,
    )
    h2 = h.copy()
    h2[:, 2] += c
    # Lower eyelids and relax brow only during simultaneous wide eyes and a sustained deviation.
    blink = soft((h[:, 3:5].mean(1) - 18) / 2)
    amp = (
        s["eyes"]
        * smooth(
            np.maximum(h[:, 3:5].mean(1) - s["eye_target"], 0) * (dw + 0.42 * up), 1.6
        )
        * blink
    )
    h2[:, 3:5] -= amp[:, None]
    h2[:, 6] += amp * 0.4
    h2[:, 8] -= 0.16 * amp
    # Stronger alternative: temper unusually open vowels within the episode and restore a
    # little of this character's resting expression in directions left free by the targets.
    dg = (
        -s["peak"]
        * smooth(np.maximum(h[:, 0] - 24, 0) * w, 1.0)
        * soft((h[:, 0] - 12) / 10)
    )
    h2[:, 0] += dg
    h2[:, 5] += 0.50 * dg
    h2[:, 7] += 0.21 * dg
    neutral = s["blend"] * w[:, None]
    y = x.copy()
    y[:, :50] += neutral * (Z["rest"][:50] - x[:, :50])
    # Expression coefficients only. No jaw, rigid pose, gaze, texture, audio or timing edits.
    y[:, :50] += ((h2 - predict(y)) @ Z["ge"]) * Z["step"][:50]
    y[w == 0] = x[w == 0]
    check(
        np.isfinite(y).all()
        and abs(y[:, :50]).max() < 12
        and np.array_equal(x[:, 50:], y[:, 50:]),
        "bounds",
    )
    return y


def control(data, r, k, protocol):
    n = r["n"]
    x = features(data, n)
    data["expr"][:n, :50] = correct(x, protocol["gate"], protocol["settings"][k])[
        :, :50
    ]
    return data
