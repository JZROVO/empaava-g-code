"""Generate the contact envelope and adjacent-phone transitions."""

import numpy as np

from ._data import CAL, CFG, check

U = CFG["trajectory"]


def trajectory(r, src):
    n = r["n"]
    t = np.arange(n) / 25
    x = src.astype("f")
    check(n <= len(x) <= n + 4, "frame count")
    v = np.array(U["projection"])
    # The same 40 ms delay used by the earlier speech controls. Ease back at releases.
    a = x[np.maximum(0, np.arange(len(x)) - U["delay"])].copy()
    w = np.zeros(n)
    release = np.zeros(n)
    for frame, p, duration in r["seals"]:
        span = np.clip(duration / 100, 0.65, 1.2)
        u = (np.arange(n) - frame) / span
        g = 0.88 if p in ["P", "B"] else 0.74
        w = np.maximum(
            w,
            g
            * np.interp(
                u,
                [-3, -2, -1, -0.35, 0.35, 1, 2, 3],
                [0, 0.17, 0.68, 1, 1, 0.60, 0.13, 0],
            ),
        )
        release = np.maximum(release, np.interp(u, [0, 1.5, 2.5, 4], [0, 1, 0.65, 0]))
    closed = CAL["closed"]
    a[:n] = ((1 - release[:, None]) * a[:n] + release[:, None] * x[:n]) * (
        1 - w[:, None]
    ) + w[:, None] * closed
    h = (0.18 - 0.12 * w[1:-1])[:, None]
    a[1 : n - 1] = a[1 : n - 1] + h * (a[: n - 2] + a[2:n] - 2 * a[1 : n - 1])
    pred = np.c_[a[:n, :50], 10 * a[:n, 50:]].astype(float) @ v[:-1] + v[-1]
    # Same five-sample templates, taper and protected peak rule as the learned template.
    d = np.zeros(n)
    mass = np.zeros(n)
    for l, u, key in r["events"]:
        j, k = np.searchsorted(t, [l - 0.035, u + 0.035])
        tx = t[j:k]
        weight = np.interp(tx, [l - 0.035, l + 0.02, u - 0.02, u + 0.035], [0, 1, 1, 0])
        curve = np.interp(tx, np.linspace(l, u, 5), U["curves"][key])
        d[j:k] += weight * (curve - pred[j:k])
        mass[j:k] += weight
    cap = U["opening_clip"]
    z = np.convolve(
        np.clip(0.95 * d / np.maximum(1.0, mass), -cap, cap),
        [0.15, 0.70, 0.15],
        mode="same",
    )
    lo, hi = np.percentile(pred[5:-5], [80, 95])
    p = np.clip((pred - lo) / max(hi - lo, 1e-6), 0, 1)
    keep = np.convolve(p * p * (3 - 2 * p), [0.18, 0.64, 0.18], mode="same")
    gate = (
        np.minimum(1, np.minimum(t, t[-1] - t) / 0.12)
        * np.clip((pred - 0.025) / 0.055, 0, 1)
        * np.clip(1 - 2 * w, 0, 1)
    )
    z = np.round(gate * z * np.where(z < 0, 1 - U["peak_keep"] * keep, 1), 5)
    a[:n, :50] = a[:n, :50] + z[:, None] * np.asarray(U["gain"])
    check(np.isfinite(a).all() and np.max(abs(z)) <= cap, "bounded")
    return a, w, z
