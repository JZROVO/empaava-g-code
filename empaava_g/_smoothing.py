"""Regularize acceleration between articulatory anchors."""

import numpy as np

from ._data import Z, check
from ._face import predict


def smooth(m, x, r, lam):
    # Optimize the complete aperture curve against the proposed transfer.
    # Preserve bilabial closure and pauses as hard equality constraints.
    n = len(m)
    t = np.arange(n) / 25
    a, b = predict(m), predict(x)
    lock = (
        (a[:, 0] <= 5)
        | (t <= float(r["phones"][0]["start"]) - 0.06)
        | (t >= float(r["phones"][-1]["end"]))
    )
    importance = np.ones(n)
    for s, e in r["pauses"]:
        lock |= (t >= s) & (t <= e - 0.045)
    for p in r["phones"]:
        mid = (float(p["start"]) + float(p["end"])) / 2 - 0.04
        if p["phone"] in ["P", "M", "B", "HH"]:
            lock |= abs(t - mid) <= 0.020001
        if p["phone"] in ["AW", "UW", "OW", "Y"]:
            importance += 4 * np.exp(-0.5 * ((t - mid) / 0.07) ** 2)
    D = np.diff(np.eye(n), 2, axis=0)
    penalty = D.T @ D
    W = np.diag(importance)
    result = np.zeros_like(a)
    for j in (0, 1):
        s = lam * (1.0 if j == 0 else 0.4)
        rhs = b[:, j] - a[:, j] - s * (penalty @ a[:, j])
        delta = np.linalg.solve((W + s * penalty)[~lock, :][:, ~lock], rhs[~lock])
        result[~lock, j] = delta
    result[:, 0] = np.clip(
        result[:, 0], np.minimum(0, 6 - a[:, 0]), np.maximum(0, 33 - a[:, 0])
    )
    result[:, 5] = 0.55 * result[:, 0]
    result[:, 7] = 0.29 * result[:, 0]
    result[:, 8] = 0.045 * result[:, 0]
    out = m.copy()
    out[:, :51] += (
        (result + 0.78 * (result - result @ (Z["gm"] @ Z["J"]))) @ Z["gm"]
    ) * Z["step"][:51]
    check(np.array_equal(out[lock], m[lock]) and np.isfinite(out).all(), "locks")
    return out
