"""Transfer the equal-speaker phoneme trajectory and protect contacts."""

import numpy as np

from . import _face as face
from . import _onset as onset
from . import _pauses as pauses
from . import _speech as speech
from ._data import Z, check
from ._face import features, predict
from ._speech import smooth


def reconstruct(d, r, cfg):
    n = r["n"]
    x = features(d, n)
    z = Z
    y = pauses.adjust(x, r["pauses"], cfg["43"]["settings"]["X"], z)
    y = pauses.edges(x, y, r, r["pauses"], "X", z)
    d["expr"][:n, :50] = y[:, :50]
    d["jaw_pose"][:n] = y[:, 50:]
    for j, m, k in [(44, face, "A"), (45, onset, "K"), (46, speech, "M")]:
        d = m.control(d, r, k, cfg[str(j)])
    return d


def transfer(d, r):
    x = features(d, r["n"])
    h = predict(x)
    a = r["targets"]
    w = a[:, 2] * smooth((h[:, 0] - 5) / 8)
    u = np.clip((a[:, :2] - h[:, :2]) * [0.51, 0.52], [-6.8, -7], [6.8, 7]) * w[:, None]
    # Avoid a one-frame pull at a boundary. Preserve anchors in M.
    t = np.arange(len(x)) / 25
    mask = smooth((h[:, 0] - 5) / 5)
    for p in r["phones"]:
        if p["phone"] in ("P", "B", "M", "HH"):
            c = 0.5 * (float(p["start"]) + float(p["end"])) - 0.04
            mask *= smooth((abs(t - c) - 0.020) / 0.066)
    for b, e in r["pauses"]:
        mask *= smooth(np.maximum(b - t, t - e + 0.035) / 0.075)
    mask *= smooth((t - float(r["phones"][0]["start"]) + 0.065) / 0.08) * smooth(
        (float(r["phones"][-1]["end"]) - t) / 0.1
    )
    for _ in range(2):
        u = np.stack([np.convolve(d0, [0.21, 0.58, 0.21], "same") for d0 in u.T], 1)
    y = x.copy()
    g = np.zeros_like(h)
    g[:, :2] = np.clip(
        u * mask[:, None],
        np.minimum(0, [6, 100] - h[:, :2]),
        np.maximum(0, [33, 135] - h[:, :2]),
    )
    g[:, 5] = 0.55 * g[:, 0]
    g[:, 7] = 0.29 * g[:, 0]
    g[:, 8] = 0.045 * g[:, 0]
    y[:, :51] += ((g + 0.78 * (g - g @ (Z["gm"] @ Z["J"]))) @ Z["gm"]) * Z["step"][:51]
    check(
        np.isfinite(y).all()
        and abs(y[:, :50]).max() < 12
        and abs(y[:, 50:]).max() < 0.4
        and np.array_equal(y[:, 51:], x[:, 51:]),
        "range",
    )
    d["expr"][: len(x), :50] = y[:, :50]
    d["jaw_pose"][: len(x), 0] = y[:, 50]
    return d
