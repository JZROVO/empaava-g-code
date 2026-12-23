"""Blend speech restarts across silent intervals."""

import numpy as np

from ._data import Z, check
from ._face import features, predict

VOWELS = {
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
}
PROTECTED = {
    "B",
    "CH",
    "DH",
    "F",
    "JH",
    "M",
    "P",
    "R",
    "S",
    "SH",
    "TH",
    "V",
    "W",
    "Z",
    "ZH",
}


def detect(h, ph, pauses, g):
    # Use verified pauses from A, plus the alignment. No access to words or clip ids.
    t = np.arange(len(h)) / 25
    for a, b in pauses:
        after = [p for p in ph if b - 0.001 <= float(p["start"]) <= b + 0.24]
        if not after or b - a < g["silence"]:
            continue
        ix = next((i for i, p in enumerate(after) if p["phone"] in VOWELS), None)
        if ix is None:
            continue
        v = float(after[ix]["start"])
        end = float(after[ix]["end"])
        next_contact = min(
            [
                float(p["start"])
                for p in ph
                if p["phone"] in PROTECTED and float(p["start"]) >= end - 0.001
            ]
            + [end + 0.15]
        )
        stop = min(end + 0.145, next_contact - 0.045, b + 0.36)
        onset = (t >= b - 0.04) & (t <= b + 0.01)
        nucleus = (t >= b) & (t <= end)
        if not onset.any() or not nucleus.any():
            continue
        val = h[onset][-1]
        ratio = val[0] / max(1.0, h[nucleus, 0].max())
        blocked = any(p["phone"] in PROTECTED for p in after[:ix])
        active = (
            g["lead_min"] <= v - b <= g["lead_max"]
            and not blocked
            and val[0] > g["opening"]
            and val[1] > g["width"]
            and ratio > g["fraction"]
            and stop >= v + 0.055
        )
        yield dict(
            pause=a,
            onset=b,
            vowel=v,
            vowel_end=end,
            initial=after[0]["phone"],
            nucleus=after[ix]["phone"],
            opening=float(val[0]),
            width=float(val[1]),
            fraction=float(ratio),
            active=bool(active),
            stop=stop,
        )


def smooth(v):
    v = np.clip(v, 0, 1)
    return (3.0 - 2.0 * v) * v * v


def correct(x, ph, pauses, g, s):
    h = predict(x)
    t = np.arange(len(h)) / 25.0
    delay, width, corner, lip = s
    y = x.copy()
    for ev in detect(h, ph, pauses, g):
        if not ev["active"] or not any(s):
            continue
        b = ev["onset"]
        v = ev["vowel"]
        stop = ev["stop"]
        start = max(b - 0.25, (ev["pause"] + b) / 2.0 - 0.03)
        # Progressively delay only the ascending part. Rejoin the original near the vowel peak.
        ramp = smooth((t - start) / 0.14)
        lag = (delay / 1000) * ramp * smooth((v + 0.070 - t) / 0.192)
        target = np.interp(np.maximum(start, t - lag), t, h[:, 0])
        dg = np.minimum(0.0, target - h[:, 0]) * smooth((t - start) / 0.065)
        dg[t >= min(v + 0.065, stop)] = 0
        # Do not flatten already narrow shapes. Smoothly fade to zero before the next contact.
        band = smooth((t - start) / 0.225) * smooth(
            (stop - t) / max(0.055, stop - v + 0.005)
        )
        dw = -width * band * np.maximum(h[:, 1] - 118.0, 0.0)
        ref = -1.25 - 0.45 * smooth((t - b + 0.025) / 0.135)
        dc = corner * band * (ref - h[:, 2])
        # Move lip centre and chin with the aperture. A small earlier lift of the corners
        # resolves the inverted arch without moving the head or rotating the eyes.
        delta = np.zeros_like(h)
        delta[:, :3] = np.c_[dg, dw, dc]
        delta[:, 5] = 0.56 * dg
        delta[:, 7] = 0.29 * dg + lip * band * smooth((v + 0.08 - t) / 0.135)
        delta[:, 8] = 0.045 * dg
        update = (delta @ Z["gm"]) * Z["step"][:51]
        y[:, :51] += update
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
    y = correct(
        features(data, n),
        r["phones"],
        r["pauses"],
        protocol["gate"],
        protocol["settings"][k],
    )
    data["expr"][:n, :50] = y[:, :50]
    data["jaw_pose"][:n, 0] = y[:, 50]
    return data
