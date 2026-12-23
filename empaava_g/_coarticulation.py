"""Round lip envelopes and differentiated vowel targets."""

import numpy as np

from . import _geometry as geom
from ._data import check
from ._sibilant import geometry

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
BIL = {"B", "M", "P"}
OPEN = {
    "AA": 30.0,
    "AE": 29.0,
    "AW": 29.0,
    "AY": 30.0,
    "AO": 26.0,
    "AH": 21.0,
    "EH": 25.0,
    "EY": 24.0,
    "IH": 17.0,
    "IY": 16.0,
    "ER": 20.0,
    "OY": 22.0,
    "UH": 18.0,
}
ROUND = {"OW", "UW"}


def pulse(t, c, l, r):
    return 0.5 + 0.5 * np.cos(
        np.pi * np.minimum(1.0, abs(t - c) / np.where(t < c, l, r))
    )


def components(x, ph, cues):
    g, w = geometry(x).T.copy()
    n = len(g)
    t = np.arange(n)
    pc = [(u + v) * 12.5 for p, u, v, z in ph]
    fixed = np.zeros(n, bool)
    fixed[:2] = True
    fixed[-2:] = True
    for e in cues:
        fixed[e["first"] : e["last"] + 1] = True
    tip = fixed.copy()
    tr = set()
    for j, (p, u, v, z) in enumerate(ph):
        if p in ["F", "V", "SH", "CH"]:
            tip[round(pc[j])] = True
        if p == "R" and j and ph[j - 1][0] == "T" and abs(ph[j - 1][2] - u) < 0.001:
            tip[round((ph[j - 1][1] + v) * 12.5)] = True
            tr.add(j)
    close = np.zeros(n)
    locks = tip.copy()
    bil = {}
    for j, (p, u, v, z) in enumerate(ph):
        if p not in BIL:
            continue
        center = pc[j] - 1.5
        if center < 3 or center >= n - 4:
            continue
        # Keep a good seal. A short preceding vowel may need the latter of two adjacent minima.
        f = round(center)
        choices = np.arange(f - 1, f + 2)
        good = choices[g[choices] <= 4.5]
        anchor = (
            int(good[np.argmin(abs(good - center))])
            if len(good)
            else int(np.clip(round(pc[j] - 0.75), f - 1, f + 1))
        )
        # If the original minimum already coincides with a very short vowel,
        # keep closure within its window but shift to the late edge of the window.
        if (
            j >= 2
            and j - 2 in tr
            and ph[j - 1][0] in ("IH", "IY")
            and f <= pc[j - 1] + 2.1
        ):
            anchor = f + 1
        if tip[anchor]:
            continue
        locks[anchor] = True
        bil[j] = anchor
        adjacent = j > 0 and ph[j - 1][0] in VOWELS and u - ph[j - 1][2] < 0.05
        if adjacent and g[anchor] > 4.5:
            close = np.maximum(
                close, pulse(t, anchor, 3.5, 3.9) * np.clip(g[anchor] - 1.0, 0, 25)
            )
    a = np.zeros(n)
    width = np.zeros(n)
    release = np.zeros(n)
    for j, (p, u, v, z) in enumerate(ph):
        if p not in VOWELS:
            continue
        mid = pc[j]
        leng = (v - u) * 25
        following = ph[j + 1][0] if j + 1 < len(ph) and ph[j + 1][1] - v < 0.075 else ""
        prev = ph[j - 1][0] if j and u - ph[j - 1][2] < 0.075 else ""
        terminal = following in BIL and j + 1 in bil
        if p in ROUND:
            # L's most compressed plateau is about 99 model pixels, 87 on screen.
            # Preserve natural variation within the vowel instead of snapping to a constant.
            env = pulse(t, mid - 0.50, 4.1 + leng * 0.44, 4.7 + leng * 0.43)
            dest = (115.0 if p == "UW" else 117.0) - 2.5 * z
            width = np.maximum(width, env * np.clip((dest - w) * 0.91, 0, 17.0))
            continue
        if p not in OPEN:
            continue
        first = j == 0 or u - ph[j - 1][2] > 0.18
        c = mid - 0.65
        if terminal:
            c = min(c, bil[j + 1] - 3.65)
        if prev in BIL and j - 1 in bil:
            c = max(c, bil[j - 1] + 3.0)
        if p == "AY" and following in ["N", "D", "T"]:
            continue
        # Vowel size follows quality, duration and acoustic prominence.
        dest = OPEN[p] + z * 6.5 + np.clip((leng - 2.6) * 0.95, -2.0, 3.0)
        if p == "AH" and leng < 2.6:
            dest -= 4.5
        peak = np.interp(c, t, g)
        amount = np.clip((dest - peak) * 0.78 + z * 1.6, 0.0, 17.0)
        if first and p in ["AA", "AE", "AY", "AW"]:
            amount = min(18.0, amount + 2.0)
        if amount > 0.3:
            a = np.maximum(
                a,
                pulse(t, c, 3.35 + min(2.0, leng * 0.45), 3.35 + min(2.0, leng * 0.36))
                * amount,
            )
        # A consonant release is an independently gated change to the vowel only.
        between = prev in ("F", "V") or j - 1 in tr
        if (
            between
            or (terminal and peak < 15.0)
            or (following in ("F", "V") and leng >= 1.5)
        ):
            want = min(34.0, OPEN[p] + 1.0 + 3.8 * z)
            inc = np.clip(want - peak, 0.0, 12.0)
            if not between and not terminal:
                inc *= 0.58
            release = np.maximum(release, pulse(t, c, 2.9, 2.9) * inc)
            if terminal and between:
                # Retime a premature closing glide. Keep the best contact inside
                # its ±1 frame window, with a visible release ahead of it.
                j0 = bil[j + 1]
                q = min(mid - 0.5, j0 - 2.1)
                goal = min(25.0, OPEN[p] + 1.5)
                release = np.maximum(
                    release, pulse(t, q, 2.5, 2.6) * np.clip(goal - g, 0.0, 16.0)
                )
    dist = np.minimum.reduce([np.abs(t - i) for i in np.flatnonzero(locks)])
    gate = np.minimum(1.0, dist / 1.8)
    # Do not consume a protected contact or reshape previously closed lips except
    # for a short vowel between a release and a bilabial.
    a *= gate
    release *= gate
    width *= gate
    close[tip] = 0.0
    a[(g < 6.0) & (release < 2.0)] = 0.0
    width[g < 5.0] = 0
    return np.c_[g, w, a, width, release, close, locks, tip]


def delta(comp, scale):
    g, w, a, r, release, close, lock, tip = comp.T
    ka, kw, kc = scale
    # Soft competition: release can top up a vowel, never sum two full openings.
    op = np.maximum(ka * a, kc * release) + 0.13 * np.minimum(ka * a, kc * release)
    op = np.minimum(op, np.maximum(0.0, 38.0 - g))
    shut = np.minimum(kc * close, np.maximum(0.0, g - 1.0))
    dg = op * (1.0 - np.clip(shut / 10.0, 0.0, 1.0)) - shut
    dw = kw * r
    for d, mask in [(dg, tip), (dw, lock)]:
        smooth = np.convolve(d, [0.095, 0.81, 0.095], "same")
        smooth[(mask > 0) | (d == 0)] = 0.0
        d[:] = smooth
    dg = np.clip(dg, np.minimum(0.0, 0.8 - g), np.maximum(0.0, 38.0 - g))
    # Preserve contact exactly, including its pre-existing minimum if already sealed.
    anchor = (lock > 0) & (tip == 0)
    dg[anchor] = -shut[anchor]
    # Round sharp open/close reversals, without borrowing motion from locked frames.
    active = (dg != 0) & (lock == 0)
    avg = np.convolve(g + dg, [0.205, 0.59, 0.205], "same")
    dg[active] = np.clip(
        (avg - g)[active], np.minimum(0, dg[active]), np.maximum(0, dg[active])
    )
    near = active & (close > 0) & (kc > 0)
    dg[near] = np.clip(
        (avg - g)[near], np.minimum(0.8 - g[near], 0), np.maximum(38.0 - g[near], 0)
    )
    dw = np.minimum(dw, np.maximum(0.0, 119.0 - w))
    return np.c_[dg, dw]


def apply(x, ph, cues, scale):
    c = components(x, ph, cues)
    d = delta(c, scale)
    y = x.copy()
    change = np.any(d != 0, axis=1)
    y[change] += d[change] @ geom.vec / 205.0
    check(np.max(abs(geometry(y) - geometry(x) - d)) < 0.0001, "projection")
    check(
        np.isfinite(y).all()
        and np.max(abs(y[:, 50:])) < 0.4
        and np.max(abs(y[:, :50])) < 12,
        "bounds",
    )
    return y
