"""Recover contrast between consecutive syllables."""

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
STRENGTH = {
    "T": 1.0,
    "D": 0.9,
    "K": 0.78,
    "G": 0.72,
    "N": 0.75,
    "L": 0.62,
    "NG": 0.6,
    "DH": 0.77,
    "TH": 0.85,
    "CH": 1.0,
    "SH": 1.0,
    "JH": 0.95,
    "ZH": 0.9,
}
TARGET = ("CH", "SH")
STOP = ("M", "B", "P", "F", "V")


def spans(ph, n, size=15):
    # Only cues from the aligned sentence are used.
    for j in range(n - size + 1):
        group = [(p, a, b) for p, a, b in ph if j / 25 <= (a + b) / 2 < (j + size) / 25]
        if len(group) < 4 or sum(p in VOWELS for p, a, b in group) < 2:
            continue
        if max(c - b for (_, _, b), (_, c, _) in zip(group, group[1:])) > 0.100001:
            continue
        yield j


def span(x):
    return float(np.linalg.norm(np.ptp(x, axis=0)))


def mask(ph, n, cues, windows):
    keep = np.zeros(n, bool)
    keep[:3] = True
    keep[-3:] = True
    for q in cues:
        keep[max(0, q["first"] - 1) : q["last"] + 2] = True
    for w in windows:
        if w["reason"] == "eligible":
            keep[w["h"] : w["edge"]] = True
    for p, a, b in ph:
        if p in STOP:
            keep[max(0, int(np.floor(a * 25)) - 2) : int(np.ceil(b * 25)) + 1] = True
        if p in ("UW", "OW", "W"):
            keep[round((a + b) * 12.5)] = True
    return keep


def corrections(
    x,
    ph,
    cues,
    windows,
    prosody,
    affricate,
    depth=1.0,
    duration=1.0,
    lead=0.55,
    smoothing=0.0,
):
    a = geometry(x)
    g, w = a.T
    n = len(g)
    tt = np.arange(n)
    keep = mask(ph, n, cues, windows)
    gate = np.zeros(n)
    for j in spans(ph, n):
        sl = slice(j, j + 15)
        if min(g[sl]) < 13.0:
            continue
        gate[sl] = np.maximum(gate[sl], np.clip((14.0 - span(a[sl])) / 6.0, 0.0, 1.0))
    # An existing protected frame remains bitwise unchanged. Ease off before it.
    avail = np.minimum.reduce([abs(tt - p) for p in np.flatnonzero(keep)])
    safe = np.minimum(1.0, avail / 2.5)
    protected = keep | (g < 10.0) | (w < 95.0)
    envelope = np.zeros(n)
    narrow = np.zeros(n)
    events = []
    vowels = [(i, (u + v) * 12.5) for i, (p, u, v) in enumerate(ph) if p in VOWELS]
    for i, (p, u, v) in enumerate(ph):
        if p not in STRENGTH:
            continue
        c = (u + v) * 12.5 - lead
        if not 2 <= c < n - 2:
            continue
        h = round(c)
        if protected[h]:
            continue
        l = next((z for j, z in reversed(vowels) if j < i and c - z < 8.6), None)
        r = next((z for j, z in vowels if j > i and z - c < 8.6), None)
        if l is None and r is None:
            continue
        local = slice(max(0, h - 1), min(n, h + 2))
        high = max(g[max(0, h - 5) : min(n, h + 6)])
        mid = float(np.interp(c, tt, g))
        old = max(0.0, high - mid)
        general = 0.0
        if l is not None and r is not None and gate[h] > 0.0:
            general = (
                prosody
                * gate[h]
                * max(0.0, 11.8 * STRENGTH[p] - old)
                * np.clip((mid - 16.0) / 8.0, 0.0, 1.0)
            )
        lip = width = 0.0
        if p in TARGET:
            # A different target for an affricate and a sustained fricative.
            # Stop if a clear constriction is already present.
            target = 13.5 if p == "CH" else 15.0
            lip = (
                affricate
                * min(17.0, max(0.0, mid - target))
                * np.clip((19.0 - old) / 9.0, 0.0, 1.0)
            )
            width = min(8.5, max(0.0, np.mean(w[local]) - 108.0) * 0.44) * min(
                lip / 10.0, 1.0
            )
        amount = max(general, lip) * depth
        if p not in TARGET and any(
            q in ("UW", "OW", "W") for q, _, _ in ph[max(0, i - 1) : i + 2]
        ):
            continue
        if amount < 2.0:
            continue
        # A continuous asymmetric cosine. A nearby weak vowel need not fully reopen.
        radius = duration * np.clip((v - u) * 12.5 + 2.45, 3.55, 5.25)
        left = radius if l is None else min(radius, max(3.95, c - l + 1.15))
        right = radius if r is None else min(radius, max(3.95, r - c + 1.10))
        phase = np.clip((tt - c) / np.where(tt < c, left, right), -1.0, 1.0)
        weight = 0.5 + 0.5 * np.cos(np.pi * phase)
        envelope = np.maximum(envelope, amount * weight)
        narrow = np.maximum(narrow, width * weight)
        events.append((i, p, c, general, lip))
    # Never increase the inherited opening. Adjacent consonants cannot stack.
    change = (
        np.c_[
            np.minimum(envelope, np.maximum(0.0, g - 11.0)),
            np.minimum(narrow, np.maximum(0.0, w - 105.0)),
        ]
        * safe[:, None]
    )
    if smoothing:
        # Smooth the requested contraction only. Never move locked frames.
        for col in range(2):
            change[:, col] = np.convolve(
                change[:, col], [smoothing, 1.0 - 2 * smoothing, smoothing], mode="same"
            )
        change = np.minimum(change, np.maximum(0.0, a - [11.0, 105.0]))
        change *= safe[:, None]
    change[protected] = 0.0
    change[change < 0.05] = 0.0
    return change, events


def apply(x, ph, cues, windows, *params):
    change, _ = corrections(x, ph, cues, windows, *params)
    y = x.copy()
    on = np.any(change > 0.0, axis=1)
    y[on] -= change[on] @ geom.vec / 205.0
    check(np.max(np.abs(geometry(y) - geometry(x) + change)) < 0.0001, "projection")
    check(np.max(geometry(y)[:, 0] - geometry(x)[:, 0]) < 0.0001, "maximum opening")
    check(
        np.isfinite(y).all()
        and np.max(abs(y[:, 50:])) < 0.4
        and np.max(abs(y[:, :50])) < 12,
        "limits",
    )
    return y
