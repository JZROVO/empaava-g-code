"""Acoustic endpoint, lip locks and sentence-final relaxation."""

import wave

import numpy as np

from . import _coarticulation as prev
from . import _geometry as geom
from ._consonants import targets
from ._data import check
from ._sibilant import geometry

BIL = {"B", "M", "P"}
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


def detect(wav, ph, n):
    with wave.open(str(wav)) as f:
        sr = f.getframerate()
        check(sr == 24000 and f.getnchannels() == 1 and f.getsampwidth() == 2, "format")
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float)
    w = sr // 100
    env = np.sqrt(np.mean(np.pad(x, (0, -len(x) % w)).reshape(-1, w) ** 2, 1))
    last = lambda db: (
        (int(np.flatnonzero(env >= env.max() * 10 ** (-db / 20))[-1]) + 1) / 100
    )
    p, u, v = ph[-1][:3]
    # Protect potentially quiet final fricatives. For other consonants allow
    # the alignment to lag behind a sustained drop in sound energy.
    ac = last(32)
    end = max(
        ac,
        min(v, ac + (0.075 if p in ["S", "Z", "SH", "CH", "TH", "F", "V"] else 0.035)),
    )
    end = min(end, len(x) / sr)
    return dict(
        phone=p,
        first=u,
        aligned=v,
        acoustic=ac,
        early=last(27),
        late=last(37),
        end=end,
        available=(n - 1) - end * 25,
        active=bool(end * 25 <= n - 2 and v * 25 <= n - 1),
    )


def ease(a):
    return (3 - 2 * a) * a * a


def locks(x, ph, cues):
    keep = np.zeros(len(x), bool)
    for e in cues:
        keep[e["first"] : e["last"] + 1] = True
    for j, p, u, v in targets([a[:3] for a in ph]):
        keep[round((u + v) * 12.5)] = True
    for p, u, v, z in ph:
        if p in ("CH", "SH"):
            keep[round((u + v) * 12.5)] = True
    return keep


def adjust(x, ph, cues, end, slow, close):
    """Softly limit rapid reversals. Never move phonetic contact frames."""
    orig = geometry(x)
    y = orig.copy()
    n = len(x)
    t = np.arange(n)
    lock = locks(x, ph, cues)
    fixed = lock.copy()
    fixed[:2] = True
    fixed[-2:] = True
    for p, u, v, z in ph:
        if p in BIL:
            k = round((u + v) * 12.5 - 1.5)
            if 1 <= k < n - 1:
                ix = k - 1 + np.argmin(orig[k - 1 : k + 2, 0])
                fixed[ix] = True
    fixed |= orig[:, 0] < 4.5
    if slow:
        # Limit total displacement from the unsmoothed trajectory. Avoid phase shifts.
        diff = abs(np.diff(y, axis=0))
        fast = np.maximum(np.vstack([diff[:1], diff]), np.vstack([diff, diff[-1:]]))
        gain = np.clip((fast - 1.7) / 5.0, 0.24, 1.0) * slow
        gain[fixed] = 0.0
        for _ in range(3):
            d = (np.roll(y, 1, 0) + np.roll(y, -1, 0) - 2 * y) * 0.235 * gain
            y = orig + np.clip(y + d - orig, [-2.4, -2.1], [2.4, 2.1])
    if close and end["active"]:
        p = end["phone"]
        stop = end["end"] * 25
        # Allow an existing labial seal to persist, instead of opening after /m/, /p/, /b/.
        last = ph[-1]
        if p in BIL:
            f = round((last[1] + last[2]) * 12.5 - 1.5)
            ids = np.arange(max(2, f - 1), min(n, f + 2))
            pin = int(ids[np.argmin(y[ids, 0])])
            if y[pin, 0] <= 5.0:
                finish = pin + 0.05
            else:
                finish = min(f + 1.0, stop)
            start = finish - 4.0
        else:
            finish = min(stop + 1.1, n - 1.0)
            start = finish - 4.8
            # Keep the nucleus of a final vowel, and protect preceding vowel centers.
            vow = [(u + v) * 12.5 for q, u, v, z in ph if q in VOWELS]
            if vow:
                start = max(start, min(finish - 1.0, vow[-1] - 0.15))
        start = max(start, max(np.flatnonzero(lock), default=0))
        if finish <= start:
            finish = min(n - 1.0, start + 1.0)
        if finish > start:
            ramp = ease(np.clip((t - start) / (finish - start), 0.0, 1.0))
            aperture = np.interp(start, t, y[:, 0])
            limit = (1.0 - ramp) * aperture + ramp * 1.2
            # Avoid an extra release or a second closure after the final seal.
            zone = (t > start) & ~lock
            y[zone, 0] = np.minimum(y[zone, 0], limit[zone])
            y[zone, 0] = np.minimum(
                y[zone, 0], np.maximum(1.1, np.minimum.accumulate(y[zone, 0]))
            )
            # A gentler width return once the sound is over.
            w = np.clip((t - stop + 1.0) / 4.0, 0, 1)
            y[zone, 1] += np.clip(120.0 - y[zone, 1], -10, 10) * ease(w[zone]) * 0.55
    delta = y - orig
    delta[lock] = 0
    moved = np.any(delta != 0, axis=1)
    res = x.copy()
    res[moved] += delta[moved] @ geom.vec / 205.0
    check(
        np.max(abs(geometry(res) - orig - delta)) < 0.0001 and np.isfinite(res).all(),
        "projection",
    )
    check(np.max(abs(res[:, 50:])) < 0.4 and np.max(abs(res[:, :50])) < 12, "bounds")
    return res


def model(x, ph, cues, end, setting):
    width, slow, close = setting
    base = prev.apply(x, ph, cues, [1, width, 1])
    return adjust(base, ph, cues, end, slow, close) if slow or close else base
