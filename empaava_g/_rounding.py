"""Vowel and semivowel rounding, with a protected return from UW."""

import numpy as np

from . import _geometry as geom
from ._data import CFG, check
from ._geometry import anchor, ease, predict, vec

V = CFG["rounding"]


def modify(r, x, w, bank):
    t = np.arange(len(x)) / 25
    seg = r["segments"]
    out = x.copy()
    rest = anchor("relax")

    def pose(q, gap, width):
        return q + (np.c_[gap, width] - predict(q)) @ vec

    def blend(target, a):
        a = np.clip(a, 0, 1) * np.clip(1 - 1.65 * w, 0, 1)
        out[:] += (target - out) * a[:, None]

    for j, (p, l, h, a, b) in enumerate(seg):
        duration = h - l
        silence = r["rest"] is not None and abs(r["rest"] - h) < 0.015
        if p in ("UW", "OW"):
            if duration < 0.10:
                continue
            phase = ease((t - a + 0.045) / (b - a + 0.01))
            # OW glides from a larger aperture to a narrow rounded pose. UW remains smaller.
            gate = ease((t - a + 0.149) / 0.15) * ease((b + 0.115 - t) / 0.156)
            base = out.copy()
            left, right = bank
            u = 0.56 * phase if p == "OW" else 1 - 0.11 * np.sin(np.pi * phase)
            target = (1 - u[:, None]) * left + u[:, None] * right
            # Keep the bridge across an intervening consonant small, but not sealed.
            if j + 1 < len(seg):
                pn, ln, hn, an, bn = seg[j + 1]
                if pn in ("UW", "OW") and hn - ln >= 0.10 and 0 <= ln - h < 0.195:
                    cross = ease((t - b + 0.105) / 0.109) * ease(
                        (an + 0.036 - t) / 0.127
                    )
                    middle = pose(
                        base,
                        0.076 + 0.014 * cross,
                        np.minimum(predict(base)[:, 1], 0.51 + 0 * cross),
                    )
                    blend(middle, cross)
            if silence:
                stop = ease((t - b + 0.012) / 0.177)
                trailing = target * (1 - stop[:, None]) + rest * stop[:, None]
                gate = ease((t - a + 0.149) / 0.15)
                target = trailing
            gain = np.interp(duration, [0.1, 0.15, 0.19], [0.16, 0.65, 1.0])
            if silence and duration >= 0.17:
                gain = 1.0
            blend(target, gate * gain)
        if p == "IY":
            linked = (
                j + 1 < len(seg)
                and seg[j + 1][0] == "Z"
                and abs(seg[j + 1][1] - h) < 0.01
            )
            if not linked and duration < 0.086:
                continue
            # Let the voiced vowel show teeth. A final sibilant is one continuous release.
            u = ease((t - (l + h) / 2 + 0.102) / 0.100)
            spread = ease((t - l + 0.052) / 0.108)
            gap = 0.084 + 0.038 * u
            width = 0.642 + 0.026 * spread
            gate = ease((t - l + 0.113) / 0.095) * ease((h + 0.067 - t) / 0.111)
            target = pose(anchor("near"), gap, width)
            if linked:
                _, zl, zh, za, zb = seg[j + 1]
                z = ease((t - za + 0.112) / 0.147)
                zpose = pose(
                    anchor("near"),
                    0.074 - 0.023 * ease((t - za) / 0.16),
                    0.643 - 0.027 * ease((t - za) / 0.15),
                )
                target += (zpose - target) * z[:, None]
                gate = ease((t - l + 0.113) / 0.095)
                if r["rest"] is not None and abs(r["rest"] - zh) < 0.015:
                    target += (rest - target) * ease((t - zb + 0.055) / 0.19)[:, None]
                else:
                    gate *= ease((zh + 0.094 - t) / 0.122)
            blend(target, gate * (1.0 if linked else 0.88))
    # Smooth only the changed interval; retain the original D trajectory outside its support.
    affected = np.max(abs(out - x), axis=1) > 1.0e-10
    y = geom.solve(out, np.full(len(t), 8.0), (~affected) | (w > 0.65))
    check(np.array_equal(y[~affected], x[~affected]), "unchanged")
    return y


def envelopes(r):
    # lambda measures return from V to D. The timeline follows phones, never word identity.
    ow, uw, excursion, release, lift = V["styles"]["H"]
    seg = [s for s in r["segments"] if s[0] in ("OW", "UW") and s[2] - s[1] >= 0.10]
    t = np.arange(r["n"]) / 25.0
    mix = np.zeros_like(t)
    support = mix.copy()
    den = mix.copy()
    jaw = mix.copy()
    for p, l, h, a, b in seg:
        dur = max(b - a, 0.065)
        focus = np.clip((h - l - 0.1) / 0.09, 0.0, 1.0)
        u = (t - a + 0.027) / dur
        if p == "OW":
            strength = ow + excursion * (2 * ease((u - 0.04) / 0.80) - 1) * focus
            # A small independent jaw allowance on entry to the diphthong.
            add = lift * focus * ease((u + 0.36) / 0.64) * ease((1.12 - u) / 0.80)
        else:
            strength = (
                uw
                + excursion
                * (
                    0.56 * ease((u + 0.1) / 0.52)
                    - 0.42 * ease((u - 0.57) / 0.49)
                    - 0.28
                )
                * focus
            )
            add = 0.0
        e = ease((t - a + 0.188) / 0.135) * ease((b + 0.134 - t) / 0.145)
        if r["rest"] is not None and abs(h - r["rest"]) < 0.015:
            e *= ease((b + 0.087 - t) / 0.13)
        support = np.maximum(support, e)
        mix += e * (1 - strength)
        den += e
        jaw += e * add
    mix = support * mix / np.maximum(den, 1.0e-8)
    jaw = support * jaw / np.maximum(den, 1.0e-8)
    for (_, l, h, a, b), (_, ll, hh, aa, bb) in zip(seg, seg[1:]):
        gap = aa - b
        if not 0.025 <= gap <= 0.195:
            continue
        mid = (aa + b) * 0.5 - 0.015
        bell = ease((t - mid + 0.137) / 0.137) * ease((mid + 0.137 - t) / 0.137)
        mix += release * bell * support * np.clip(gap / 0.11, 0.55, 1.0)

    # A symmetric 3-tap filter never changes the audio or positions of the vowel centres.
    def smooth(v):
        y = np.pad(v, 1, mode="edge")
        return 0.2 * y[:-2] + 0.6 * y[1:-1] + 0.2 * y[2:]

    return np.clip(smooth(mix), 0, 0.82), smooth(jaw)
