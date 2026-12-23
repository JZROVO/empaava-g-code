"""Release sibilants toward the next audible vowel."""

import numpy as np

from . import _geometry as geom
from ._data import check
from ._sibilant import geometry, support

BRIDGES = {"DH", "HH", "L", "N", "R", "T", "Y"}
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


def segments(cues, ph, n):
    out = []
    idx = [j for j, q in enumerate(ph) if q[0] in ("S", "Z")]
    check(len(idx) == len(cues), "phoneme count")
    for b, (j, c) in enumerate(zip(idx, cues)):
        check(list(ph[j]) == [c["phone"], c["start"], c["end"]], "position")
        h = c["last"]
        v = j + 1
        if v < len(ph) and ph[v][0] in BRIDGES:
            v += 1
        reason = "eligible"
        if v >= len(ph) or ph[v][0] not in VOWELS:
            reason = "no_near_vowel"
            p = "-"
            a = z = 0
        else:
            p, a, z = ph[v]
            if a - c["end"] > 0.16001 or a * 25 - h > 5.51:
                reason = "distant"
            elif z - a < 0.05999:
                reason = "short"
            elif not c["acoustic"]:
                reason = "weak"
        first = max(h + 1, int(np.ceil(a * 25 - 1e-7)))
        last = min(n - 2, int(np.ceil(z * 25 - 1e-7)) - 1)
        edge = min(n - 2, h + 7, last + 3)
        if b + 1 < len(cues):
            edge = min(edge, cues[b + 1]["first"] - 1)
        if v + 1 < len(ph) and ph[v + 1][0] in ("P", "M", "B", "F", "V"):
            edge = min(edge, int(np.ceil(25 * z - 1e-7)))
        if reason == "eligible" and (last < first or edge - h < 3):
            reason = "blocked"
        out.append(
            dict(
                idx=b,
                phone=c["phone"],
                h=h,
                bridge=ph[j + 1][0] if v == j + 2 else "-",
                vowel=p,
                start=a,
                end=z,
                first=first,
                last=last,
                edge=edge,
                reason=reason,
            )
        )
    return out


def delta(x, s, cues, windows, gain, cap, penalty):
    g, w = geometry(s).T
    l = geometry(x)[:, 0]
    strong, locked, _, _ = support(x, cues)
    y = np.zeros(len(x))
    for e in windows:
        h = e["h"]
        if e["reason"] != "eligible" or not strong[h]:
            continue
        # Zero displacement at both endpoints, including any following closure.
        a, b = e["first"], e["last"]
        if float(np.mean(np.maximum(l[a : b + 1] - g[a : b + 1], 0))) < 1.0:
            continue
        ids = np.arange(h + 1, e["edge"])
        if not len(ids):
            continue
        start = e["start"] * 25
        end = e["end"] * 25
        # Open vowels can take a larger correction. Preserve rounding and close vowels.
        ph = e["vowel"]
        scale = (
            0.56
            if ph in ("UW", "IY", "IH", "UH", "OW")
            else 0.82
            if ph in ("AO", "ER", "AH")
            else 1.0
        )
        env = np.minimum(
            np.clip((ids - start + 2.0) / 2.0, 0, 1),
            np.clip((end + 1.5 - ids) / 2.0, 0, 1),
        )
        bound = np.minimum.reduce(
            [
                np.full(len(ids), cap * scale),
                np.maximum(l[ids] - g[ids] + 0.6, 0),
                np.maximum(33.0 - g[ids], 0),
                np.maximum((g[ids] - 7) * 0.7, 0),
            ]
        )
        bound[locked[ids] | (w[ids] < 91.0)] = 0.0
        deficit = np.clip(l[ids] - g[ids], 0, None)
        target = np.minimum(gain * deficit, cap * scale) * env
        if not np.any(target > 0.1):
            continue
        if penalty:
            # Minimize aperture error and curvature of the resulting trajectory, with box constraints.
            weight = np.where((ids >= a) & (ids <= b), 2.5, 1.0)
            rng = np.arange(h - 1, e["edge"] + 2)
            D = np.diff(np.eye(len(rng)), n=2, axis=0)
            A = D[:, 2:-2]
            H = np.diag(weight) + penalty * A.T @ A
            rhs = weight * target - penalty * A.T @ (D @ g[rng])
            u = np.clip(np.linalg.solve(H, rhs), 0, bound)
            for _ in range(12):
                for j in range(len(ids)):
                    u[j] = max(0, min(bound[j], u[j] + (rhs[j] - H[j] @ u) / H[j, j]))
        else:
            u = np.minimum(target, bound)
        y[ids] = np.maximum(y[ids], u)
    return y


def apply(x, s, cues, windows, *args):
    d = delta(x, s, cues, windows, *args)
    changed = d > 1.0e-5
    z = s.copy()
    z[changed] += d[changed, None] * geom.vec[0] / 205.0
    check(
        np.max(abs(geometry(z)[:, 1] - geometry(s)[:, 1])) < 1.0e-4, "projected width"
    )
    check(
        np.isfinite(z).all()
        and np.max(abs(z[:, 50:])) < 0.4
        and np.max(abs(z[:, :50])) < 12,
        "limits",
    )
    return z
