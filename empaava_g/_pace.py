"""Short vowel timing and release."""

import numpy as np

from . import _vowels as vowels
from ._data import check
from ._face import predict


def weights(x, r, ref):
    delta, lock, events = vowels.correction(x, r, ref)
    active = np.max(abs(delta), axis=1) > 1.0e-6
    alpha = np.ones(len(x))
    gap = predict(x)[:, 0]
    n = np.arange(len(x))
    reserved = np.zeros(len(x), bool)
    for e in events:
        if e["kind"] == "round":
            reserved |= (n / 25 >= e["left"] - 1.0e-6) & (n / 25 <= e["right"] + 1.0e-6)
    notes = []
    for e in events:
        if e["kind"] == "round":
            continue
        width = e["end"] - e["start"]
        m = (
            active
            & ~lock
            & ~reserved
            & (n / 25 > e["left"] + 1.0e-6)
            & (n / 25 < e["right"] - 1.0e-6)
        )
        slots = np.flatnonzero(m)
        # A short vowel may not have enough video samples for a full excursion.
        factor = float(np.clip(0.30 + 3.5 * width, 0.40, 1.0))
        # Separate editable runs. Limit both edges and propagate available
        # travel inward, allowing more motion away from the lip seal.
        for group in np.split(slots, np.flatnonzero(np.diff(slots) > 1) + 1):
            if not len(group):
                continue
            lo, hi = group[0] - 1, group[-1] + 1
            check(lo >= 0 and hi < len(x), "interior")
            req = np.maximum(delta[group, 0], 1.0e-9)
            proposal = req * min(1.0, factor + 0.085, 0.24 + 0.16 * len(group))
            limit = np.clip(2.85 + 6.0 * width, 3.05, 3.85)
            for seq, anchor in [
                (range(len(group)), lo),
                (range(len(group) - 1, -1, -1), hi),
            ]:
                last = anchor
                available = 0.0
                for j in seq:
                    t = group[j]
                    # Subtract part of C's own outward motion from the
                    # extra excursion allowed at a consonant edge.
                    room = max(
                        0.55,
                        limit
                        - (0.23 if last == anchor else 0.105)
                        * max(gap[t] - gap[last], 0.0),
                    )
                    if last == anchor:
                        room = min(room, 1.60 + max(0.0, width - 0.06) * 7.0)
                        if last == lo and e["kind"] == "between":
                            left = r["phones"][e["pos"] - 1]
                            if t / 25 <= float(left["start"]) + 0.021:
                                room = min(room, 0.60)
                    proposal[j] = min(proposal[j], available + room)
                    available = proposal[j]
                    last = t
            alpha[group] = np.minimum(alpha[group], proposal / req)
        notes.append(
            dict(
                **e,
                ms=round(1000 * width, 2),
                free=len(slots),
                factor=factor,
                slots=slots.tolist(),
                weights=alpha[slots].tolist(),
            )
        )
    check(np.all((alpha >= 0) & (alpha <= 1)) and np.all(alpha[reserved] == 1), "scale")
    return alpha, lock, notes


def apply(x, r, ref):
    v, events = vowels.apply(x, r, ref, 1.0)
    alpha, lock, notes = weights(x, r, ref)
    out = v.copy()
    mask = alpha < 1
    out[mask] = x[mask] + (v[mask] - x[mask]) * alpha[mask, None]
    check(
        np.array_equal(out[lock], x[lock]) and np.array_equal(x[:, 50:], out[:, 50:]),
        "anchor",
    )
    return out, notes
