"""Duration-dependent vowel and trajectory corrections."""

import numpy as np

from ._data import Z, check
from ._face import predict

VOW = {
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
    "OY",
    "UH",
    "UW",
}
BIL = {"B", "M", "P"}


def smoothstep(x):
    y = np.clip(x, 0, 1)
    return y * y * (3 - 2 * y)


def minimum(q, g):
    u = (float(q["start"]) + float(q["end"])) * 0.5 - 0.04
    idx = np.flatnonzero(abs(np.arange(len(g)) / 25 - u) <= 0.065)
    return int(idx[g[idx].argmin()])


def detect(r):
    phones = r["phones"]
    for j, q in enumerate(phones):
        p = q["phone"]
        a, b = float(q["start"]), float(q["end"])
        left = phones[j - 1] if j else None
        right = phones[j + 1] if j + 1 < len(phones) else None
        init = not j or a - float(left["end"]) >= 0.24
        if p == "OW" and init and b - a >= 0.115:
            yield j, "round", p, a, b
        elif (
            p in VOW
            and right
            and right["phone"] in BIL
            and float(right["start"]) - b <= 0.045
            and b - a <= 0.24
        ):
            if init:
                yield j, "onset", p, a, b
            elif left["phone"] in BIL and a - float(left["end"]) <= 0.045:
                yield j, "between", p, a, b


def correction(x, r, ref):
    h = predict(x)
    g, w = h[:, 0], h[:, 1]
    delta = np.zeros_like(h)
    t = np.arange(len(x)) / 25
    locked = np.zeros(len(x), bool)
    for q in r["phones"]:
        if q["phone"] in BIL:
            idx = minimum(q, g)
            locked[idx] = True
            # Do not unlock a multi-frame closure by treating its edge as an onset.
            locked |= (abs(t - t[idx]) <= 0.042) & (g <= 1.5)
    for a, b in r["pauses"]:
        locked |= (t >= a) & (t < b - 0.05)
    locked |= t >= float(r["phones"][-1]["end"])
    log = []
    for j, kind, p, a, b in detect(r):
        q = r["phones"]
        mid = (a + b) * 0.5 - 0.04
        curve = np.array(ref.get(p, ref["AH"]))
        u = np.zeros(len(t))
        v = u.copy()
        if kind == "round":
            # Start the vertical opening first. Release lateral tension before the rounding phase.
            length = min(0.30, b - a)
            start = max(0.0, a - 0.075)
            phase = (t - start) / (length + 0.075)
            zone = (t >= a - 0.02) & (t < b)
            if not zone.any():
                continue
            narrow = smoothstep((curve[2, 1] + 3.0 - w[zone].min()) / 11.0)
            weak = smoothstep((11.0 - np.ptp(g[zone])) / 8.0)
            risk = max(narrow, weak)
            rise = np.exp(-0.5 * ((phase - 0.33) / 0.16) ** 2)
            fall = np.exp(-0.5 * ((phase - 0.72) / 0.155) ** 2)
            edge = smoothstep(phase / 0.25) * smoothstep((1 - phase) / 0.28)
            u = (
                risk
                * (rise * np.clip(23.0 - g, 0, 6.8) - fall * np.clip(g - 12.0, 0, 4.4))
                * edge
            )
            v = (
                narrow
                * np.minimum(8.8, np.maximum(0, curve[2, 1] + 3 - w))
                * edge
                * (1 - 0.72 * smoothstep((phase - 0.42) / 0.44))
            )
            left, right = start, b
        else:
            end = minimum(q[j + 1], g)
            begin = (
                minimum(q[j - 1], g)
                if kind == "between"
                else max(0, int(np.floor((a - 0.085) * 25)))
            )
            if end - begin < 2:
                continue
            left, right = t[begin], t[end]
            ns = np.arange(begin + 1, end)
            if mid < left - 0.025 or mid > right + 0.025:
                continue
            peak = float(g[ns].max())
            # The reference gives relative aperture only. Moderate targets for reduced short vowels.
            target = np.clip(np.max(curve[:, 0]), 14.0, 20.0)
            if kind == "between":
                target = min(17.0, target)
            amp = min(max(target - peak, 0), 8.8, 2.45 * (end - begin))
            center = (
                (left + right) / 2
                if end - begin <= 5
                else np.clip(
                    0.65 * mid + 0.35 * (right + left) / 2,
                    left + 0.4 * (right - left),
                    left + 0.6 * (right - left),
                )
            )
            z = np.where(
                t < center, (t - left) / (center - left), (right - t) / (right - center)
            )
            pulse = smoothstep(z)
            pulse /= max(pulse.max(), 1.0e-4)
            u = amp * pulse
            if p in ("IY", "EY", "IH") and kind == "between":
                v = pulse * np.clip(curve[2, 1] - w, 0, 2.8) * min(1.0, amp / 6.0)
        u[locked] = 0.0
        v[locked] = 0.0
        # Soften the added motion, never the neighbouring consonants.
        active = abs(u) > 1e-7
        u[active] = np.convolve(u, [0.15, 0.7, 0.15], "same")[active]
        v[active] = np.convolve(v, [0.10, 0.8, 0.10], "same")[active]
        log.append(
            dict(
                pos=j,
                kind=kind,
                phone=p,
                start=a,
                end=b,
                left=float(left),
                right=float(right),
                frames=int(np.count_nonzero(abs(u) + abs(v) > 1e-6)),
                add=float(u.max()),
                sub=float(u.min()),
                widen=float(v.max()),
            )
        )
        delta[:, 0] += u
        delta[:, 1] += v
    delta[:, 0] = np.clip(delta[:, 0], -4.4, np.clip(26 - g, 0, 8.8))
    delta[:, 1] = np.clip(delta[:, 1], 0, np.clip(126 - w, 0, 8.8))
    delta[:, 5] = 0.46 * delta[:, 0]
    delta[:, 7] = 0.22 * delta[:, 0]
    return delta, locked, log


def apply(x, r, ref, strength):
    delta, lock, events = correction(x, r, ref)
    # Expression only. Match the reachable J response, then null the corner, eye and cheek
    # components in the original surrogate. Leave all other FLAME inputs exactly as C.
    active = np.max(abs(delta), axis=1) > 1.0e-6
    y = x.copy()
    if active.any():
        D = delta[active] * strength
        coeff = D @ Z["ge"]
        coeff += 0.90 * (D - coeff @ Z["J"][:50]) @ Z["ge"]
        stable = Z["H"][:50][:, [2, 3, 4, 6, 8]]
        coeff -= (coeff @ stable) @ np.linalg.pinv(stable)
        y[active, :50] += coeff * Z["step"][:50]
    check(
        np.array_equal(y[lock], x[lock]) and np.array_equal(y[:, 50:], x[:, 50:]),
        "lock",
    )
    check(np.isfinite(y).all() and abs(y[:, :50]).max() < 12, "bounds")
    return y, events
