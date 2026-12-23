"""Phoneme transitions, vowel prominence, and frication energy."""

import wave

import numpy as np

from ._align import pcm
from ._data import check
from ._geometry import ease


def label(p):
    for name, phones in [
        ("wide", "AA AE AY AW"),
        ("round", "OW AO OY UH UW W"),
        ("spread", "EY IY IH Y"),
        ("mid", "AH EH ER"),
        ("seal", "B M P"),
        ("teeth", "F V"),
    ]:
        if p in phones.split():
            return name
    return "other"


def pairs(r, t):
    out = []
    for j, (a, b) in enumerate(zip(r, r[1:])):
        l = float(a["center"]) - 0.06
        u = float(b["center"]) - 0.06
        if not (
            -0.001 <= float(b["start"]) - float(a["end"]) <= 0.06001
            and 0.05999 <= u - l <= 0.20001
            and t[0] <= l
            and u <= t[-1]
        ):
            continue
        x, y = label(a["phone"]), label(b["phone"])
        out.append(
            dict(
                id=a["id"],
                pos=j,
                source=x,
                dest=y,
                key=x + "_" + y,
                start=l,
                end=u,
                word=a["word"],
                next_word=b["word"],
                p=a["phone"],
                q=b["phone"],
            )
        )
    return out


def features_signal(x, fs, r, ph):
    lag = np.arange(int(np.ceil(fs / 450)), int(fs / 70) + 1)
    out = []
    for v in ph:
        if v["phone"] not in "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split():
            continue
        l, h = [float(v[q]) for q in ("start", "end")]
        s, b = [round(fs * t) for t in (l, h)]
        hz = []
        for j in range(s + round(fs * 0.005), b, round(fs * 0.01)):
            rad = round(0.025 * fs)
            if j < rad or j + rad > len(x):
                continue
            z = x[j - rad : j + rad]
            z = z - z.mean()
            e = np.r_[0.0, np.cumsum(z * z)]
            den = np.sqrt(e[len(z) - lag] * (e[-1] - e[lag]))
            c = np.correlate(z, z, "full")[len(z) - 1 + lag] / np.maximum(den, 1e-12)
            peaks = np.flatnonzero((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])) + 1
            good = peaks[c[peaks] >= max(0.60, 0.92 * c.max())]
            if len(good):
                hz.append(fs / lag[good[0]])
        out.append(
            dict(
                word=v["word"],
                pos=int(v["word_no"]),
                phone=v["phone"],
                start=l,
                end=h,
                db=round(float(10 * np.log10(np.mean(x[s:b] ** 2) + 1e-10)), 4),
                ms=int(v["duration_ms"]),
                hz=round(float(np.median(hz)), 3) if hz else 0.0,
                swing=round(
                    float(12 * np.log2(np.quantile(hz, 0.9) / np.quantile(hz, 0.1))), 3
                )
                if len(hz) >= 4
                else 0.0,
            )
        )
    db, ms, hz = [np.array([r[k] for r in out]) for k in ["db", "ms", "hz"]]
    for j, v in enumerate(out):
        area = slice(max(j - 2, 0), min(j + 3, len(out)))
        f = hz[area]
        f = f[f > 0]
        # Local prominence, with absolute pitch replaced by a local contour comparison.
        tone = 12 * np.log2(hz[j] / np.median(f)) if hz[j] else 0.0
        energy = 0.55 * (db[j] - np.median(db)) + 0.45 * (db[j] - np.median(db[area]))
        q = (
            0.46 * np.clip(energy / 5, -1.6, 1.6)
            + 0.20 * np.clip(tone / 4, -1.0, 1.0)
            + 0.14 * np.clip((v["swing"] - 1.3) / 2, -0.6, 1)
            + 0.20 * np.clip(np.log(ms[j] / np.median(ms)) / np.log(2), -1, 1)
        )
        v["prom"] = round(float(q), 4)
        v["gain"] = round(float(ease((q - 0.035) / 0.62)), 4)
    return out


def landmarks(r, ph):
    signal = np.frombuffer(pcm(r["wav"])[0], "<i2").astype(float)
    t = np.arange(0.01, len(signal) / 16000 - 0.01, 0.01)
    frames = np.stack(
        [signal[j - 160 : j + 160] for j in np.rint(t * 16000).astype(int)]
    )
    power = abs(np.fft.rfft(frames * np.hanning(320))) ** 2
    high = power[:, 60:].sum(1)
    base = power[:, 2:47].sum(1)
    result = []
    for p, l, h in r["cues"]:
        if p not in ["UW", "OW", "IY", "Z"]:
            continue
        sl = (t >= l) & (t < h)
        energy = high if p == "Z" else base
        if not sl.any():
            continue
        active = t[sl & (energy > energy[sl].max() * 0.045)]
        a, b = (
            (
                max(l, min(l + 0.03, active[0] - 0.01)),
                min(h, max(h - 0.055, active[-1] + 0.01)),
            )
            if len(active)
            else (l, h)
        )
        result.append([p, l, h, round(float(a), 4), round(float(b), 4)])
    return result


def windows(r, phones):
    with wave.open(str(r["wav"])) as f:
        rate = f.getframerate()
        check(
            f.getnchannels() == 1 and f.getsampwidth() == 2 and rate == 24000, "input"
        )
        y = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float) / 32768
    targets = []
    proof = []

    for ix, (name, a, b, word, part) in enumerate(phones):
        if name not in ["S", "Z"]:
            continue

        inside = []
        strong = []
        for j in range(r["n"]):
            if not a - 0.0001 <= j / 25 < b - 0.0001:
                continue
            inside.append(j)
            t = round(j * rate / 25)
            w = rate // 50
            z = y[max(t - w, 0) : t + w]
            if len(z) < 100:
                continue
            spec = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
            hz = np.fft.rfftfreq(len(z), 1 / rate)
            share = spec[hz >= 4000].sum() / max(spec.sum(), 1.0e-9)
            power = 10 * np.log10(np.mean(z * z) + 1e-12)
            proof.append(
                dict(
                    frame=j,
                    word=word,
                    phone=name,
                    time=j / 25,
                    db=power,
                    high_fraction=share,
                )
            )
            if share > 0.25 and power > -55:
                strong.append(j)
        if not inside:
            inside = [round((a + b) * 12.5)]
        core = strong or [min(inside, key=lambda j: abs(j / 25 - (a + b) / 2))]
        targets.append(
            dict(
                word=word,
                position=part,
                phone=name,
                start=a,
                end=b,
                left=phones[ix - 1][0] if ix else "-",
                right=phones[ix + 1][0] if ix + 1 < len(phones) else "-",
                first=min(core),
                last=max(core),
                acoustic=int(bool(strong)),
                text=r["text"],
            )
        )

    return targets, proof
