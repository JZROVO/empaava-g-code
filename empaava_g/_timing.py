"""Build an utterance-local control plan. All times are seconds relative to the WAV."""

import math
import wave
from pathlib import Path

import numpy as np

from . import _acoustics, _align, _endpoint, _initial, _pauses, _reopen
from ._data import CAL, CFG, check


def reference_targets(phones, n):
    """Use the median of per-speaker means at each normalized time sample."""
    t = np.arange(n) / 25
    total = np.zeros((n, 2))
    weight = np.zeros(n)
    protect = np.ones(n)
    for d in phones:
        p = d["phone"]
        scale = np.clip(d["duration_ms"] * 0.001, 0.112, 0.21)
        phase = (t - d["center"] + 0.045) / scale
        if p in ("P", "B", "M", "F", "V", "S", "Z"):
            protect *= 1 - 0.94 * np.exp(-0.5 * (phase / 0.41) ** 2)
        y = CAL.get("median_" + p)
        if y is None:
            continue
        path = np.stack([np.interp(phase, CAL["phase"], dim) for dim in y.T], axis=-1)
        gt = np.clip(path, [-0.05, -0.87], [1.08, 0.66]) * [26, 22] + [5, 121]
        w = np.cos(np.pi * 0.5 * np.clip(phase / 0.85, -1, 1)) ** 2
        total += gt * w[:, None]
        weight += w
    target = total / np.maximum(weight[:, None], 1e-6)
    return np.c_[target, np.minimum(1, weight) * protect]


def read_audio(wav):
    with wave.open(str(wav)) as w:
        check(
            (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype())
            == (24000, 1, 2, "NONE"),
            "Expected 24 kHz mono PCM16 WAV",
        )
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
        check(
            len(x) == w.getnframes() and len(x) >= 12000 and x.any(),
            "Need at least 0.5 s of non-empty audio",
        )
    return x


def prepare(wav: Path, text: str, frames: int):
    signal = read_audio(wav)
    sec = len(signal) / 24000
    n = math.ceil(sec * 25 - 1e-7)
    check(
        n <= frames <= n + 4,
        f"Expected {n} to {n + 4} frames for this WAV, got {frames}",
    )
    ph = _align.align(_align.init(), "sentence", "new", wav, text)
    check(ph[-1]["end"] <= sec + 0.011, "Phone outside audio")
    r = dict(n=n, wav=wav, text=text)
    seq = [[a["phone"], a["start"], a["end"]] for a in ph]
    r["seq"] = seq
    r["phones"] = [
        {key: str(d[key]) for key in ("word_no", "phone", "start", "end")} for d in ph
    ]
    r["events"] = [
        [round(a["start"], 5), round(a["end"], 5), a["key"]]
        for a in _acoustics.pairs(ph, np.arange(n) / 25)
        if a["key"] in CFG["trajectory"]["curves"]
    ]
    r["seals"] = [
        [round((a["center"] - 0.06) * 25, 4), a["phone"], a["duration_ms"]]
        for a in ph
        if a["phone"] in ["P", "B", "M"] and 3 <= (a["center"] - 0.06) * 25 < n - 4
    ]
    r["cues"] = [
        [a["phone"], a["start"], a["end"]]
        for j, a in enumerate(ph)
        if a["phone"] in ["W", "UW", "OW", "IY"]
        or (
            a["phone"] == "Z"
            and j
            and ph[j - 1]["phone"] == "IY"
            and a["word"] == ph[j - 1]["word"]
        )
    ]
    last = ph[-1]["end"]
    pcm = np.frombuffer(_align.pcm(wav)[0], "<i2").astype(float)

    def rms(x):
        return np.sqrt(np.mean(x * x))

    r["rest"] = (
        last
        if sec - last > 0.14
        and 20 * np.log10(max(rms(pcm[round((last + 0.04) * 16000) :]), 0.1) / rms(pcm))
        < -15
        else None
    )
    vowels = _acoustics.features_signal(signal, 24000, r, ph)
    r["speech"] = [[a["phone"], a["start"], a["end"], a["gain"]] for a in vowels]
    r["segments"] = _acoustics.landmarks(r, ph)
    r["tails"] = []
    for j, a in enumerate(ph[:-1]):
        if a["phone"] == "AY" and ph[j + 1]["phone"] in ("N", "D", "T"):
            h = j + 1
            while (
                h + 1 < len(ph)
                and ph[h + 1]["phone"] in ("N", "D", "T")
                and ph[h + 1]["word_no"] == a["word_no"]
            ):
                h += 1
            r["tails"].append([a["start"], a["end"], ph[h]["end"]])
    r["points"] = [
        [a, b]
        for (p, a, b), (q, c, _) in zip(seq, seq[1:])
        if p == "F" and q in _reopen.VOWELS and abs(b - c) < 0.001
    ]
    events, _ = _acoustics.windows(r, [s + [a["word"], ""] for s, a in zip(seq, ph)])
    r["sibilants"] = [
        {k: e[k] for k in ("phone", "first", "last", "start", "end", "acoustic")}
        for e in events
    ]
    r["windows"] = _reopen.segments(r["sibilants"], seq, n)
    r["end"] = _endpoint.detect(wav, seq, n)
    r["pauses"] = _pauses.detect(wav, r["phones"])
    r["targets"] = reference_targets(ph, n)
    if ph[0]["phone"] == "P":
        r["burst"], r["rise"] = _initial.release(r, wav)
    return r
