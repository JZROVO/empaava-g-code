"""Independent two-pass English alignment for each utterance."""

import os
import re
from pathlib import Path

import av

from ._data import check


def pcm(path):
    with av.open(str(path)) as file:
        converter = av.AudioResampler(format="s16", layout="mono", rate=16000)
        samples = [
            b
            for a in list(file.decode(audio=0)) + [None]
            for b in converter.resample(a)
        ]
        start = samples[0].time or 0.0
        buf = b"".join(b.to_ndarray().astype("<i2").tobytes() for b in samples)
    return buf, start


def clean(t):
    return " ".join(re.findall("[a-z]+(?:'[a-z]+)?", t.lower()))


def init():
    from pocketsphinx import Decoder, get_model_path

    base = Path(get_model_path()) / "en-us"
    # Relative ASCII path supports Windows installations with non-ASCII user names.
    if os.name == "nt":
        try:
            base = Path(os.path.relpath(base))
        except ValueError:
            pass
    d = Decoder(
        hmm=str(base / "en-us"),
        dict=str(base / "cmudict-en-us.dict"),
        lm=None,
        samprate=16000,
        frate=100,
        loglevel="ERROR",
    )
    return d


def align(d, key, kind, p, t):
    buf, ts = pcm(p)
    t = clean(t.replace("’", "'"))
    check(t, "Empty transcript")
    unknown = [x for x in t.split() if not d.lookup_word(x)]
    check(not unknown, "Words missing in English dictionary: " + ", ".join(unknown))
    d.set_align_text(t)

    def decode():
        d.start_utt()
        d.process_raw(buf, False, True)
        d.end_utt()

    mode = "word"
    expansion = [
        (n, w, p) for n, w in enumerate(t.split(), 1) for p in d.lookup_word(w).split()
    ]
    try:
        decode()
        d.set_alignment()
        decode()
        if [
            w.name.split("(")[0]
            for w in d.get_alignment()
            if not w.name.startswith(("<", "["))
        ] != t.split():
            raise RuntimeError("partial sentence")
    except RuntimeError:
        # Remove internal word boundaries while keeping exactly the same CMU phones.
        d = init()
        d.add_word("joinedphrase", " ".join(p for n, w, p in expansion), True)
        d.set_align_text("joinedphrase")
        decode()
        d.set_alignment()
        decode()
        mode = "joined"
    result = []
    words = []
    for w in d.get_alignment():
        name = w.name.split("(")[0]
        if name.startswith(("<", "[")):
            continue
        words.append(name)
        for f in w:
            ph = f.name
            if ph in ("SIL", "SPN", "+NSN+"):
                continue
            a, b = ts + f.start * 0.01, ts + (f.start + f.duration) * 0.01
            pos, word = len(words), name
            if mode == "joined":
                pos, word, target = expansion[len(result)]
                check(ph == target, "joined phone sequence")
            result.append(
                dict(
                    id=key,
                    split=kind,
                    alignment=mode,
                    word_no=pos,
                    word=word,
                    phone=ph,
                    start=round(a, 6),
                    end=round(b, 6),
                    center=round((a + b) / 2, 6),
                    duration_ms=f.duration * 10,
                )
            )
    check(
        (words == t.split() if mode == "word" else len(expansion) == len(result))
        and result
        and min(r["duration_ms"] for r in result) > 0,
        f"alignment {key} {words}",
    )
    return result
