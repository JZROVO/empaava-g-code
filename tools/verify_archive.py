"""Optional local regression against private G archives. No network or legacy code imports."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from empaava_g import process
from empaava_g.audio import prepare_wav


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_runs(exp):
    roots = list((exp / "gpu_results").glob("release-*/runs"))
    require(len(roots) == 1, f"Expected one release in {exp.name}")
    return roots[0]


def verify(root):
    exp = root / "Exp_55"
    protocol = json.loads((exp / "protocol.json").read_text(encoding="utf8"))
    runs = unique_runs(exp)
    old = unique_runs(root / "Exp_54")
    require(
        len(protocol["cases"]) == 22 and protocol["primary"] == "G",
        "Expected final G evaluation",
    )
    totals = Counter()
    peak = 0.0
    count = 0
    texts = set()
    with tempfile.TemporaryDirectory() as td:
        for r in protocol["cases"]:
            clip = r["clip_id"]
            require(Path(clip).name == clip and clip not in ("", ".", ".."), "clip")
            raw = (old if r["no"] < 1400 else runs) / clip / "raw"
            ref = runs / clip / "G"
            manifest = json.loads((ref / "manifest.json").read_text(encoding="utf8"))
            require(
                manifest["method"] == "G"
                and manifest["avatar"] == r["avatar"]
                and manifest["speaker"] == r["speaker"],
                "pair",
            )
            original = raw / "flame_motion.npz"
            expected = ref / "flame_motion.npz"
            require(
                digest(original) == manifest["source"]
                and digest(expected) == manifest["npz_sha256"],
                "motion integrity",
            )
            wav = prepare_wav(
                exp / "voices" / (clip + ".wav"), Path(td) / (clip + ".wav")
            )
            require(
                digest(wav)
                == r["sha256"]
                == manifest["audio_sha256"]
                == digest(exp / "inputs" / wav.name),
                "WAV integrity",
            )
            output = process(
                original, Path(td) / (clip + ".npz"), wav=wav, text=r["text"]
            )
            with (
                np.load(original, allow_pickle=False) as a,
                np.load(expected, allow_pickle=False) as b,
                np.load(output, allow_pickle=False) as z,
            ):
                require(set(a.files) == set(b.files) == set(z.files), "fields")
                require(
                    np.array_equal(
                        np.load(raw / "deeptalk.npy", allow_pickle=False),
                        np.c_[a["expr"][:, :50], a["jaw_pose"]],
                    ),
                    "B0 coefficients",
                )
                require(
                    np.array_equal(z["expr"][:, 50:], a["expr"][:, 50:]),
                    "untouched expression dimensions",
                )
                errors = []
                for k in a.files:
                    require(
                        a[k].shape == b[k].shape == z[k].shape
                        and a[k].dtype == b[k].dtype == z[k].dtype,
                        k,
                    )
                    if k in ("expr", "jaw_pose"):
                        delta = float(np.max(abs(z[k] - b[k])))
                        require(delta <= 2.0e-6, f"{r['no']} {k} {delta}")
                        errors.append(delta)
                    else:
                        require(
                            np.array_equal(a[k], b[k]) and np.array_equal(z[k], b[k]),
                            "unchanged " + k,
                        )
                peak = max(peak, *errors)
                count += len(z["expr"])
            texts.add(r["text"])
            totals[r["avatar"]] += 1
            print(
                r["no"], r["avatar"], r["speaker"], "max_abs", max(errors), flush=True
            )
    print(
        "Verified",
        sum(totals.values()),
        "pairs,",
        len(texts),
        "texts,",
        len(totals),
        "avatars,",
        count,
        "motion frames, max_abs",
        peak,
    )
    print("Pairs per avatar", dict(totals))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--root", type=Path, required=True, help="Local parent of Exp_54 and Exp_55"
    )
    verify(arg.parse_args().root.resolve())
