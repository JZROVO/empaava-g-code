"""Public G entry points. Only process trusted motion archives."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ._data import check
from ._pipeline import run
from ._timing import prepare


def correct_motion(
    motion: Mapping[str, np.ndarray], *, wav: str | Path, text: str
) -> dict[str, np.ndarray]:
    """Return a new FLAME mapping. Input must be the original, uncorrected merge.

    All fields are copied. G writes only expr[:, :50] and jaw_pose.
    wav must point to the exact speech used by DEEPTalk. Each call starts
    a new decoder, so ordering and previous utterances cannot affect alignment.
    """
    check(
        isinstance(text, str) and text.strip(),
        "A spoken English transcript is required",
    )
    check(not any(ch.isdigit() for ch in text), "Spell numbers out as spoken")
    check(all(k in motion for k in ("expr", "jaw_pose")), "Expected expr and jaw_pose")
    d = {k: np.array(v, copy=True) for k, v in motion.items()}
    check(
        all(
            isinstance(k, str)
            and k not in ("file", "allow_pickle")
            and not v.dtype.hasobject
            for k, v in d.items()
        ),
        "Only named arrays without Python objects are supported",
    )
    expr, jaw = d["expr"], d["jaw_pose"]
    check(
        expr.ndim == 2 and expr.shape[1] >= 50 and jaw.shape == (len(expr), 3),
        "Expected expr (T, >=50), jaw_pose (T, 3)",
    )
    for v in (expr, jaw):
        check(
            v.dtype == np.float32 and np.isfinite(v).all(),
            "Expected finite float32 FLAME arrays",
        )
    r = prepare(Path(wav), text, len(expr))
    return run(d, r)


def process(
    source: str | Path, output: str | Path, *, wav: str | Path, text: str
) -> Path:
    """Write a new, compressed motion NPZ without overwriting the source or an existing result."""
    dest = Path(output)
    check(dest.suffix.lower() == ".npz", "Output must end in .npz")
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(source, allow_pickle=False) as src:
        corrected = correct_motion(src, wav=wav, text=text)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects a concurrent worker's output.
    with dest.open("xb") as fh:
        try:
            np.savez_compressed(fh, **corrected)
        except BaseException:
            fh.close()
            dest.unlink(missing_ok=True)
            raise
    return dest
