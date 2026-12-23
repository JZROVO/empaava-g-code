"""Prepare the shared DEEPTalk / G / export audio from mono EmotiVoice output."""

import argparse
from pathlib import Path

import numpy as np

from ._data import check


def prepare_wav(source: str | Path, output: str | Path) -> Path:
    """Reproduce the 16 to 24 kHz PCM conversion used for the final evaluation."""
    import soundfile as sf
    from scipy.signal import resample_poly

    source, output = Path(source), Path(output)
    check(output.suffix.lower() == ".wav", "Output must end in .wav")
    if output.exists():
        raise FileExistsError(output)
    data, sr = sf.read(source, dtype="float64")
    check(
        data.ndim == 1
        and sr in (16000, 24000)
        and data.size
        and data.any()
        and np.isfinite(data).all(),
        "Expected non-silent mono TTS at 16 kHz or 24 kHz",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = resample_poly(data, 3, 2) if sr == 16000 else data
    with output.open("xb") as fh:
        try:
            sf.write(fh, samples, 24000, format="WAV", subtype="PCM_16")
        except BaseException:
            fh.close()
            output.unlink(missing_ok=True)
            raise
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Convert the fixed voice before calling DEEPTalk."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("WAV ready", prepare_wav(args.source, args.output))


if __name__ == "__main__":
    main()
