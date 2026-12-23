"""Drop-in hooks using only the Python standard library in the host process.

Set EMPAAVA_G_PYTHON to the absolute path to the isolated G Python.
Call after_tts before DEEPTalk and after_merge before viewer / artifact_export.
"""

import os
import subprocess
from pathlib import Path


def _invoke(module, *args, text=None):
    python = Path(os.environ["EMPAAVA_G_PYTHON"])
    if not python.is_absolute():
        raise ValueError("Set EMPAAVA_G_PYTHON to an absolute path")
    subprocess.run(
        [str(python), "-I", "-m", module, *map(str, args)],
        input=None if text is None else text.encode("utf-8"),
        check=True,
    )


def after_tts(state):
    """Convert once per new run, before DEEPTalk. Preserve the original TTS path."""
    source = Path(state.reply_wav).absolute()
    output = Path(state.run_dir).absolute() / "outputs" / "speech_24k.wav"
    _invoke("empaava_g.audio", "--source", source, "--output", output)
    state.extra.setdefault("empaava_g", {})["tts_wav"] = str(source)
    state.reply_wav = str(output)


def after_merge(state, spoken_text=None):
    """Keep B0 available. Only switch the motion path after successful G output."""
    source = Path(state.flame_motion_npz).absolute()
    wav = Path(state.reply_wav).absolute()
    output = Path(state.run_dir).absolute() / "outputs" / "flame_motion_G.npz"
    transcript = state.reply_text if spoken_text is None else spoken_text
    _invoke(
        "empaava_g",
        "--motion",
        source,
        "--wav",
        wav,
        "--text-file",
        "-",
        "--output",
        output,
        text=transcript,
    )
    state.extra.setdefault("empaava_g", {})["baseline_npz"] = str(source)
    state.flame_motion_npz = str(output)
