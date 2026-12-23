"""Command line interface for the frozen G controller."""

import argparse
from pathlib import Path

from . import __version__, process


def main():
    p = argparse.ArgumentParser(
        description="Apply G once to the original 25 fps FLAME merge."
    )
    p.add_argument("--version", action="version", version=f"empaava-g {__version__}")
    p.add_argument("--motion", required=True, type=Path, help="B0 FLAME motion NPZ")
    p.add_argument(
        "--wav", required=True, type=Path, help="Matching 24 kHz mono PCM16 WAV"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="English transcript as spoken")
    group.add_argument(
        "--text-file", type=Path, help="UTF-8 transcript, or - for standard input"
    )
    p.add_argument("--output", required=True, type=Path, help="New G motion NPZ")
    args = p.parse_args()
    try:
        text = args.text
        if args.text_file:
            if str(args.text_file) == "-":
                import sys

                text = sys.stdin.buffer.read().decode("utf-8-sig")
            else:
                text = args.text_file.read_text(encoding="utf-8-sig")
        path = process(args.motion, args.output, wav=args.wav, text=text)
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print("G ready", path)


if __name__ == "__main__":
    main()
