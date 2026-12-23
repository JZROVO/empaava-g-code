"""Synthetic smoke tests. No reference speech, GPU, experiment folder or network."""

import os
import subprocess
from unittest.mock import patch
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from empaava_g import correct_motion, process
from empaava_g.audio import prepare_wav


def tone(path, rate=24000):
    # This is a modulated tone for I/O and determinism, never a speech quality test.
    t = np.arange(rate * 2) / rate
    amplitude = np.sin(2 * np.pi * 1.75 * t) ** 2
    signal = amplitude * (
        0.5 * np.sin(2 * np.pi * 168 * t) + 0.16 * np.sin(2 * np.pi * 480 * t)
    )
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((signal * 32767).astype("<i2").tobytes())


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.wav = self.root / "測試 speech.wav"
        tone(self.wav)
        self.raw = self.root / "baseline.npz"
        self.out = self.root / "G.npz"
        self.text = "you"
        rng = np.random.default_rng(8)
        self.d = dict(
            expr=rng.normal(0, 0.01, (50, 100)).astype("f"),
            jaw_pose=np.tile(np.array([0.06, 0.0, 0.0], dtype="f"), (50, 1)),
            rotation=np.zeros((50, 3), "f"),
            extra=np.arange(50, dtype="i"),
            n_processed_frames=np.array(50, dtype="i"),
        )
        np.savez_compressed(self.raw, **self.d)
        poses = self.root / "poses.npz"
        tool = Path(__file__).resolve().parents[1] / "tools" / "prepare_poses.py"
        subprocess.run(
            [sys.executable, "-I", str(tool), "--motion", str(self.raw),
             "--closed", "10", "--near", "19", "--relax", "24", "--rest", "1",
             "--round", "32", "--round-bank", "30", "34", "--teeth", "42", "44",
             "--output", str(poses)], check=True,
        )
        with np.load(poses, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files),
                             {"closed", "near", "relax", "round", "rest", "round_bank", "teeth"})
            np.testing.assert_array_equal(archive["closed"][:50], self.d["expr"][10, :50])
        self.enterContext(patch.dict(os.environ, {"EMPAAVA_G_POSES": str(poses)}))

    def test_replay_and_scope(self):
        x = correct_motion(self.d, wav=self.wav, text=self.text)
        process(self.raw, self.out, wav=self.wav, text=self.text)
        self.assertFalse(np.array_equal(x["expr"], self.d["expr"]))
        np.testing.assert_array_equal(x["expr"][:, 50:], self.d["expr"][:, 50:])
        with np.load(self.raw) as a, np.load(self.out) as b:
            self.assertEqual(set(a.files), set(b.files))
            for k in a.files:
                self.assertEqual(a[k].dtype, b[k].dtype)
                np.testing.assert_array_equal(a[k], self.d[k])
                np.testing.assert_array_equal(b[k], x[k])
                if k not in ("expr", "jaw_pose"):
                    np.testing.assert_array_equal(a[k], b[k])

    def test_no_clobber(self):
        original = self.raw.read_bytes()
        with self.assertRaises(FileExistsError):
            process(self.raw, self.raw, wav=self.wav, text=self.text)
        self.assertEqual(self.raw.read_bytes(), original)

    def test_validation(self):
        with patch.dict(os.environ, {"EMPAAVA_G_POSES": ""}):
            with self.assertRaisesRegex(ValueError, "EMPAAVA_G_POSES"):
                correct_motion(self.d, wav=self.wav, text=self.text)
        for key, bad in [
            ("expr", np.zeros((50, 49), "f")),
            ("jaw_pose", np.zeros((49, 3), "f")),
            ("expr", np.full((50, 100), np.nan, "f")),
            ("extra", np.array([object()])),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                correct_motion({**self.d, key: bad}, wav=self.wav, text=self.text)
        with self.assertRaises(ValueError):
            correct_motion(
                {k: v[:40] for k, v in self.d.items() if v.ndim > 0},
                wav=self.wav,
                text=self.text,
            )
        with self.assertRaises(ValueError):
            process(self.raw, self.out, wav=self.wav, text="123")
        self.assertFalse(self.out.exists())

    def test_audio_and_cli(self):
        src = self.root / "source.wav"
        tone(src, 16000)
        converted = prepare_wav(src, self.root / "converted.wav")
        with wave.open(str(converted)) as f:
            self.assertEqual((f.getnframes(), f.getframerate()), (48000, 24000))
        with self.assertRaises(ValueError):
            process(self.raw, self.out, wav=src, text=self.text)
        transcript = self.root / "sentence.txt"
        transcript.write_text(self.text, encoding="utf-8-sig")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "empaava_g",
                "--wav",
                str(converted),
                "--motion",
                str(self.raw),
                "--text-file",
                str(transcript),
                "--output",
                str(self.out),
            ],
            check=True,
        )
        self.assertTrue(self.out.is_file())


if __name__ == "__main__":
    unittest.main()
