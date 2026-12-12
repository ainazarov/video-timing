"""Запуск из каталога hw1: python -m unittest -v test_sampling."""

import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sampling import build_clips, extract_frames


class SamplingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make_video(self, name, select):
        path = self.root / f"{name}.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x48:rate=10:duration=4", "-vf", f"select='{select}'",
            "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast", str(path),
        ], check=True)
        return path

    def test_nearest_and_random(self):
        path = self.make_video("vfr", "not(eq(n,7))")
        sample = extract_frames(path, 40)
        self.assertEqual(sample.frames.shape, (40, 48, 64, 3))
        self.assertEqual(sample.frames.dtype, np.uint8)
        # 0,7 с находится посередине между 0,6 и 0,8 с.
        self.assertEqual(sample.indices[[0, 6, 7, 8, -1]].tolist(), [0, 6, 6, 7, 38])
        np.testing.assert_array_equal(sample.frames[6], sample.frames[7])
        self.assertAlmostEqual(sample.max_abs_error_ms, 100)
        a = extract_frames(path, 8, mode="random", seed=5)
        b = extract_frames(path, 8, mode="random", seed=5)
        np.testing.assert_array_equal(a.targets_s, b.targets_s)
        self.assertTrue(np.all(np.diff(a.targets_s) >= 0))
        self.assertLessEqual(a.max_abs_error_ms, 100)

    def test_clip_count_gaps_and_rerun(self):
        vfr = self.make_video("vfr", "not(eq(n,7))")
        gap = self.make_video("gap", "not(between(n,10,14))")
        out = self.root / "clips"
        for _ in range(2):
            with self.assertWarns(UserWarning):
                rows = build_clips([vfr, gap], out)
            self.assertEqual(len(rows), 4)
        with (out / "clips.csv").open(encoding="utf-8") as file:
            manifest = list(csv.DictReader(file))
        self.assertEqual(len(manifest), 4)
        for i, row in enumerate(manifest):
            self.assertEqual(int(row["start_s"]), (i % 2) * 2)
            self.assertEqual(int(row["end_s"]), (i % 2 + 1) * 2)
            self.assertEqual(int(row["frames"]), 60)
            self.assertEqual(len(list((out / row["clip"]).glob("*.png"))), 60)
        info = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(info[0]["gaps"], [])
        self.assertEqual(len(info[1]["gaps"]), 1)
        self.assertAlmostEqual(info[1]["gaps"][0]["gap_s"], 0.6)

    def test_tail_and_invalid_input(self):
        path = self.make_video("tail", "lt(n,29)")
        self.assertEqual(len(build_clips([path], self.root / "out")), 1)
        with self.assertRaises(ValueError):
            extract_frames(path, 0)
        with self.assertRaises(ValueError):
            extract_frames(path, 8, mode="wrong")
        broken = self.root / "broken.mp4"
        broken.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "broken.mp4"):
            build_clips([broken], self.root / "out")


if __name__ == "__main__":
    unittest.main()
