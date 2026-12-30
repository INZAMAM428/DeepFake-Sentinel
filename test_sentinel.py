import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import app
from assets import ASSETS, MODEL, SAMPLE, valid
from detector import analyze, read_image, summarize, tensor
from evaluate import metrics
from media import frames, inspect_media


def video(path):
    # Repeat a single unchanged scene for the decoder test, with no motion synthesis.
    frame = read_image(SAMPLE.read_bytes())[:, :, ::-1].copy()
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 6, (512, 512))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    try:
        for _ in range(12):
            writer.write(frame)
    finally:
        writer.release()


class TestSentinel(TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_tensor(self):
        pixels = np.zeros((90, 110, 3), np.uint8)
        pixels[:, :, 0] = 255
        x = tensor(pixels)
        self.assertEqual(x.shape, (1, 3, 224, 224))
        np.testing.assert_array_equal(x[0, :, 0, 0], [1, -1, -1])

    def test_no_face(self):
        r = analyze([(0, 0, np.zeros((128, 128, 3), dtype="uint8"))])
        self.assertIsNone(r["summary"]["median"])
        self.assertEqual(r["summary"]["scored"], 0)

    def test_summary(self):
        r = summarize([dict(score=x) for x in [None, 0.2, 0.9, 0.3]])
        self.assertEqual((r["coverage"], r["peak"], r["median"]), (0.75, 0.9, 0.3))

    def test_metrics(self):
        r = metrics(
            [
                dict(score=x, label=y)
                for x, y in [
                    (None, "real"),
                    (0.2, "real"),
                    (0.8, "fake"),
                    (0.1, "fake"),
                ]
            ]
        )
        self.assertEqual(
            (r["abstained"]["real"], r["tn"], r["tp"], r["fn"]), (1, 1, 1, 1)
        )

    def test_bad_input(self):
        for name in ["movie.mp4", "foo.png", "file.avi"]:
            self.assertEqual(
                self.client.post(
                    "/api/analyze", files={"file": (name, b"invalid")}
                ).status_code,
                400,
            )

    def test_sample_limit(self):
        self.assertEqual(
            self.client.post(
                "/api/analyze?samples=100", files={"file": ("x.jpg", b"data")}
            ).status_code,
            422,
        )

    def test_local_only(self):
        self.assertEqual(
            self.client.post(
                "/api/analyze", headers={"Origin": "https://outside.invalid"}
            ).status_code,
            403,
        )

    def test_invalid_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "dummy.onnx"
            f.write_bytes(b"corrupted data")
            self.assertFalse(valid(f, ASSETS[MODEL][1]))

    @skipUnless(SAMPLE.exists(), "Download the optional sample with assets.py")
    def test_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.avi"
            video(f)
            self.assertEqual([x[0] for x in frames(f, 4)], [0, 3, 7, 11])

    @skipUnless(SAMPLE.exists() and MODEL.exists(), "First run assets.py")
    def test_live_model(self):
        r = inspect_media("sample.png", SAMPLE.read_bytes(), explain=False)
        self.assertEqual(r["summary"]["scored"], 1)
        self.assertTrue(0 <= r["summary"]["median"] <= 1)
        self.assertEqual(len(r["samples"][0]["box"]), 4)

    def test_baseline(self):
        from PIL import Image

        from baseline import infer, train

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(42)
            for split in ("train", "test"):
                for label in ("real", "fake"):
                    folder = p / split / label
                    folder.mkdir(parents=True)
                    for i in range(3):
                        pixels = rng.integers(0, 255, (96, 96, 3), dtype="uint8")
                        Image.fromarray(pixels).save(folder / f"{i}.png")
            result = train(p / "train", p / "test", p / "model.npz")
            self.assertEqual(result["summary"]["total"], 6)
            self.assertTrue(0 <= infer(p / "model.npz", p / "test/real/1.png") <= 1)
            with self.assertRaises(ValueError):
                train(p / "train", p / "train")
