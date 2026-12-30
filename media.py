"""Bounded, local-file video sampling."""

import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from assets import REV
from detector import analyze, read_image

MAX_BYTES = 80 * 1024 * 1024
VIDEO = {".mp4", ".mov", ".avi", ".webm", ".m4v"}


def frames(path, count):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Video cannot be opened. Try an H.264 MP4.")
        rate = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(rate) or rate <= 0 or n < 1 or n / rate > 300:
            raise ValueError("Use a video with valid frame metadata up to 5 minutes.")
        if (
            cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            > 9_000_000
        ):
            raise ValueError("Video exceeds nine megapixels per frame.")
        for i in np.linspace(0, n - 1, min(n, count), dtype=int):
            if i and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)):
                continue
            ok, bgr = cap.read()
            if ok:
                yield (
                    int(i),
                    round(float(i / rate), 3),
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                )
    finally:
        cap.release()


def inspect_media(name, data, count=12, explain=True):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a nonempty file up to 80 MiB.")
    if not 2 <= count <= 32:
        raise ValueError("Choose 2–32 samples.")
    suffix = Path(name).suffix.lower()
    if suffix in VIDEO:
        if not (
            data[4:8] == b"ftyp"
            or data[:4] == b"\x1aE\xdf\xa3"
            or data[0:4] == b"RIFF"
            and data[8:12] == b"AVI "
        ):
            raise ValueError("Unsupported video container.")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ("clip" + suffix)
            path.write_bytes(data)
            result = analyze(frames(path, count), explain)
    else:
        result = analyze([(0, 0.0, read_image(data))], explain)
    return dict(
        filename=name,
        kind="Video" if suffix in VIDEO else "Image",
        revision=REV,
        requested=count if suffix in VIDEO else 1,
        **result,
    )
