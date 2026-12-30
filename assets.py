"""Explicit setup step. The inference service never fetches models or media."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/vit.onnx"
SAMPLE = ROOT / "models/sample.png"
REV = "4ea3d66dfb1bedca29727c6a0c6fa061d5f3f9c9"
ASSETS = {
    MODEL: (
        f"https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/{REV}/onnx/model.onnx",
        "2e0662a81744aca769e240fd1daa3f44225c50d0565fd8fb8f702d1f26609c91",
    ),
    SAMPLE: (
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png",
        "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    ),
}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest() == expected


def install(path):
    url, expected = ASSETS[path]
    if valid(path, expected):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    print(f"Downloading {path.name} from {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as res, temp.open("wb") as out:
            shutil.copyfileobj(res, out, length=1024 * 1024)
        if not valid(temp, expected):
            raise ValueError(f"Digest mismatch for {path.name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    install(MODEL)
    try:
        install(SAMPLE)
    except OSError as error:
        print(f"Optional sample unavailable: {error}")
    print("Model verified. Run python app.py")
