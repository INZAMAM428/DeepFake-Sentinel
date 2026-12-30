"""Frontal face proposals, ViT inference and occlusion sensitivity."""

import base64
import io
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps

from assets import ASSETS, MODEL, valid

LOCK = Lock()
cv2.setNumThreads(1)


def read_image(data):
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"]) as source:
        if source.width * source.height > 20_000_000 or min(source.size) < 48:
            raise ValueError(
                "Use an image at least 48 pixels on each side, up to 20 megapixels."
            )
        if getattr(source, "is_animated", False):
            raise ValueError("Use a still image or a supported video.")
        return np.array(ImageOps.exif_transpose(source).convert("RGB"))


def preview(rgb, size=840):
    im = Image.fromarray(rgb)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=1)
def cascade():
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if detector.empty():
        raise RuntimeError("OpenCV face model is missing.")
    return detector


def faces(rgb):
    h, w = rgb.shape[:2]
    scale = min(1, 900 / max(h, w))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    with LOCK:
        found = cascade().detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40)
        )
    result = []
    for x, y, a, b in sorted(found, key=lambda box: -int(box[2]) * int(box[3])):
        cx, cy = (x + a / 2) / scale, (y + b / 2) / scale
        side = min(h, w, round(1.42 * max(a, b) / scale))
        left = max(0, min(w - side, round(cx - side / 2)))
        top = max(0, min(h - side, round(cy - side / 2)))
        result.append((left, top, side, side))
    return result


def tensor(rgb):
    arr = np.asarray(
        Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    return np.ascontiguousarray((arr / 127.5 - 1).transpose(2, 0, 1)[None])


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort

    if not valid(MODEL, ASSETS[MODEL][1]):
        raise RuntimeError(
            "Missing or invalid model. Run python assets.py, then restart."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def predict(x):
    net = session()
    logits = net.run(None, {net.get_inputs()[0].name: x})[0]
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise RuntimeError("Unexpected model output.")
    probs = np.exp(logits[0] - logits[0].max())
    return float(probs[1] / probs.sum())


def sensitivity(x, score):
    values = []
    for row in range(4):
        for col in range(4):
            masked = x.copy()
            masked[:, :, row * 56 : (row + 1) * 56, col * 56 : (col + 1) * 56] = 0.0
            values.append(round(score - predict(masked), 6))
    return values


def analyze_frame(rgb, seconds=0.0, index=0):
    h, w = rgb.shape[:2]
    boxes = faces(rgb)
    result = dict(
        frame=index,
        seconds=seconds,
        width=w,
        height=h,
        face_count=len(boxes),
        image=preview(rgb),
        score=None,
        box=None,
    )
    if not boxes:
        return result, None
    x, y, a, b = boxes[0]
    crop = rgb[y : y + b, x : x + a]
    values = tensor(crop)
    result.update(
        score=predict(values), box=[x / w, y / h, a / w, b / h], crop=preview(crop, 280)
    )
    return result, values


def summarize(rows):
    scores = [r["score"] for r in rows if r["score"] is not None]
    return dict(
        frames=len(rows),
        scored=len(scores),
        median=float(np.median(scores)) if scores else None,
        peak=max(scores, default=None),
        coverage=len(scores) / len(rows) if rows else 0,
    )


def analyze(stream, explain=True):
    rows = []
    peak = None
    best = None
    for index, time, rgb in stream:
        row, values = analyze_frame(rgb, time, index)
        rows.append(row)
        if values is not None and (peak is None or row["score"] > peak["score"]):
            peak, best = row, values
    if not rows:
        raise ValueError("No decodable frames.")
    if explain and peak is not None:
        peak["sensitivity"] = sensitivity(best, peak["score"])
    return dict(summary=summarize(rows), samples=rows)
