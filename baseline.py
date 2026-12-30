"""Trainable texture comparison for user-provided, source-separated datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector import read_image
from evaluate import metrics


def features(image):
    im = Image.fromarray(image).resize((128, 128))
    x = np.asarray(im, float) / 255
    blurred = np.asarray(im.filter(ImageFilter.GaussianBlur(1)), float) / 255
    residual = x - blurred
    dx = np.diff(x, axis=1)
    dy = np.diff(x, axis=0)
    boundary = np.abs(dx[:, 7::8, :]).mean()
    return np.r_[
        x.mean((0, 1)),
        x.std((0, 1)),
        np.abs(residual).mean((0, 1)),
        np.std(residual, axis=(0, 1)),
        np.abs(dx).mean((0, 1)),
        np.abs(dy).mean((0, 1)),
        boundary / (np.abs(dx).mean() + 1e-6),
    ]


def load(root, seen):
    X = []
    y = []
    for label, folder in enumerate(["real", "fake"]):
        files = sorted(
            p
            for p in (root / folder).glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".webp", ".png"}
        )
        if not files:
            raise ValueError(f"Missing images under {root / folder}")
        for path in files:
            x = read_image(path.read_bytes())
            key = hashlib.sha256(x.tobytes()).hexdigest()
            if key in seen:
                raise ValueError("Duplicate decoded image: " + str(path))
            seen.add(key)
            X.append(features(x))
            y.append(label)
    return np.array(X), np.array(y)


def train(train_dir, test_dir, out=None):
    seen = set()
    X, y = load(train_dir, seen)
    xt, yt = load(test_dir, seen)
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    ).fit(X, y)
    pred = model.predict_proba(xt)[:, 1]
    if out:
        scale, lr = model.steps[0][1], model.steps[1][1]
        np.savez_compressed(
            out,
            center=scale.mean_,
            scale=scale.scale_,
            weights=lr.coef_[0],
            bias=lr.intercept_[0],
        )
    return dict(
        train_images=len(X),
        summary=metrics(
            [
                dict(label="fake" if cls else "real", score=float(s))
                for cls, s in zip(yt, pred)
            ]
        ),
    )


def infer(model, path):
    x = features(read_image(path.read_bytes()))
    with np.load(model, allow_pickle=False) as params:
        z = ((x - params["center"]) / params["scale"]) @ params["weights"] + params[
            "bias"
        ]
    return float(1 / (1 + np.exp(-np.clip(z, -100, 100))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--model", type=Path, default=Path("texture.npz"))
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.image:
        result = {"texture_score": infer(args.model, args.image)}
    elif args.train and args.test:
        result = train(args.train, args.test, args.model)
    else:
        parser.error("Provide --train and --test, or --image")
    print(json.dumps(result, indent=2))
