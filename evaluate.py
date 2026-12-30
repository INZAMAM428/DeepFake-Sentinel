"""Image-level evaluation with explicit abstention and paired sensitivity checks."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from assets import REV, ROOT
from detector import analyze_frame, read_image


def metrics(rows):
    scored = [x for x in rows if x["score"] is not None]
    counts = {
        label: sum(x["label"] == label for x in rows) for label in ("real", "fake")
    }
    misses = {
        label: sum(x["label"] == label and x["score"] is None for x in rows)
        for label in counts
    }
    result = dict(total=len(rows), scored=len(scored), counts=counts, abstained=misses)
    y = [int(x["label"] == "fake") for x in scored]
    if len(set(y)) < 2:
        return result
    s = np.array([x["score"] for x in scored])
    pred = s >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    result.update(
        auroc=float(roc_auc_score(y, s)),
        average_precision=float(average_precision_score(y, s)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )
    return result


def run(root, official=False):
    if official:
        entries = json.loads((ROOT / "docs/subset.json").read_text())
    else:
        entries = [
            {"path": p.relative_to(root).as_posix()}
            for label in ("real", "fake")
            for p in sorted((root / label).glob("*"))
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
    if not entries:
        raise ValueError("Provide real/ and fake/ folders")
    rows = []
    for entry in entries:
        data = (root / entry["path"]).read_bytes()
        if official and hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Evaluation file mismatch")
        rgb = read_image(data)
        r, _ = analyze_frame(rgb)
        rows.append(
            dict(
                label=entry["path"].split("/")[0],
                score=r["score"],
                faces=r["face_count"],
            )
        )
    return {
        "model_revision": REV,
        "threshold": 0.5,
        "dataset": "DeepGuard paired subset" if official else "local folders",
        "summary": metrics(rows),
        "results": rows,
    }


def stability():
    from assets import SAMPLE

    im = Image.open(SAMPLE).convert("RGB")
    rows = []
    for mode in ["original", "jpeg85", "jpeg50", "center crop"]:
        rgb = np.array(im)
        if mode.startswith("jpeg"):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=int(mode[-2:]))
            rgb = read_image(buf.getvalue())
        elif mode == "center crop":
            rgb = rgb[32:480, 32:480]
        row, _ = analyze_frame(rgb)
        rows.append(
            dict(transform=mode, score=row["score"], face_count=row["face_count"])
        )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path)
    cli.add_argument("--stability", action="store_true")
    args = cli.parse_args()
    result = (
        stability()
        if args.stability
        else run(args.data or ROOT / "data/deepguard", args.data is None)
    )
    print(json.dumps(result, indent=2))
