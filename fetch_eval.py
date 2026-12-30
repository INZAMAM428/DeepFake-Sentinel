"""Fetch a fixed subset for the optional evaluation. No pictures are committed."""

import concurrent.futures
import hashlib
import json
import subprocess

from assets import ROOT

REVISION = "d8b189507fc026b3e0c794a06c318cb13d0c8743"
SOURCE = "https://huggingface.co/datasets/Sowaiba01/Deepfake/resolve/" + REVISION
BASE = ROOT / "data/deepguard"


def download(entry):
    dest = BASE / entry["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        not dest.is_file()
        or hashlib.sha256(dest.read_bytes()).hexdigest() != entry["sha256"]
    ):
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "1",
                "--max-time",
                "40",
                SOURCE + "/" + entry["path"],
                "-o",
                str(dest),
            ],
            check=True,
        )
    if hashlib.sha256(dest.read_bytes()).hexdigest() != entry["sha256"]:
        dest.unlink()
        raise ValueError("Image failed verification")
    return dest.name


if __name__ == "__main__":
    manifest = json.loads((ROOT / "docs/subset.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for filename in pool.map(download, manifest):
            print(filename, flush=True)
