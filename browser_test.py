"""Exercise real ONNX inference, frame selection, abstention and exports."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image
from playwright.sync_api import sync_playwright

from test_sentinel import video


def check(p, tmp):
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.set_default_timeout(110000)
    p.goto("http://127.0.0.1:8003")
    p.wait_for_selector("#tiles button")
    p.wait_for_function("document.querySelector('#frame').naturalWidth>0")
    assert p.locator("#tiles button").count() == 16
    p.screenshot(path="docs/dashboard.png", full_page=True)
    p.click("#original")
    assert not p.is_visible("#box")
    p.click("#detect")
    assert p.is_visible("#box")
    p.uncheck("#explain")
    p.select_option("#count", "6")
    path = tmp / "test.avi"
    video(path)
    p.set_input_files("#file", path)
    p.wait_for_selector("#strip button")
    assert p.locator("#strip button").count() == 6
    p.locator("#strip button").last.click()
    assert "Frame 11" in p.inner_text("#where")
    for fmt in ["json", "csv"]:
        with p.expect_download() as d:
            p.click("#" + fmt)
        name = d.value.path()
        if fmt == "json":
            report = json.loads(name.read_text())
            assert (
                report["summary"]["scored"] > 0 and "image" not in report["samples"][0]
            )
        else:
            with name.open() as f:
                assert len(list(csv.DictReader(f))) == 6
    blank = tmp / "blank.png"
    Image.new("RGB", (256, 256), "white").save(blank)
    p.set_input_files("#file", blank)
    p.wait_for_function("document.querySelector('#mark').textContent==='No score'")
    p.set_viewport_size({"width": 390, "height": 844})
    assert p.evaluate("document.body.scrollWidth") <= 390
    p.click("#clear")
    assert not p.is_visible("#review")
    assert not errors, errors


if __name__ == "__main__":
    proc = subprocess.Popen([sys.executable, "app.py"])
    try:
        for i in range(100):
            if proc.poll() is not None:
                raise RuntimeError("Server failed to start")
            try:
                if httpx.get("http://127.0.0.1:8003/", trust_env=False).is_success:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
            browser = pw.chromium.launch(
                executable_path=os.getenv("CHROME_BIN"), args=["--disable-gpu"]
            )
            try:
                check(
                    browser.new_page(viewport={"width": 1380, "height": 980}), Path(tmp)
                )
            finally:
                browser.close()
    finally:
        proc.terminate()
        proc.wait()
