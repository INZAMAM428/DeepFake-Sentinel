# DeepFake Sentinel

Local image and video review by [INZAMAM428](https://github.com/INZAMAM428). Inspect a face crop, compare sampled frames and see which parts of a crop affect a vision transformer's output. Runs on a CPU.

**Research use only.** On the small paired evaluation below, the model missed 13 of 30 scored face swaps and flagged 14 of 30 scored real images. Never rely on it to authenticate media or make decisions about a person.

![DeepFake Sentinel showing a false alarm on a genuine NASA photograph](docs/dashboard.png)

## Run on Windows

1. Install 64-bit Python 3.12 with the `python` command available.
2. [Download the project](https://github.com/INZAMAM428/DeepFake-Sentinel/archive/refs/heads/main.zip), extract the ZIP and double-click **Start-Windows.cmd**.
3. Wait for the local server. Open [http://127.0.0.1:8003](http://127.0.0.1:8003). Use Ctrl+C in the terminal to stop.

First setup installs dependencies, a pinned 343 MB ONNX model and a sample photograph. The asset installer checks SHA-256 digests before using downloaded files. For subsequent offline sessions, run `.venv\Scripts\python.exe app.py` from the project directory.

### Manual setup

On Linux or macOS with Python 3.12, use the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assets.py
python app.py
```

## Using the dashboard

- The initial example is a genuine public-domain NASA photograph. It demonstrates a false alarm at the benchmark threshold. **Open media** or drop a local file to replace it.
- Choose 6, 12, 24 or 32 requested samples **before** opening a clip. Inspect the frame strip to compare responses. **View peak** returns to the highest-scoring face. Frames without a detected face carry no score.
- **Explain peak** runs 16 additional forward passes. Each pass covers one tile with neutral gray. The grid shows how much the score changes. Bright regions may correspond to important features, scene boundaries or masking artifacts. The map cannot localize a forgery.
- Export frame scores as CSV or a JSON record with boxes, sample indices, the model revision and sensitivity values. Reports omit image bytes. JSON contains the original filename. **Clear** removes the active view.

Images can be JPEG, PNG, WebP or BMP. Videos can be MP4, M4V, MOV, WebM or AVI if supported by the OpenCV decoder. Limits are 80 MiB per file, 20 megapixels per still, five minutes and nine megapixels per video frame. Variable frame rates and codec seeking make timestamps approximate. Audio is excluded.

## How it works

1. Pillow normalizes image orientation. OpenCV samples video frames over the full reported duration.
2. A frontal-face cascade searches a downscaled grayscale image. The largest detected face receives a 1.42× square crop. The selection may switch people between frames. There is no identity matching.
3. The app resizes the crop to 224 × 224 RGB, normalizes channels to [-1, 1] and runs the FP32 vision transformer using ONNX Runtime. The displayed value is the softmax score for class 1, Deepfake. It is uncalibrated.
4. The dashboard reports the median and maximum over scored frames. It also reports the number of scored and decoded frames. If there are no face detections it abstains. A brief manipulation can fall between samples or be obscured by the median.

## Measured performance

The [evaluation manifest](docs/subset.json) selects 32 indices without replacement from 5,426 matched pairs using Python's Random(42). Both labels for each index were included. No model fitting was performed on these 64 images. Overlap with the upstream model's original training sources is unknown.

| DeepGuard sample | Result |
| --- | ---: |
| Scored images | 60 / 64 |
| Abstentions | 2 real, 2 swapped |
| ROC-AUC on scored faces | 0.658 |
| Average precision on scored faces | 0.736 |
| Balanced accuracy at 0.5 | 55.0% |

| Dataset label | Score below 0.5 | Score at least 0.5 | No score |
| --- | ---: | ---: | ---: |
| Real | 16 | 14 | 2 |
| Face swap | 13 | 17 | 2 |

See the [per-image results](docs/benchmark.json). The metric denominator excludes the four abstentions. This small dataset covers a single swap method. Performance on other generators, demographic groups, real-world videos and social media reposts remains unknown. The video tests exercise the decoder and interface only.

### JPEG sensitivity

The [same real photo](docs/stability.json) scored 0.724 as a PNG, 0.599 after JPEG encoding at quality 85, and 0.591 at quality 50. Removing a 32-pixel border left the score at 0.724. These measurements illustrate why an independent source check matters.

### Reproduction

Run commands from the activated environment after model setup. The optional evaluation download uses curl and retrieves only the images listed in the manifest. Review the dataset terms before downloading.

```bash
python evaluate.py --stability
python fetch_eval.py
python evaluate.py
```

To evaluate your own permitted images, put them in `data/test/real/` and `data/test/fake/`, then run `python evaluate.py --data data/test`.

## Training a comparison model

The dashboard uses fixed pretrained weights. A separate CLI trains a lightweight logistic regression on color, residual, directional difference and compression-boundary statistics. Put labeled images under real/ and fake/ in both the training and test directories. Keep identities and source clips separate across splits. The loader rejects exact duplicate decoded images but cannot establish identity independence.

```bash
python baseline.py --train data/train --test data/test --model texture.npz
python baseline.py --model texture.npz --image data/test/real/example.jpg
```

Replace the example filename with a local image. The texture baseline uses the whole image, so compare coverage and preprocessing as well as accuracy. Its scores are separate from the reported transformer results.

## Tests and local API

```bash
python -m unittest -v
python -m pip install playwright
python -m playwright install chromium
python browser_test.py
```

The browser test starts its own server on port 8003. Stop a running instance first. It refreshes the screenshot using the sample, opens a repeated-frame test clip, checks exports and exercises abstention with an empty scene. Tests requiring downloaded assets skip when those files are absent.

Open [interactive API docs](http://127.0.0.1:8003/docs) while the app is running. The multipart endpoint is `POST /api/analyze?samples=12&explain=true` with a file field named `file`. Unlike the downloadable reports, API responses contain frame previews. Avoid logging responses.

This is a single-user local tool. Use media you have permission to inspect and keep the server bound to loopback. During processing, the framework may spool uploads to disk and video decoding uses a temporary directory. Only the built-in sample response is cached by the app. Your uploads are not sent to an inference service.

## Model and data provenance

- [Deep-Fake-Detector-v2-Model-ONNX](https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/tree/4ea3d66dfb1bedca29727c6a0c6fa061d5f3f9c9) · ONNX Community conversion of [prithivMLmods' ViT](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model). The model card lists Apache-2.0. Weights are downloaded separately.
- [DeepGuard Deepfake Dataset](https://huggingface.co/datasets/Sowaiba01/Deepfake/tree/d8b189507fc026b3e0c794a06c318cb13d0c8743) · Sowaiba Arshad, 2026. The dataset card lists MIT. The repository contains the sample manifest and measurements only.
- [NASA astronaut photograph](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) · public-domain example distributed with scikit-image. No endorsement is implied.
- The face cascade ships with opencv-python-headless. Dependencies retain their respective licenses.
