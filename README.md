# OverOCR

Lightweight, offline OCR for on-screen text. The first model, **OverOCR-JA-PP-OCRv6**, reads one line of horizontal Japanese at a time. It targets small dialogue, thin UI lettering and low-resolution game text.

[Download v1.0.1 (ZIP)](https://github.com/Hon-Lu/OverOCR/releases/download/v1.0.1/OverOCR-JA-PP-OCRv6-v1.0.1.zip) · [Hugging Face](https://huggingface.co/hon-lu/OverOCR-JA-PP-OCRv6) · [Checksums](SHA256SUMS) · [Integration guide](docs/INFERENCE.md)

## Try it on CPU

Extract the [release ZIP](https://github.com/Hon-Lu/OverOCR/releases/download/v1.0.1/OverOCR-JA-PP-OCRv6-v1.0.1.zip) and open a terminal in the extracted folder. The archive includes the models, configuration, dictionary and examples. Use Python 3.11 in a fresh environment.

```sh
python -m pip install -r requirements.txt
python overocr.py examples/line.png
python overocr.py examples/pixel.png --pixel
python verify.py
```

| Input | Expected text |
| --- | --- |
| ![Single Japanese line](examples/line.png) | 冒険を始めよう |
| ![Two rows of bitmap text](examples/pixel.png) | 冒険を始めよう <br> 記録を残す |

For your own image, use `python overocr.py my-line.png` on an opaque single-line crop. For multiple images, initialize one reader and reuse it.

```python
from PIL import Image
from overocr import Reader

reader = Reader()
with Image.open("examples/line.png") as image:
    text, route = reader.read(image)
print(text)
```

## Choose the files

| File | Size | When to use it |
| --- | ---: | --- |
| [`config.json`](config.json) | 539 B | Local file names, preprocessing, CTC mapping and version information. |
| `rec.onnx` | 21.34 MB | Start here for CPU. Variable width, full CTC probabilities. |
| `dict.txt` | 76 KB | Required for both recognizer graphs. |
| `rec-640.onnx` | 21.30 MB | Optional fixed-width export for Windows DirectML. Uses the same learned recognizer. |
| `pixel-det.onnx` | 0.51 MB | Optional row finder trained separately for small pixel panels at native resolution. |

For a CPU reader with pre-cropped lines, download `config.json`, `rec.onnx` and `dict.txt` together. Keep the [license](LICENSE) and [notices](NOTICE) when redistributing. The reference code uses ONNX Runtime, NumPy and Pillow. It runs offline after setup.

### Windows DirectML

Use a separate environment for DirectML. Install only one ONNX Runtime package per environment.

```sh
python -m pip install -r requirements-dml.txt
python overocr.py examples/line.png --device dml
python verify.py --dml
```

The example constructs the width masks for you. Lines wider than 640 pixels after resizing to height 48 use the dynamic CPU graph. GPU speed depends on line length, drivers and competing workloads. See the [tensor contracts](docs/INFERENCE.md) for the two input layouts and CTC decoding.

## What improved

In an [internal evaluation](docs/EVALUATION.md) on 3,914 horizontal Japanese lines from 967 game screenshots, replacing the stock PP-OCRv6 small reader and decoding path in OverTranslate 2.16.0 improved normalized exact matches from **2,626 to 3,014**. The swap corrected 467 lines and broke 79 previously correct ones. Character error rate fell from 9.58% to 6.95%.

This measures the reader inside a host pipeline. The public examples are installation checks. The evaluation includes development data and AI-assisted labels. It does not establish accuracy on arbitrary titles. Small kana, punctuation, uncommon names and badly clipped lines can still be difficult. Use a separate detector for full screenshots. Vertical manga and general multilingual OCR are outside the intended scope.

## Origin and license

OverOCR-JA-PP-OCRv6 combines two branches fine-tuned on synthetic text. Its upstream recognizers are [PaddlePaddle/PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) and [Kellenok/PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga). The latter used [Manga109-s](https://huggingface.co/datasets/hal-utokyo/Manga109-s) and additional [web and synthetic material](https://huggingface.co/Kellenok/PP-OCRv6_manga/discussions/3). The upstream web material has no itemized rights inventory here. No training images, game captures or font files are distributed.

Released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [model provenance](docs/PROVENANCE.md) for the pinned revisions, changes, data sources and credits. This independent release includes inference code and weights. It does not include an OverTranslate application update.

## Using a Git checkout

The GitHub source tree contains reference code, documentation, sample images and the versioned [file manifest](manifest.json). Get the configuration and four inference files from the [matching Hugging Face tag](https://huggingface.co/hon-lu/OverOCR-JA-PP-OCRv6/tree/v1.0.1). From the v1.0.1 checkout, with the CPU requirements installed, run

```sh
python -m pip install huggingface_hub
hf download hon-lu/OverOCR-JA-PP-OCRv6 config.json rec.onnx rec-640.onnx pixel-det.onnx dict.txt --revision v1.0.1 --local-dir models
python verify.py --models models
python overocr.py examples/line.png --models models
```

For single-line CPU recognition, use this smaller download with the same checkout and `--models models`. The full verification suite needs all five files.

```sh
hf download hon-lu/OverOCR-JA-PP-OCRv6 config.json rec.onnx dict.txt --revision v1.0.1 --local-dir models
```

Hugging Face [counts requests for `config.json`](https://huggingface.co/docs/hub/models-download-stats). Both Hub commands include this file. Downloading only the ONNX files bypasses that counter. GitHub tracks its own release downloads separately. The reader loads its configuration locally without contacting the Hub during inference.
