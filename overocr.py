"""Read one horizontal Japanese line with the OverOCR v1 ONNX files."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"


def open_session(path, provider=CPU):
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} unavailable. Check your ONNX Runtime package.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    if provider == DML:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"Could not start {provider} for {path.name}")
    return session


def load_config(models):
    path = models / "config.json"
    if not path.exists():
        # Support the original v1.0.0 weight-only folders with this reader's config.
        path = HERE / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["model"] != "OverOCR-JA-PP-OCRv6":
        raise ValueError("Unsupported OverOCR model or configuration version")
    rec = config["recognition"]
    if (rec["height"], rec["fixed_width"], rec["channel_order"]) != (48, 640, "BGR"):
        raise ValueError("Unexpected input layout for the v1 graphs")
    if not math.isfinite(rec["mean"]) or not math.isfinite(rec["std"]) or rec["std"] <= 0:
        raise ValueError("Invalid normalization parameters")
    if config["ctc"] != {"classes": 19055, "blank": 0, "space": 19054}:
        raise ValueError("Unexpected CTC mapping for the v1 graphs")
    for name in config["files"].values():
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:onnx|txt)", name):
            raise ValueError("Expected a local model filename")
    return config


def read_alphabet(path):
    symbols = path.read_text(encoding="utf-8").splitlines()
    if len(symbols) != 19053:
        raise ValueError("Expected the 19,053 symbols from the v1 dictionary")
    return ["", *symbols, " "]


def decode(ids, alphabet):
    """Greedy CTC. A blank breaks a repetition, so A blank A yields AA."""
    previous = 0
    text = []
    for index in ids:
        if index and index != previous:
            text.append(alphabet[index])
        previous = index
    return "".join(text)


def prepare_line(image, *, height=48, mean=127.5, std=127.5):
    width = max(8, (height * image.width) // image.height)
    if width > 4096:
        raise ValueError("Split this long line into shorter crops before inference.")
    line = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    bgr = np.asarray(line, dtype=np.float32)[:, :, ::-1]
    chw = (bgr.transpose(2, 0, 1) - mean) / std
    return np.ascontiguousarray(chw[None])


def masks_for(width):
    """Pack feature, mean-pool and attention masks for rec-640.onnx."""
    if not 8 <= width <= 640:
        raise ValueError("Expected a resized width between 8 and 640")
    a, b, c = (width + 1) // 2, (width + 3) // 4, (width + 3) // 8
    masks = np.zeros(800, dtype=np.float32)
    masks[:a] = 1
    masks[320:320 + b] = 1
    masks[480:480 + b] = 160 / b
    masks[640:640 + c] = 1
    masks[720 + c:] = -10000
    return masks.reshape(1, 1, 1, 800), c


class Reader:
    """Sessions are loaded only when needed. Reuse a Reader across calls."""

    def __init__(self, models=HERE, device="cpu"):
        self.models = Path(models)
        config = load_config(self.models)
        self.files = config["files"]
        self.recognition = config["recognition"]
        self.alphabet = read_alphabet(self.models / self.files["dictionary"])
        if device not in ("cpu", "dml", "cpu-640"):
            raise ValueError("Unknown device")
        self.device = device
        self.dynamic = None
        self.fixed = None

    def read(self, image):
        """Return (raw text, selected graph and primary session provider)."""
        rec = self.recognition
        x = prepare_line(image, height=rec["height"], mean=rec["mean"], std=rec["std"])
        width = x.shape[-1]
        if self.device == "cpu" or width > rec["fixed_width"]:
            graph = self.files["recognizer"]
            if self.dynamic is None:
                self.dynamic = open_session(self.models / graph)
            scores, = self.dynamic.run(None, {"x": x})
            ids = scores[0].argmax(axis=-1)
            session = self.dynamic
        else:
            graph = self.files["fixed_recognizer"]
            if self.fixed is None:
                provider = DML if self.device == "dml" else CPU
                self.fixed = open_session(self.models / graph, provider)
            masks, steps = masks_for(width)
            padded = np.pad(x, ((0, 0), (0, 0), (0, 0), (0, rec["fixed_width"] - width)))
            top, = self.fixed.run(None, {"x": padded, "masks": masks})
            ids = top[0, :steps, 1].astype(np.int64)
            session = self.fixed
        return decode(ids, self.alphabet), f"{graph} / {session.get_providers()[0]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="a tightly cropped line or a native pixel panel")
    parser.add_argument("--models", type=Path, default=HERE, help="directory with config.json, ONNX files and dictionary")
    parser.add_argument("--device", choices=("cpu", "dml", "cpu-640"), default="cpu")
    parser.add_argument("--pixel", action="store_true", help="find rows in a 1x pixel panel first")
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    reader = Reader(args.models, args.device)
    if args.pixel:
        from pixel_rows import find_rows
        detector = open_session(args.models / reader.files["pixel_detector"])
        boxes = find_rows(detector, image)
        if not boxes:
            parser.exit(1, "No pixel rows detected.\n")
        for box in boxes:
            text, route = reader.read(image.crop(box))
            print(f"{box}  {text}  [{route}]")
    else:
        text, route = reader.read(image)
        print(f"{text}  [{route}]")


if __name__ == "__main__":
    main()
