"""Check the release payload and exercise both recognizer graphs and the detector."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from overocr import HERE, Reader, decode, load_config, masks_for, open_session, read_alphabet
from pixel_rows import find_rows


def check(condition, message):
    if not condition:
        raise SystemExit(f"Check failed: {message}")


def verify(models, dml=False):
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    names = ("config.json", "rec.onnx", "rec-640.onnx", "pixel-det.onnx", "dict.txt")
    check(set(names) == set(manifest["files"]), "release files")
    for name in names:
        info = manifest["files"][name]
        path = models / name
        check(path.stat().st_size == info["bytes"], f"size of {name}")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], f"SHA-256 of {name}")
        print(f"SHA-256 OK  {name}")

    config = load_config(models)
    for key in ("model", "version", "ctc"):
        check(config[key] == manifest[key], f"config {key}")
    files = config["files"]
    check(set(files.values()) | {"config.json"} == set(manifest["files"]), "config files")
    alphabet = read_alphabet(models / files["dictionary"])
    check(len(alphabet) == 19055, "alphabet length")
    check(decode([0, 1, 1, 0, 1, 19054, 19054], alphabet) == "!! ", "CTC repeats and space")
    dynamic = Reader(models)
    fixed = Reader(models, "dml" if dml else "cpu-640")
    with Image.open(HERE / "examples/line.png") as image:
        for reader in (dynamic, fixed):
            text, route = reader.read(image)
            check(text == "冒険を始めよう", f"single line on {route}: {text!r}")
            print(f"{text}  [{route}]")
        for width in (95, 96, 97, 100, 101, 319, 640):
            masks, steps = masks_for(width)
            check(masks.shape == (1, 1, 1, 800), "mask shape")
            check(steps == (width + 3) // 8, f"step count for width {width}")
            sample = image.resize((width, 48))
            check(dynamic.read(sample)[0] == fixed.read(sample)[0], f"graph agreement at {width}")
        wide = image.resize((641, 48))
        check(fixed.read(wide) == dynamic.read(wide), "CPU fallback at width 641")

    detector = open_session(models / files["pixel_detector"])
    with Image.open(HERE / "examples/pixel.png") as panel:
        rows = find_rows(detector, panel)
        check(len(rows) == 2, f"found {len(rows)} pixel rows")
        for reader in (dynamic, fixed):
            lines = [reader.read(panel.crop(box))[0] for box in rows]
            check(lines == ["冒険を始めよう", "記録を残す"], f"pixel lines: {lines}")
    print("OK  graph agreement, width fallback, pixel detection and recognition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=HERE)
    parser.add_argument("--dml", action="store_true", help="test rec-640.onnx on DirectML")
    args = parser.parse_args()
    verify(args.models, args.dml)
