# Changelog

## [v1.0.1](https://github.com/Hon-Lu/OverOCR/releases/tag/v1.0.1) · 2026-12-27

- Added the local `config.json` used by the reference reader and recognized by Hugging Face for download statistics.
- Updated the [Hub snapshot](https://huggingface.co/hon-lu/OverOCR-JA-PP-OCRv6/tree/v1.0.1), CPU download example and integrity checks to include the configuration.
- Kept the v1.0.0 ONNX graphs and dictionary byte-for-byte identical. Existing v1.0.0 model folders can use the configuration supplied with the new reader.

## [v1.0.0](https://github.com/Hon-Lu/OverOCR/releases/tag/v1.0.0) · 2026-12-27

Initial release of [OverOCR-JA-PP-OCRv6](https://huggingface.co/hon-lu/OverOCR-JA-PP-OCRv6/tree/v1.0.0) for horizontal Japanese screen text.

- Added the dynamic-width FP32 recognizer, its 19,053-symbol dictionary and a fixed-width DirectML export with internal masking.
- Added a separately trained row detector for native-resolution pixel text.
- Included Python examples, installation checks, file hashes, source attribution and aggregate evaluation results.

The version identifies this OverOCR release. PP-OCRv6 in the model name identifies the upstream model family.
