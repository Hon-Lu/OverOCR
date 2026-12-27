# ONNX integration

Start with a tightly cropped, opaque, horizontal line. Keep all glyphs and a small border. Composite transparent overlays against their intended background before recognition. The [Python example](../overocr.py) demonstrates preprocessing and greedy decoding.

## Loading the configuration

The v1.0.1 reader loads [config.json](../config.json) once when you construct a `Reader`. Place it alongside `rec.onnx` and `dict.txt` in the local model directory. `files` names the graphs and dictionary, `recognition` defines the input layout and normalization, and `ctc` describes the class mapping. `version` identifies the package. `weights_version` identifies the original v1.0.0 ONNX exports.

For existing v1.0.0 weight directories without a configuration, the reader uses the copy of `config.json` alongside `overocr.py`. An existing configuration that fails validation raises an error. The full v1.0.1 verification command checks the downloaded configuration and all four inference files against the release manifest.

## Dynamic recognizer

| Name | Type and shape | Meaning |
| --- | --- | --- |
| `x` | float32 `[1, 3, 48, W]` | BGR, channel first, scaled to [-1, 1] |
| `fetch_name_0` | float32 `[1, T, 19055]` | CTC class probabilities |

Resize the crop to height 48 with bilinear interpolation. Use `W = max(8, floor(48 × width / height))`. The reference script caps W at 4096 to bound memory. Split unusually long text at natural boundaries. Preserve the logical width without extra padding. Normalize each BGR byte using `(value - 127.5) / 127.5`. Use the time dimension returned by the runtime.

Read `dict.txt` as UTF-8, one symbol per line. Avoid trimming symbol content. Class 0 is the CTC blank, classes 1 through 19053 follow the dictionary, and class 19054 is a literal space. Greedy decoding selects the highest probability at each step, collapses adjacent runs, then removes blanks. A blank can separate identical characters. No extra softmax is required.

## Fixed-width recognizer

Use `rec-640.onnx` for DirectML with a single line of logical width `8 ≤ W ≤ 640`. The input has the same scaling and BGR order. Place the line at the left of a zero-filled normalized tensor. Preserve W before padding. Switch to the dynamic CPU graph for wider crops.

| Name | Type and shape | Meaning |
| --- | --- | --- |
| `x` | float32 `[1, 3, 48, 640]` | Left-aligned line |
| `masks` | float32 `[1, 1, 1, 800]` | Concatenated segments below |
| `jp_top` | float32 `[1, 80, 2]` | Per step, maximum probability followed by class index |

Set `a = (W + 1) // 2`, `b = (W + 3) // 4` and `c = (W + 3) // 8` using integer division.

| Offset | Length | Valid prefix | Prefix value | Remaining value |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 320 | a | 1 | 0 |
| 320 | 160 | b | 1 | 0 |
| 480 | 160 | b | 160 / b | 0 |
| 640 | 80 | c | 1 | 0 |
| 720 | 80 | c | 0 | -10000 |

Decode only the first `c` steps. Cast the second output field to an integer class ID before CTC decoding. Extra right padding without the masks can change results inside the valid line. Floating-point differences between providers can change close decisions.

For DirectML use sequential execution, disable memory patterns, and reuse the session. The CLI reports the selected graph and primary session provider. Some operators may run on CPU. A width over 640 uses `rec.onnx` on CPU even if `--device dml` was selected. Keep the two graphs together for this path. The `cpu-640` option exercises the fixed graph on CPU for debugging.

## Optional pixel-row detector

Use `pixel-det.onnx` on a small panel at its **native pixel scale**. If the panel was enlarged by an integer factor, recover the original grid first. The provided decoder assumes that this has already been done. Ordinary UI screenshots need a general text detector or manual cropping.

- `image` is float32 `[1, 3, H, W]` with **RGB** channels. The recognizers use BGR. Scale bytes to [-1, 1]. Replicate six border pixels on all sides and extend the bottom and right edges until both dimensions are divisible by four.
- `rows` is float32 `[1, 5, H/2, W/2]`. The five channels encode a center logit, vertical offset, log height, left distance and right distance.
- [pixel_rows.py](../pixel_rows.py) thresholds center probabilities, groups eight-connected locations, estimates row geometry, removes padding and clips each crop. Returned boxes follow Pillow's left, top, right, bottom convention.

## Validation

Run `python verify.py` for CPU or `python verify.py --dml` for DirectML. Use `--models DIRECTORY` when weights are stored separately. The test verifies published file hashes, CTC repeated characters and spaces, two generated examples, seven logical widths and the 641-pixel fallback. The [v1.0.1 manifest](../manifest.json) covers the configuration and the unchanged v1.0.0 exports.
