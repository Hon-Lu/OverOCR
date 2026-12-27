# Model provenance

OverOCR-JA-PP-OCRv6 v1.0.0 is an independent adaptation of the PP-OCRv6 small text recognizer. The release contains inference graphs, a dictionary and reference inference code. The training environments, intermediate checkpoints and evaluation images are outside this release.

## Inputs to the recognizer

| Source at the revision used | File | SHA-256 |
| --- | --- | --- |
| [PaddlePaddle/PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/tree/b8f84f0b80c529de40b4fbb3544b84fa7233a513) | `inference.onnx` | `5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634` |
| [Kellenok/PP-OCRv6_manga v0.3](https://huggingface.co/Kellenok/PP-OCRv6_manga/tree/d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a) | `rec/manga_rec.onnx` | `5288bd221a9a047c6b7d1ff56bb98de8c875fb613df98ebe8754946448bda540` |
| [Kellenok/PP-OCRv6_manga v0.3](https://huggingface.co/Kellenok/PP-OCRv6_manga/blob/d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a/ppocrv6_dict.txt) | `ppocrv6_dict.txt` | `4f0f8971ecb95e3a4d278985d6eaac154413e81fda0b4c941db17389580e9e9b` |

Both upstream model cards identify the weights as Apache-2.0. The original Kellenok dictionary is shipped byte-for-byte as `dict.txt`. Its line endings differ from the research copy. The 19,053 decoded entries match in order.

**Manga109-s attribution.** The upstream [PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) model used the [Manga109-s dataset](https://huggingface.co/datasets/hal-utokyo/Manga109-s). Its author also [reports](https://huggingface.co/Kellenok/PP-OCRv6_manga/discussions/3) using synthetic text and material collected from manga, webtoons and illustrations on the web. We have no itemized rights inventory for those sources. The license for these weights grants no rights to the underlying images. No upstream dataset is included. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE) for the distribution terms and credits.

## What changed

1. We aligned 151 floating-point tensors across two PP-OCRv6 small recognizers. Blank and the first 18,708 symbols share the same indices. The two final space classes were matched separately. The 345 additional character classes came from the Kellenok branch.
2. We initialized one branch from 60% Kellenok and 40% PaddlePaddle on the shared parameters. The other started from the original PaddlePaddle weights.
3. We adapted both branches on synthetic lines in four stages. Training used a reduced alphabet, CTC loss and a teacher signal to retain existing behavior. We restored the full classification heads with their character mappings before combining the branches.
4. We merged the adapted branches at 75% and 25% respectively on matched parameters. The first branch supplies all 345 extra classes. The result is a single recognizer with 19,055 CTC outputs. No voting or external language model is required.
5. We exported the same recognizer for variable widths (`rec.onnx`) and fixed width with internal masks and top-1 extraction (`rec-640.onnx`). The latter reduces the output transferred to the host. Both operate in FP32.

| Synthetic training focus | Optimizer steps per branch |
| --- | ---: |
| Small UI text, thin strokes and foreground contrast | 2,000 |
| Low-resolution bitmap text | 1,620 |
| Small and full-size kana | 1,740 |
| Numeric strings, prices and item lists | 2,450 |

Text, colors, scale, outlines, cropping and background textures were varied during synthesis. The screen captures and videos used in the OverOCR evaluation were excluded from these training inputs. Synthetic vocabulary can overlap with game text. The model selection process made use of development results.

## Pixel-row detector

`pixel-det.onnx` is a separate 125,213-parameter convolutional network trained from scratch using 18,432 procedurally generated scenes. The training generator placed glyphs and distractions on synthetic panels and computed row geometry from the rendered ink. The detector has no upstream detector weights. It predicts center evidence and four geometry channels at half resolution.

## Rendering credits

The synthetic rendering pipeline used BIZ UDGothic, BIZ UDMincho, M PLUS 1p, Zen Maru Gothic, Kaisei Decol and DotGothic16 from [Google Fonts](https://github.com/google/fonts/tree/main/ofl), [Fusion Pixel](https://github.com/TakWolf/fusion-pixel-font), [Misaki](https://littlelimit.net/misaki.htm) and [k8x12](https://littlelimit.net/k8x12.htm). See the [SIL Open Font License](https://openfontlicense.org/) and [Little Limit's terms](https://littlelimit.net/font.htm). The two sample PNGs use original example strings rendered in [BIZ UDGothic Regular](https://github.com/google/fonts/tree/main/ofl/bizudgothic). No font files are bundled.

## Integrity

The v1.0.1 package adds the [reader configuration](../config.json) and updates the reference code. The v1.0.0 ONNX files, dictionary and evaluation results remain unchanged.

[manifest.json](../manifest.json) records SHA-256 digests for the published files, the pre-metadata ONNX files and the serialized ONNX graphs. Each ONNX carries its attribution or creation notice in the model description. The serialized graph, including the parameter tensors, was compared byte-for-byte before and after adding these notices. Use the published file hashes for download verification.
