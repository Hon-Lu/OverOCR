# Evaluation

These internal results describe horizontal Japanese text in selected game screenshots. The most relevant comparison for integrating the recognizer is **baseline versus reader swap**. It measures what happened when a host OCR pipeline changed its recognizer and decoding path while keeping the original detector.

| System | Exact lines | Accuracy | Character errors | CER | Missed lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| OverTranslate 2.16.0 baseline | 2,626 | 67.09% | 3,583 | 9.58% | 251 |
| Reader swap | 3,014 | 77.01% | 2,598 | 6.95% | 207 |
| Full research prototype | 3,088 | 78.90% | 2,129 | 5.69% | 154 |

Across 3,914 reference lines, the reader swap corrected 467 baseline errors and introduced 79 regressions. That is a net gain of 388 lines, or 9.91 percentage points calculated from unrounded counts. The full prototype also used selective pixel-row detection, crop adjustments and small-text preprocessing. Its results require additional application logic outside this release. The reference Python script reads supplied line crops and includes a simple pixel-panel example.

## What was measured

- The 11 batches total 967 images, 533 normalized title groups and 37,407 reference characters. Selection favored challenging dialogue and UI text, including thin strokes, bitmap lettering, low contrast and small kana. Each image is counted once for this comparison, with its original crop.
- The baseline used PP-OCRv6 tiny detection and PP-OCRv6 small recognition in the host application. The reader swap used the dynamic-width OverOCR recognizer with fast greedy CTC decoding. All three rows use the CPU pipeline.
- Detected blocks were assigned to reference lines by position. A block could only match one line. Multiple blocks on a line were joined left to right. A reference line with no assigned block counts as a miss. Misses contribute to character errors.
- Exact line accuracy uses Unicode NFKC normalization and ignores whitespace. Punctuation still counts. Character error rate (CER) is total Levenshtein edits divided by the total number of normalized reference characters.
- The [batch counts](evaluation.json) include corrections and regressions relative to baseline. The final row sums the other rows. Do not add the original two batches to that total again.

## Interpretation and limitations

The labels were transcribed with AI assistance and have not been independently audited by humans. The batches include development material used to compare candidates. They share visual conventions and may share vocabulary. This is an internal comparison with possible label noise and selection bias. Results on new titles may differ.

These are reference-line scores. They do not measure all spurious detections, complete-screen correctness, vertical Japanese, handwriting or other languages. A correct line can still become incorrect after a crop moves. The specialist detector can miss ordinary anti-aliased text. Always test on representative images from your application.

The evaluation images and transcriptions remain private. The public examples are synthetic checks of installation, inference and decoding only. No latency or accelerator speedup is guaranteed. The fixed graph can be slower on short lines, and longer lines require a second session for CPU fallback.
