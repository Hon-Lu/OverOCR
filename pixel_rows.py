"""Minimal CPU decoder for the optional 1x horizontal pixel-row detector."""
import numpy as np


def components(active):
    """Yield the coordinates of each eight-connected set of centers."""
    height, width = active.shape
    for y, x in zip(*np.nonzero(active)):
        if not active[y, x]:
            continue
        active[y, x] = False
        group = [(int(y), int(x))]
        for row, col in group:
            for i in range(max(0, row - 1), min(height, row + 2)):
                for j in range(max(0, col - 1), min(width, col + 2)):
                    if active[i, j]:
                        group.append((i, j))
                        active[i, j] = False
        if len(group) >= 3:
            yield np.asarray(group).T


def find_rows(detector, image):
    """Return Pillow crop boxes in the input's native pixel coordinates."""
    w, h = image.size
    if w * h > 1_000_000:
        raise ValueError("Pass a small 1x panel to the pixel-row example.")
    pad = 6
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    padded = np.pad(rgb, ((pad, pad + (-h) % 4), (pad, pad + (-w) % 4), (0, 0)), mode="edge")
    batch = np.ascontiguousarray((padded / 127.5 - 1).transpose(2, 0, 1)[None])
    maps, = detector.run(None, {"image": batch})
    logits, dy, log_height, dl, dr = maps[0]
    candidates = []
    for y, x in components(logits >= np.log(0.52 / 0.48)):
        lo, hi = x.min(), x.max()
        scores = 1 / (1 + np.exp(-logits[y, x]))
        if hi <= lo or scores.mean() < 0.63 or scores.max() < 0.69:
            continue
        center = np.average(2 * y + 1 + 5 * dy[y, x], weights=scores) - pad
        height = np.average(10 * np.exp(log_height[y, x].clip(-1.4, 1.4)), weights=scores)
        if height < 4 or not 0 <= center < h:
            continue
        left = (2 * x + 1 - (12 * dl[y, x]).clip(0, 11))[x <= lo + 1].mean() - pad
        right = (2 * x + 1 + (12 * dr[y, x]).clip(0, 11))[x >= hi - 1].mean() - pad
        if right - left < 0.48 * height or left >= w or right < 0:
            continue
        margin = height * 0.19 + 0.45
        half = height * 0.595
        x0, x1 = max(0, round(left - margin)), min(w, round(right + margin))
        y0, y1 = max(0, round(center - half)), min(h, round(center + half))
        if x1 - x0 >= 5 and y1 - y0 >= 4:
            candidates.append((float(scores.mean()), (x0, y0, x1, y1)))
    top = sorted(candidates, reverse=True)[:256]
    return sorted((box for _, box in top), key=lambda box: (box[1], box[0]))
