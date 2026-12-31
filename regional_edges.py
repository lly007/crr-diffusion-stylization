"""Measure unmatched output edges at the original content resolution."""

import cv2
import numpy as np
from PIL import Image


def regional_edges(content, output):
    """Reconstruct the latent mask on CPU and project it back to input pixels."""
    w, h = output.size
    rgb = np.asarray(content.resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255
    gray = rgb.mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy + 1e-8), (5, 5), 1.0)
    m = cv2.resize(mag, (w // 8, h // 8), interpolation=cv2.INTER_LINEAR)
    norm = np.clip(m / max(np.quantile(m, 0.99), 1e-6), 0, 1)
    weight = np.exp(-3.5 * norm).astype(np.float16)
    ws = cv2.resize(weight.astype(np.float32), content.size, interpolation=cv2.INTER_NEAREST_EXACT)
    a = cv2.Canny(np.array(content.convert("L")), 80, 160)
    b = cv2.Canny(np.array(output.resize(content.size, Image.Resampling.BILINEAR).convert("L")), 80, 160)
    kernel = np.ones((3, 3), np.uint8)
    matched = (b > 0) & (cv2.dilate(a, kernel) > 0)
    unmatched = (b > 0) & ~matched
    row = {
        "precision": matched.sum() / ((b > 0).sum() + 1e-8),
        "recall": ((a > 0) & (cv2.dilate(b, kernel) > 0)).sum() / ((a > 0).sum() + 1e-8),
        "edge_pixels": 1000 * (b > 0).mean(),
        "matched": 1000 * matched.mean(),
        "unmatched": 1000 * unmatched.mean(),
    }
    for key, mask in (("low", ws >= .5), ("high", ws < .5), ("flat", ws >= .8)):
        row[key] = 1000 * (unmatched & mask).mean()
        row[key + "_fraction"] = mask.mean()
        row[key + "_dens"] = row[key] / mask.mean() if mask.any() else np.nan
    return row
