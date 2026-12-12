"""Tissue mask from a low-resolution image: HSV saturation + Otsu + morphology."""
import cv2
import numpy as np


def tissue_mask(rgb, mask_mpp, cfg):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = cv2.medianBlur(hsv[..., 1], cfg["median_blur"])
    if cfg["tissue_threshold"] == "otsu":
        thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Otsu alone is too strict on pale slides (background sat ~0-2, pale tissue ~8-25), so clamp it
        thr = min(max(thr, cfg["min_saturation"]), cfg["max_saturation"])
    else:
        thr = float(cfg["tissue_threshold"])
    mask = (sat > thr) & (hsv[..., 2] > cfg["max_value_for_dark"])
    mask = mask.astype(np.uint8)

    k = max(1, int(round(cfg["morph_kernel_um"] / mask_mpp)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    min_px = cfg["min_component_um2"] / (mask_mpp ** 2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab].astype(np.uint8), float(thr)
