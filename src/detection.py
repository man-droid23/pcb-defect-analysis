"""Metode Inti (Tahap 5): Perbandingan deteksi cacat Absolute Image Subtraction vs. SSIM Difference Map."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .dataset import BBox


@dataclass
class DetectionResult:
    """Output deteksi cacat untuk satu metode pada satu citra uji."""

    method_name: str
    score_map: np.ndarray        # Peta perbedaan uint8 [0..255]
    raw_mask: np.ndarray         # Mask biner sebelum pembersihan morfologi
    clean_mask: np.ndarray       # Mask biner sesudah morfologi & filter area
    boxes: List[BBox]            # Bounding box kandidat cacat
    runtime_ms: float            # Waktu eksekusi CPU (milidetik)
    threshold_used: float        # Nilai ambang yang dipakai


def compute_ssim_map_opencv(
    img1: np.ndarray,
    img2: np.ndarray,
    win_size: int = 7,
    data_range: float = 255.0,
) -> np.ndarray:
    """Menghitung peta SSIM lokal (Wang et al., 2004) secara langsung menggunakan OpenCV.

    Rumus:
        SSIM(x, y) = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2))
                     / ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))
    Keunggulan implementasi ini: cepat di CPU dan transparan untuk dijelaskan di laporan/video.
    """
    x = img1.astype(np.float32)
    y = img2.astype(np.float32)
    k = win_size if win_size % 2 == 1 else win_size + 1

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = cv2.boxFilter(x, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT)
    mu_y = cv2.boxFilter(y, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = cv2.boxFilter(x * x, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT) - mu_x2
    sigma_y2 = cv2.boxFilter(y * y, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT) - mu_y2
    sigma_xy = cv2.boxFilter(x * y, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-8)
    return np.clip(ssim_map, -1.0, 1.0)


def _clean_mask_and_extract_boxes(
    raw_mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 7,
    min_area: int = 20,
    max_area: int = 50000,
    border_margin: int = 4,
    pad: int = 4,
) -> Tuple[np.ndarray, List[BBox]]:
    """Membersihkan noise dengan morfologi opening+closing lalu mengekstrak bounding box via connected components."""
    mask = raw_mask.copy()

    if open_ksize > 1:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    if close_ksize > 1:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    # Bersihkan tepi citra (berguna terutama sesudah warpPerspective pada citra terotasi)
    h, w = mask.shape[:2]
    if border_margin > 0:
        mask[:border_margin, :] = 0
        mask[-border_margin:, :] = 0
        mask[:, :border_margin] = 0
        mask[:, -border_margin:] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    boxes: List[BBox] = []

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        clean_mask[labels == lbl] = 255
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        boxes.append(
            BBox(
                xmin=max(0, x - pad),
                ymin=max(0, y - pad),
                xmax=min(w - 1, x + bw + pad),
                ymax=min(h - 1, y + bh + pad),
                label="defect",
            )
        )

    return clean_mask, boxes


def detect_subtraction_otsu(
    template_gray: np.ndarray,
    test_gray: np.ndarray,
    min_thresh_floor: int = 20,
    open_ksize: int = 3,
    close_ksize: int = 7,
    min_area: int = 20,
    border_margin: int = 4,
) -> DetectionResult:
    """Metode 1 (Baseline): Absolute Image Subtraction + Global Otsu Thresholding + Morfologi."""
    t0 = time.perf_counter()

    diff_map = cv2.absdiff(template_gray, test_gray)
    otsu_val, _ = cv2.threshold(diff_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Jaga lantai ambang agar noise sangat kecil pada citra bersih tidak ikut terdeteksi
    eff_thresh = max(float(otsu_val), float(min_thresh_floor))
    _, raw_mask = cv2.threshold(diff_map, eff_thresh, 255, cv2.THRESH_BINARY)

    clean_mask, boxes = _clean_mask_and_extract_boxes(
        raw_mask=raw_mask,
        open_ksize=open_ksize,
        close_ksize=close_ksize,
        min_area=min_area,
        border_margin=border_margin,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return DetectionResult(
        method_name="Absolute Subtraction + Otsu",
        score_map=diff_map,
        raw_mask=raw_mask,
        clean_mask=clean_mask,
        boxes=boxes,
        runtime_ms=elapsed_ms,
        threshold_used=eff_thresh,
    )


def detect_ssim_map(
    template_gray: np.ndarray,
    test_gray: np.ndarray,
    win_size: int = 7,
    min_thresh_floor: int = 35,
    open_ksize: int = 3,
    close_ksize: int = 7,
    min_area: int = 20,
    border_margin: int = 4,
) -> DetectionResult:
    """Metode 2 (Pembanding): Structural Similarity (SSIM) Difference Map + Otsu Thresholding + Morfologi."""
    t0 = time.perf_counter()

    ssim_full = compute_ssim_map_opencv(template_gray, test_gray, win_size=win_size, data_range=255.0)
    # Konversi peta kesamaan [-1..1] menjadi peta ketidaksamaan [0..255]
    dissim = np.clip((1.0 - ssim_full) * 255.0, 0, 255).astype(np.uint8)

    otsu_val, _ = cv2.threshold(dissim, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    eff_thresh = max(float(otsu_val), float(min_thresh_floor))
    _, raw_mask = cv2.threshold(dissim, eff_thresh, 255, cv2.THRESH_BINARY)

    clean_mask, boxes = _clean_mask_and_extract_boxes(
        raw_mask=raw_mask,
        open_ksize=open_ksize,
        close_ksize=close_ksize,
        min_area=min_area,
        border_margin=border_margin,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return DetectionResult(
        method_name=f"SSIM Difference Map (win={win_size})",
        score_map=dissim,
        raw_mask=raw_mask,
        clean_mask=clean_mask,
        boxes=boxes,
        runtime_ms=elapsed_ms,
        threshold_used=eff_thresh,
    )
