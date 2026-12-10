"""Tahap Preprocessing dan Image Registration (ORB + Homography) untuk pasangan citra PCB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessedPair:
    """Hasil preprocessing untuk pasangan citra template dan citra uji."""

    template_bgr: np.ndarray
    test_bgr: np.ndarray
    template_gray: np.ndarray
    test_gray: np.ndarray
    template_blur: np.ndarray
    test_blur: np.ndarray
    scale: float
    registered: bool = False
    homography_inliers: int = 0


def resize_image(img: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Memperkecil citra secara proporsional menggunakan INTER_AREA untuk menekan beban komputasi."""
    if scale == 1.0:
        return img.copy()
    h, w = img.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def register_orb_homography(
    template_bgr: np.ndarray,
    test_bgr: np.ndarray,
    n_features: int = 3000,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 4.0,
) -> Tuple[np.ndarray, bool, int]:
    """Menyejajarkan citra uji yang terotasi/bergeser terhadap citra template dengan ORB + RANSAC Homography."""
    tpl_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    tst_gray = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=n_features)
    kp1, des1 = orb.detectAndCompute(tst_gray, None)
    kp2, des2 = orb.detectAndCompute(tpl_gray, None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return test_bgr, False, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good_matches.append(pair[0])

    if len(good_matches) < 10:
        return test_bgr, False, len(good_matches)

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_reproj_thresh)
    if H is None or mask is None:
        return test_bgr, False, 0

    inliers = int(mask.ravel().sum())
    h, w = template_bgr.shape[:2]
    aligned_bgr = cv2.warpPerspective(test_bgr, H, (w, h), flags=cv2.INTER_LINEAR)
    return aligned_bgr, True, inliers


def preprocess_pair(
    template_bgr: np.ndarray,
    test_bgr: np.ndarray,
    scale: float = 0.5,
    blur_ksize: int = 3,
    apply_registration: bool = False,
    match_brightness: bool = False,
) -> PreprocessedPair:
    """Menjalankan rangkaian preprocessing standar: resize -> registrasi (opsional) -> grayscale -> blur."""
    tpl_resized = resize_image(template_bgr, scale=scale)
    tst_resized = resize_image(test_bgr, scale=scale)

    registered = False
    inliers = 0
    if apply_registration:
        tst_resized, registered, inliers = register_orb_homography(tpl_resized, tst_resized)
    elif tst_resized.shape[:2] != tpl_resized.shape[:2]:
        tst_resized = cv2.resize(
            tst_resized,
            (tpl_resized.shape[1], tpl_resized.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    tpl_gray = cv2.cvtColor(tpl_resized, cv2.COLOR_BGR2GRAY)
    tst_gray = cv2.cvtColor(tst_resized, cv2.COLOR_BGR2GRAY)

    if match_brightness:
        # Normalisasi kecerahan global sederhana agar perubahan pencahayaan merata tidak memicu false positive
        mean_tpl, std_tpl = cv2.meanStdDev(tpl_gray)
        mean_tst, std_tst = cv2.meanStdDev(tst_gray)
        if std_tst[0, 0] > 1e-6:
            tst_norm = (tst_gray.astype(np.float32) - mean_tst[0, 0]) * (std_tpl[0, 0] / std_tst[0, 0]) + mean_tpl[0, 0]
            tst_gray = np.clip(tst_norm, 0, 255).astype(np.uint8)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    tpl_blur = cv2.GaussianBlur(tpl_gray, (k, k), 0) if k > 1 else tpl_gray.copy()
    tst_blur = cv2.GaussianBlur(tst_gray, (k, k), 0) if k > 1 else tst_gray.copy()

    return PreprocessedPair(
        template_bgr=tpl_resized,
        test_bgr=tst_resized,
        template_gray=tpl_gray,
        test_gray=tst_gray,
        template_blur=tpl_blur,
        test_blur=tst_blur,
        scale=scale,
        registered=registered,
        homography_inliers=inliers,
    )
