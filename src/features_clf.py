"""Tahap 6: Ekstraksi Fitur Bentuk, Polaritas, Konteks Lokal, dan Klasifikasi Random Forest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd

from .dataset import BBox, DEFECT_CLASSES

FEATURE_COLUMNS: List[str] = [
    "area",
    "perimeter",
    "bbox_w",
    "bbox_h",
    "aspect_ratio",
    "circularity",
    "solidity",
    "extent",
    "signed_diff_mean",
    "signed_diff_std",
    "pos_diff_ratio",
    "neg_diff_ratio",
    "delta_L_mean",
    "delta_a_mean",
    "delta_b_mean",
    "tpl_gray_mean",
    "tst_gray_mean",
    "tpl_dark_ratio",
    "border_bright_ratio",
]


@dataclass
class ClassificationSummary:
    """Ringkasan hasil pelatihan dan evaluasi klasifikasi 6 jenis cacat PCB."""

    model: Any
    accuracy: float
    macro_f1: float
    cv_macro_f1_mean: float
    cv_macro_f1_std: float
    classes: List[str]
    confusion: np.ndarray
    report_text: str
    feature_importance: pd.DataFrame
    y_test: np.ndarray
    y_pred: np.ndarray


def extract_defect_features(
    template_bgr: np.ndarray,
    test_bgr: np.ndarray,
    clean_mask: np.ndarray,
    box: BBox,
    context_pad: int = 8,
) -> Dict[str, float]:
    """Mengekstrak fitur bentuk, polaritas selisih intensitas/Lab, dan konteks lokal pada satu ROI cacat."""
    h, w = clean_mask.shape[:2]
    x1, y1 = max(0, box.xmin), max(0, box.ymin)
    x2, y2 = min(w, box.xmax), min(h, box.ymax)
    if x2 <= x1 or y2 <= y1:
        return {k: 0.0 for k in FEATURE_COLUMNS}

    roi_mask = (clean_mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    tpl_roi_bgr = template_bgr[y1:y2, x1:x2]
    tst_roi_bgr = test_bgr[y1:y2, x1:x2]

    tpl_roi_gray = cv2.cvtColor(tpl_roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tst_roi_gray = cv2.cvtColor(tst_roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Fitur Bentuk dari kontur terbesar pada ROI
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        _, _, bw, bh = cv2.boundingRect(cnt)
    else:
        area = float(roi_mask.sum())
        perimeter = 0.0
        hull_area = area
        bw, bh = (x2 - x1), (y2 - y1)

    bbox_area = float(max(1, bw * bh))
    aspect_ratio = float(bw) / float(max(1, bh))
    circularity = (4.0 * np.pi * area) / (perimeter ** 2 + 1e-6)
    solidity = area / (hull_area + 1e-6)
    extent = area / bbox_area

    # 2. Fitur Polaritas (Signed Difference: Uji - Template)
    active = roi_mask > 0
    if not np.any(active):
        active = np.ones_like(roi_mask, dtype=bool)

    signed_diff = tst_roi_gray[active] - tpl_roi_gray[active]
    signed_diff_mean = float(np.mean(signed_diff))
    signed_diff_std = float(np.std(signed_diff))
    pos_diff_ratio = float(np.mean(signed_diff > 10.0))
    neg_diff_ratio = float(np.mean(signed_diff < -10.0))

    # 3. Fitur Selisih Ruang Warna CIELAB (membedakan tembaga, solder mask hijau, dan lubang gelap)
    tpl_lab = cv2.cvtColor(tpl_roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tst_lab = cv2.cvtColor(tst_roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff_lab = tst_lab[active] - tpl_lab[active]
    delta_L_mean = float(np.mean(diff_lab[:, 0]))
    delta_a_mean = float(np.mean(diff_lab[:, 1]))
    delta_b_mean = float(np.mean(diff_lab[:, 2]))

    # 4. Fitur Konteks Lokal (membedakan missing_hole, spurious_copper, short, spur)
    tpl_gray_mean = float(np.mean(tpl_roi_gray[active]))
    tst_gray_mean = float(np.mean(tst_roi_gray[active]))
    tpl_dark_ratio = float(np.mean(tpl_roi_gray[active] < 60.0))

    # Cincin konteks di luar bounding box cacat pada citra template
    cx1, cy1 = max(0, x1 - context_pad), max(0, y1 - context_pad)
    cx2, cy2 = min(w, x2 + context_pad), min(h, y2 + context_pad)
    ctx_gray = cv2.cvtColor(template_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
    ctx_ring = np.ones_like(ctx_gray, dtype=bool)
    ctx_ring[(y1 - cy1):(y2 - cy1), (x1 - cx1):(x2 - cx1)] = False
    if np.any(ctx_ring):
        ring_vals = ctx_gray[ctx_ring]
        border_bright_ratio = float(np.mean(ring_vals > np.percentile(ctx_gray, 65)))
    else:
        border_bright_ratio = 0.0

    return {
        "area": area,
        "perimeter": perimeter,
        "bbox_w": float(bw),
        "bbox_h": float(bh),
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "extent": extent,
        "signed_diff_mean": signed_diff_mean,
        "signed_diff_std": signed_diff_std,
        "pos_diff_ratio": pos_diff_ratio,
        "neg_diff_ratio": neg_diff_ratio,
        "delta_L_mean": delta_L_mean,
        "delta_a_mean": delta_a_mean,
        "delta_b_mean": delta_b_mean,
        "tpl_gray_mean": tpl_gray_mean,
        "tst_gray_mean": tst_gray_mean,
        "tpl_dark_ratio": tpl_dark_ratio,
        "border_bright_ratio": border_bright_ratio,
    }


def train_and_evaluate_classifier(
    features_df: pd.DataFrame,
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
) -> ClassificationSummary:
    """Melatih Random Forest pada tabel fitur cacat dengan Stratified 80:20 split dan 5-Fold CV."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    except ImportError as exc:
        raise ImportError(
            "scikit-learn belum terpasang. Jalankan 'pip install scikit-learn' terlebih dahulu."
        ) from exc

    df = features_df.dropna(subset=FEATURE_COLUMNS + [label_col]).copy()
    X = df[FEATURE_COLUMNS].values
    y = df[label_col].values

    present_classes = [c for c in DEFECT_CLASSES if c in set(y)]
    if not present_classes:
        present_classes = sorted(list(set(y)))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=present_classes)
    rep = classification_report(y_test, y_pred, labels=present_classes, zero_division=0)

    min_class_count = int(pd.Series(y).value_counts().min())
    n_splits = min(5, max(2, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")

    imp_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return ClassificationSummary(
        model=clf,
        accuracy=acc,
        macro_f1=macro_f1,
        cv_macro_f1_mean=float(np.mean(cv_scores)),
        cv_macro_f1_std=float(np.std(cv_scores)),
        classes=present_classes,
        confusion=cm,
        report_text=rep,
        feature_importance=imp_df,
        y_test=y_test,
        y_pred=y_pred,
    )
