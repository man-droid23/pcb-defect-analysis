"""Tahap 7: Evaluasi Kuantitatif Deteksi (Precision, Recall, F1, MAE, Runtime) dan Identifikasi Kasus Gagal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from .dataset import BBox


@dataclass
class MatchResult:
    """Hasil pencocokan bounding box prediksi terhadap ground truth pada satu citra."""

    tp: int
    fp: int
    fn: int
    matched_pairs: List[Tuple[BBox, BBox, float]]  # (pred_box, gt_box, iou)
    unmatched_preds: List[BBox]
    unmatched_gts: List[BBox]


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Menghitung Intersection over Union (IoU) antara dua bounding box."""
    ix1 = max(box_a.xmin, box_b.xmin)
    iy1 = max(box_a.ymin, box_b.ymin)
    ix2 = min(box_a.xmax, box_b.xmax)
    iy2 = min(box_a.ymax, box_b.ymax)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = box_a.area + box_b.area - inter
    return float(inter) / float(max(1, union))


def _centroid_inside(pred: BBox, gt: BBox) -> bool:
    cx, cy = pred.center
    return (gt.xmin <= cx <= gt.xmax) and (gt.ymin <= cy <= gt.ymax)


def match_predictions_to_gt(
    pred_boxes: List[BBox],
    gt_boxes: List[BBox],
    iou_thresh: float = 0.2,
    allow_centroid_match: bool = True,
) -> MatchResult:
    """Mencocokkan kandidat deteksi dengan ground truth secara greedy satu-ke-satu.

    Karena anotasi XML PKU-Market-PCB sering lebih longgar daripada kontur cacat ketat,
    pencocokan mengizinkan kecocokan berbasis IoU >= iou_thresh ATAU centroid prediksi
    berada di dalam kotak ground truth.
    """
    used_gt = set()
    matched_pairs: List[Tuple[BBox, BBox, float]] = []
    unmatched_preds: List[BBox] = []

    for pred in pred_boxes:
        best_idx = -1
        best_score = -1.0
        best_iou = 0.0

        for idx, gt in enumerate(gt_boxes):
            if idx in used_gt:
                continue
            iou = compute_iou(pred, gt)
            c_in = allow_centroid_match and _centroid_inside(pred, gt)
            if iou >= iou_thresh or c_in:
                score = iou + (0.05 if c_in else 0.0)
                if score > best_score:
                    best_score = score
                    best_iou = iou
                    best_idx = idx

        if best_idx >= 0:
            used_gt.add(best_idx)
            matched_pairs.append((pred, gt_boxes[best_idx], best_iou))
        else:
            unmatched_preds.append(pred)

    unmatched_gts = [gt for idx, gt in enumerate(gt_boxes) if idx not in used_gt]
    return MatchResult(
        tp=len(matched_pairs),
        fp=len(unmatched_preds),
        fn=len(unmatched_gts),
        matched_pairs=matched_pairs,
        unmatched_preds=unmatched_preds,
        unmatched_gts=unmatched_gts,
    )


def summarize_detection_metrics(records_df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung ringkasan Precision, Recall, F1-Score, Counting MAE, dan rata-rata waktu CPU per metode."""
    rows = []
    for method, grp in records_df.groupby("method", sort=False):
        tp = int(grp["tp"].sum())
        fp = int(grp["fp"].sum())
        fn = int(grp["fn"].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        mae = float(np.mean(np.abs(grp["pred_count"] - grp["gt_count"])))
        runtime_ms = float(grp["runtime_ms"].mean())

        rows.append(
            {
                "Metode": method,
                "Jumlah Citra": len(grp),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-Score": round(f1, 4),
                "Counting MAE": round(mae, 4),
                "Rata-rata Waktu (ms/citra)": round(runtime_ms, 2),
            }
        )
    return pd.DataFrame(rows)
