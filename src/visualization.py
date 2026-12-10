"""Modul visualisasi untuk laporan PDF (6-12 halaman) dan video demonstrasi (8-12 menit)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import BBox
from .detection import DetectionResult


def draw_boxes_overlay(
    image_bgr: np.ndarray,
    pred_boxes: List[BBox],
    gt_boxes: Optional[List[BBox]] = None,
    pred_labels: Optional[List[str]] = None,
) -> np.ndarray:
    """Menggambar bounding box ground truth (hijau) dan prediksi (merah/oranye) pada citra RGB."""
    vis = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).copy()

    if gt_boxes:
        for b in gt_boxes:
            cv2.rectangle(vis, (b.xmin, b.ymin), (b.xmax, b.ymax), (46, 204, 113), 2)

    for idx, b in enumerate(pred_boxes):
        cv2.rectangle(vis, (b.xmin, b.ymin), (b.xmax, b.ymax), (231, 76, 60), 2)
        lbl = pred_labels[idx] if (pred_labels and idx < len(pred_labels)) else b.label
        cv2.putText(
            vis,
            lbl,
            (b.xmin, max(14, b.ymin - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 230, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


def plot_initial_histogram(
    template_gray: np.ndarray,
    test_gray: np.ndarray,
    title: str = "Analisis Awal: Citra Grayscale & Histogram Intensitas",
    save_path: Optional[Path] = None,
) -> None:
    """Visualisasi Tahap 3: membandingkan citra asli template vs uji beserta histogramnya."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(template_gray, cmap="gray")
    axes[0].set_title("Template PCB (Normal)")
    axes[0].axis("off")

    axes[1].imshow(test_gray, cmap="gray")
    axes[1].set_title("Citra Uji (Cacat)")
    axes[1].axis("off")

    axes[2].hist(template_gray.ravel(), bins=64, range=(0, 255), alpha=0.6, label="Template", color="#1f77b4")
    axes[2].hist(test_gray.ravel(), bins=64, range=(0, 255), alpha=0.6, label="Citra Uji", color="#d62728")
    axes[2].set_title("Histogram Intensitas")
    axes[2].set_xlabel("Intensitas Piksel (0-255)")
    axes[2].set_ylabel("Frekuensi")
    axes[2].legend()

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison(
    test_bgr: np.ndarray,
    gt_boxes: List[BBox],
    res_sub: DetectionResult,
    res_ssim: DetectionResult,
    sample_title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    """Visualisasi perbandingan side-by-side Metode 1 (Subtraction) vs Metode 2 (SSIM)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    axes[0, 0].imshow(res_sub.score_map, cmap="inferno")
    axes[0, 0].set_title(f"M1: Score Map (|Template - Uji|)")
    axes[0, 1].imshow(res_sub.clean_mask, cmap="gray")
    axes[0, 1].set_title(f"M1: Mask Bersih ({len(res_sub.boxes)} objek)")
    axes[0, 2].imshow(draw_boxes_overlay(test_bgr, res_sub.boxes, gt_boxes))
    axes[0, 2].set_title(f"M1: Overlay ({res_sub.runtime_ms:.1f} ms)")

    axes[1, 0].imshow(res_ssim.score_map, cmap="inferno")
    axes[1, 0].set_title(f"M2: Score Map (1 - SSIM)")
    axes[1, 1].imshow(res_ssim.clean_mask, cmap="gray")
    axes[1, 1].set_title(f"M2: Mask Bersih ({len(res_ssim.boxes)} objek)")
    axes[1, 2].imshow(draw_boxes_overlay(test_bgr, res_ssim.boxes, gt_boxes))
    axes[1, 2].set_title(f"M2: Overlay ({res_ssim.runtime_ms:.1f} ms)")

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Perbandingan Deteksi Cacat: {sample_title} (Hijau = Ground Truth, Merah = Prediksi)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    title: str = "Confusion Matrix Klasifikasi 6 Jenis Cacat PCB (Random Forest)",
    save_path: Optional[Path] = None,
) -> None:
    """Menampilkan heatmap confusion matrix 6x6 yang bersih untuk laporan dan video."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Label Sebenarnya",
        xlabel="Prediksi Model",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    imp_df: pd.DataFrame,
    top_k: int = 12,
    save_path: Optional[Path] = None,
) -> None:
    """Plot horizontal bar untuk fitur bentuk & polaritas yang paling berpengaruh."""
    sub = imp_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(sub["feature"], sub["importance"], color="#2b5c8f")
    ax.set_xlabel("Tingkat Kepentingan Fitur (Gini Importance)")
    ax.set_title(f"Top {len(sub)} Fitur Paling Berpengaruh pada Klasifikasi Cacat PCB")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
