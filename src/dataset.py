"""Utilitas pemuatan dataset PKU-Market-PCB (akhatova/pcb-defects) dan parser XML Pascal VOC.

Struktur standar PKU-Market-PCB:
PCB_DATASET/
├── PCB_USED/              # 10 citra template PCB normal (01.JPG, 04.JPG, ..., 12.JPG)
├── images/<Kelas>/        # 693 citra cacat non-rotasi (6 subfolder kelas)
├── Annotations/<Kelas>/   # File XML Pascal VOC berisi ground truth bounding box
└── rotation/              # 693 citra cacat terotasi untuk uji Image Registration
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFECT_CLASSES: List[str] = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class BBox:
    """Representasi bounding box [xmin, ymin, xmax, ymax] beserta label kelas."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int
    label: str = "defect"

    def scale(self, factor: float) -> "BBox":
        return BBox(
            xmin=int(round(self.xmin * factor)),
            ymin=int(round(self.ymin * factor)),
            xmax=int(round(self.xmax * factor)),
            ymax=int(round(self.ymax * factor)),
            label=self.label,
        )

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)

    @property
    def area(self) -> int:
        return max(0, self.xmax - self.xmin) * max(0, self.ymax - self.ymin)


@dataclass
class PCBSample:
    """Satu sampel uji PCB yang terhubung dengan template dan anotasi ground truth."""

    sample_id: str
    template_id: str
    defect_class: str
    image_path: Path
    template_path: Path
    annotation_path: Optional[Path]
    is_rotated: bool = False


def resolve_dataset_root(base_dir: str | Path) -> Path:
    """Mencari folder akar yang berisi PCB_USED dan images secara otomatis."""
    base = Path(base_dir)
    if (base / "PCB_USED").exists():
        return base
    if (base / "PCB_DATASET" / "PCB_USED").exists():
        return base / "PCB_DATASET"
    for p in base.rglob("PCB_USED"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(
        f"Folder 'PCB_USED' tidak ditemukan di dalam '{base}'. "
        "Pastikan dataset PKU-Market-PCB sudah diekstrak."
    )


def parse_voc_xml(xml_path: Path) -> List[BBox]:
    """Membaca bounding box dan label dari file XML format Pascal VOC."""
    if xml_path is None or not xml_path.exists():
        return []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: List[BBox] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        label = name_el.text.strip().lower().replace(" ", "_") if name_el is not None and name_el.text else "defect"
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = int(float(bnd.findtext("xmin", "0")))
        ymin = int(float(bnd.findtext("ymin", "0")))
        xmax = int(float(bnd.findtext("xmax", "0")))
        ymax = int(float(bnd.findtext("ymax", "0")))
        boxes.append(BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, label=label))
    return boxes


def _build_template_map(root: Path) -> Dict[str, Path]:
    tpl_dir = root / "PCB_USED"
    tpl_map: Dict[str, Path] = {}
    for p in tpl_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            tpl_map[p.stem.zfill(2)] = p
    return tpl_map


def _find_subdir_case_insensitive(parent: Path, target_name: str) -> Optional[Path]:
    if not parent.exists():
        return None
    target_lower = target_name.lower()
    for p in parent.iterdir():
        if p.is_dir() and p.name.lower() == target_lower:
            return p
    return None


def discover_non_rotated_samples(dataset_root: str | Path) -> List[PCBSample]:
    """Mengumpulkan seluruh sampel non-rotasi (693 citra) dari folder images/ dan Annotations/."""
    root = resolve_dataset_root(dataset_root)
    tpl_map = _build_template_map(root)

    img_root = _find_subdir_case_insensitive(root, "images")
    ann_root = _find_subdir_case_insensitive(root, "Annotations")
    if img_root is None:
        raise FileNotFoundError(f"Folder 'images' tidak ditemukan di {root}")

    samples: List[PCBSample] = []
    for class_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        class_norm = class_dir.name.lower().replace(" ", "_")
        ann_class_dir = _find_subdir_case_insensitive(ann_root, class_dir.name) if ann_root else None

        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            tpl_id = img_path.stem.split("_")[0].zfill(2)
            if tpl_id not in tpl_map:
                continue
            ann_path = (ann_class_dir / f"{img_path.stem}.xml") if ann_class_dir else None
            if ann_path is not None and not ann_path.exists():
                ann_path = None
            samples.append(
                PCBSample(
                    sample_id=img_path.stem,
                    template_id=tpl_id,
                    defect_class=class_norm,
                    image_path=img_path,
                    template_path=tpl_map[tpl_id],
                    annotation_path=ann_path,
                    is_rotated=False,
                )
            )
    return samples


def discover_rotated_samples(
    dataset_root: str | Path,
    max_per_class: int = 5,
) -> List[PCBSample]:
    """Mengambil sampel seimbang citra terotasi dari folder rotation/ untuk uji registrasi."""
    root = resolve_dataset_root(dataset_root)
    tpl_map = _build_template_map(root)
    rot_root = _find_subdir_case_insensitive(root, "rotation")
    if rot_root is None:
        return []

    samples: List[PCBSample] = []
    for sub in sorted(p for p in rot_root.iterdir() if p.is_dir()):
        class_norm = sub.name.lower().replace("_rotation", "").replace(" ", "_")
        if class_norm not in DEFECT_CLASSES:
            continue
        count = 0
        for img_path in sorted(sub.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            # Nama file rotasi biasanya berawalan l_light_01_... atau 01_...
            parts = img_path.stem.split("_")
            tpl_id = next((tok.zfill(2) for tok in parts if tok.isdigit() and tok.zfill(2) in tpl_map), None)
            if tpl_id is None:
                continue
            samples.append(
                PCBSample(
                    sample_id=img_path.stem,
                    template_id=tpl_id,
                    defect_class=class_norm,
                    image_path=img_path,
                    template_path=tpl_map[tpl_id],
                    annotation_path=None,
                    is_rotated=True,
                )
            )
            count += 1
            if count >= max_per_class:
                break
    return samples


def create_synthetic_demo_dataset(output_dir: str | Path, n_per_class: int = 4) -> Path:
    """Membuat mini-dataset sintetis berformat PKU-Market-PCB untuk verifikasi pipeline cepat."""
    root = Path(output_dir) / "PCB_DATASET"
    tpl_dir = root / "PCB_USED"
    tpl_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    # Buat 1 template PCB sintetis (hijau + jalur tembaga terang + lubang bor gelap)
    h, w = 600, 800
    template = np.full((h, w, 3), (45, 110, 40), dtype=np.uint8)  # BGR hijau papan PCB
    # Jalur tembaga horizontal & vertikal
    for y in range(60, h - 40, 60):
        cv2.line(template, (40, y), (w - 40, y), (120, 195, 165), thickness=10)
    for x in range(80, w - 60, 100):
        cv2.line(template, (x, 60), (x, h - 60), (120, 195, 165), thickness=8)
    # Pad dan lubang bor (via/hole)
    holes = []
    for y in range(60, h - 40, 120):
        for x in range(80, w - 60, 100):
            cv2.circle(template, (x, y), 14, (145, 210, 180), -1)
            cv2.circle(template, (x, y), 6, (20, 30, 20), -1)
            holes.append((x, y))

    tpl_path = tpl_dir / "01.JPG"
    cv2.imwrite(str(tpl_path), template)

    class_folders = {
        "missing_hole": "Missing_hole",
        "mouse_bite": "Mouse_bite",
        "open_circuit": "Open_circuit",
        "short": "Short",
        "spur": "Spur",
        "spurious_copper": "Spurious_copper",
    }

    for cls_key, folder_name in class_folders.items():
        img_dir = root / "images" / folder_name
        ann_dir = root / "Annotations" / folder_name
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(1, n_per_class + 1):
            test_img = template.copy()
            # Tambahkan sedikit noise sensor agar realistis
            noise = rng.normal(0, 2.0, test_img.shape).astype(np.int16)
            test_img = np.clip(test_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            boxes: List[BBox] = []
            for d_i in range(3):
                if cls_key == "missing_hole":
                    hx, hy = holes[(idx * 3 + d_i) % len(holes)]
                    cv2.circle(test_img, (hx, hy), 7, (145, 210, 180), -1)
                    boxes.append(BBox(hx - 14, hy - 14, hx + 14, hy + 14, cls_key))
                elif cls_key == "mouse_bite":
                    cx = 130 + d_i * 200 + idx * 10
                    cy = 60 + ((idx + d_i) % 4) * 120
                    cv2.circle(test_img, (cx, cy - 4), 7, (45, 110, 40), -1)
                    boxes.append(BBox(cx - 12, cy - 12, cx + 12, cy + 12, cls_key))
                elif cls_key == "open_circuit":
                    cx = 150 + d_i * 180 + idx * 8
                    cy = 120 + ((idx + d_i) % 4) * 120
                    cv2.rectangle(test_img, (cx - 10, cy - 8), (cx + 10, cy + 8), (45, 110, 40), -1)
                    boxes.append(BBox(cx - 15, cy - 12, cx + 15, cy + 12, cls_key))
                elif cls_key == "short":
                    cx = 140 + d_i * 190 + idx * 7
                    cy = 90 + ((idx + d_i) % 4) * 120
                    cv2.line(test_img, (cx, cy - 30), (cx, cy + 30), (125, 200, 170), thickness=7)
                    boxes.append(BBox(cx - 12, cy - 34, cx + 12, cy + 34, cls_key))
                elif cls_key == "spur":
                    cx = 160 + d_i * 180 + idx * 9
                    cy = 60 + ((idx + d_i) % 4) * 120
                    cv2.line(test_img, (cx, cy), (cx + 14, cy + 16), (125, 200, 170), thickness=6)
                    boxes.append(BBox(cx - 6, cy - 6, cx + 20, cy + 22, cls_key))
                elif cls_key == "spurious_copper":
                    cx = 130 + d_i * 200 + idx * 11
                    cy = 90 + ((idx + d_i) % 4) * 120
                    cv2.circle(test_img, (cx, cy), 10, (130, 205, 175), -1)
                    boxes.append(BBox(cx - 15, cy - 15, cx + 15, cy + 15, cls_key))

            stem = f"01_{cls_key}_{idx:02d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), test_img)

            # Tulis XML Pascal VOC
            ann = ET.Element("annotation")
            for b in boxes:
                obj = ET.SubElement(ann, "object")
                ET.SubElement(obj, "name").text = b.label
                bnd = ET.SubElement(obj, "bndbox")
                ET.SubElement(bnd, "xmin").text = str(b.xmin)
                ET.SubElement(bnd, "ymin").text = str(b.ymin)
                ET.SubElement(bnd, "xmax").text = str(b.xmax)
                ET.SubElement(bnd, "ymax").text = str(b.ymax)
            ET.ElementTree(ann).write(ann_dir / f"{stem}.xml")

    # Buat 1 sampel rotasi untuk uji registrasi
    rot_dir = root / "rotation" / "Short_rotation"
    rot_dir.mkdir(parents=True, exist_ok=True)
    sample_short = cv2.imread(str(root / "images" / "Short" / "01_short_01.jpg"))
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), 8.0, 1.0)
    rotated = cv2.warpAffine(sample_short, mat, (w, h), borderValue=(30, 30, 30))
    cv2.imwrite(str(rot_dir / "01_short_01_rot.jpg"), rotated)

    return root
