from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.scaling import debug_draw_mark
from src.detection import find_box_qcm, find_box_text

project_root = Path(__file__).resolve().parents[1]

data_dir = project_root / "data"
copies_aligned_dir = data_dir / "copies_aligned"
copies_dir = data_dir/"copies_jpg"
layout_json = data_dir / "layout.json"

debug_root = project_root / "tests_manuels"
centers_out_dir = debug_root / "debug_centers_detected"
boxes_out_dir = debug_root / "debug_boxes_detected"
marks_out_dir = debug_root / "debug_marks_scaling"

for d in (centers_out_dir, boxes_out_dir, marks_out_dir):
    d.mkdir(parents=True, exist_ok=True)


def visualize_qcm_centers_for_dir(
    copies_dir = copies_aligned_dir,
    layout_path = layout_json,
    out_dir = centers_out_dir,
):
    copies_dir = Path(copies_dir)
    layout_path = Path(layout_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not layout_path.is_file():
        raise FileNotFoundError(layout_path)

    with layout_path.open("r", encoding="utf-8") as f:
        layout = json.load(f)
    if "pages" not in layout:
        raise KeyError("Layout multi-pages attendu (clé 'pages' manquante).")

    files = sorted(
        p for p in copies_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    )

    print(f"\n=== Visualisation centres QCM pour {len(files)} copies ===")

    for img_path in files:
        try:
            stem = img_path.stem
            m = re.search(r"_page(\d+)", stem, flags=re.IGNORECASE)
            page_num = int(m.group(1)) if m else 1
            idx = max(0, min(page_num - 1, len(layout["pages"]) - 1))

            page: Dict[str, Any] = layout["pages"][idx]
            centers: List[Dict[str, Any]] = page.get("centers", []) or []
            if not centers:
                print(f"  [SKIP] {img_path.name} : aucun 'center' pour cette page.")
                continue

            tpl = page.get("template", layout.get("template", {}))
            tpl_size = tpl.get("size", {})
            tpl_w = tpl_size.get("width")
            tpl_h = tpl_size.get("height")

            bgr = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_UNCHANGED)
            if bgr is None:
                print(f"  [ERREUR] Impossible de lire {img_path}")
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            W, H = pil.size

            if tpl_w and tpl_h and tpl_w > 0 and tpl_h > 0:
                sx = W / tpl_w
                sy = H / tpl_h
            else:
                sx = sy = 1.0

            vis = pil.copy()
            draw = ImageDraw.Draw(vis)
            font = ImageFont.load_default()

            distances: List[float] = []

            for c in centers:
                cx_layout = int(round(c["cx"] * sx))
                cy_layout = int(round(c["cy"] * sy))

                cx_det, cy_det, _bbox = find_box_qcm(bgr, cx_layout, cy_layout, roi_size=120)

                dist = math.hypot(cx_det - cx_layout, cy_det - cy_layout)
                distances.append(dist)

                draw.ellipse(
                    [cx_layout - 10, cy_layout - 10, cx_layout + 10, cy_layout + 10],
                    outline=(0, 128, 255),
                    width=3,
                )
                draw.ellipse(
                    [cx_det - 10, cy_det - 10, cx_det + 10, cy_det + 10],
                    outline=(255, 0, 0),
                    width=3,
                )
                draw.line([(cx_layout, cy_layout), (cx_det, cy_det)],
                          fill=(0, 255, 0), width=2)

                if "id" in c:
                    draw.text((cx_det + 12, cy_det - 8), c["id"], fill=(255, 0, 0), font=font)

                draw.text(
                    (cx_layout - 20, cy_layout - 30),
                    f"{dist:.1f}px",
                    fill=(0, 200, 0),
                    font=font,
                )

            max_dist = max(distances) if distances else 0.0
            avg_dist = sum(distances) / len(distances) if distances else 0.0
            draw.text((20, 20), f"Max offset: {max_dist:.1f}px", fill=(255, 0, 0), font=font)
            draw.text((20, 40), f"Avg offset: {avg_dist:.1f}px", fill=(0, 128, 0), font=font)

            out_img = out_dir / f"{img_path.stem}_centers_detected.jpg"
            vis.save(out_img, quality=95)
            print(f"  [OK] {img_path.name} → max {max_dist:.2f}px, moy {avg_dist:.2f}px → {out_img}")

        except Exception as e:
            print(f"  [ERREUR] {img_path.name} : {e}")


def visualize_boxes_for_dir(
    copies_dir = copies_aligned_dir,
    layout_path = layout_json,
    out_dir = boxes_out_dir,
):

    copies_dir = Path(copies_dir)
    layout_path = Path(layout_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not layout_path.is_file():
        raise FileNotFoundError(layout_path)

    with layout_path.open("r", encoding="utf-8") as f:
        layout = json.load(f)
    if "pages" not in layout:
        raise KeyError("Layout multi-pages attendu (clé 'pages' manquante).")

    files = sorted(
        p for p in copies_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    )

    print(f"\n=== Visualisation des cases QCM + TEXTE pour {len(files)} copies ===")

    for img_path in files:
        try:
            stem = img_path.stem
            m = re.search(r"_page(\d+)", stem, flags=re.IGNORECASE)
            page_num = int(m.group(1)) if m else 1
            idx = max(0, min(page_num - 1, len(layout["pages"]) - 1))

            page: Dict[str, Any] = layout["pages"][idx]
            centers: List[Dict[str, Any]] = page.get("centers", []) or []
            boxes: List[Dict[str, Any]] = page.get("boxes", []) or []

            tpl = page.get("template", layout.get("template", {}))
            tpl_size = tpl.get("size", {})
            tpl_w = tpl_size.get("width")
            tpl_h = tpl_size.get("height")

            bgr = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_UNCHANGED)
            if bgr is None:
                print(f"  [ERREUR] Impossible de lire {img_path}")
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            W, H = pil.size

            if tpl_w and tpl_h and tpl_w > 0 and tpl_h > 0:
                sx = W / tpl_w
                sy = H / tpl_h
            else:
                sx = sy = 1.0

            vis = pil.copy()
            draw = ImageDraw.Draw(vis)
            font = ImageFont.load_default()

            for c in centers:
                cx_layout = int(round(c["cx"] * sx))
                cy_layout = int(round(c["cy"] * sy))

                cx_det, cy_det, bbox = find_box_qcm(bgr, cx_layout, cy_layout, roi_size=120)

                draw.ellipse(
                    [cx_layout - 5, cy_layout - 5, cx_layout + 5, cy_layout + 5],
                    outline=(0, 128, 255),
                    width=2,
                )
                if "id" in c:
                    draw.text((cx_layout + 6, cy_layout - 8), c["id"],
                              fill=(255, 0, 0), font=font)

                if bbox is not None:
                    bx, by, bw, bh = bbox
                    draw.rectangle(
                        [bx, by, bx + bw, by + bh],
                        outline=(255, 0, 0),
                        width=2,
                    )

            for b in boxes:
                x_layout = int(round(b["x"] * sx))
                y_layout = int(round(b["y"] * sy))
                w_layout = int(round(b["w"] * sx))
                h_layout = int(round(b["h"] * sy))

                draw.rectangle(
                    [x_layout, y_layout, x_layout + w_layout, y_layout + h_layout],
                    outline=(0, 255, 0),
                    width=2,
                )

                if "id" in b:
                    draw.text((x_layout + 2, y_layout + 2), b["id"],
                              fill=(0, 255, 0), font=font)

            out_img = out_dir / f"{img_path.stem}_boxes_detected.jpg"
            vis.save(out_img, quality=95)
            print(f"  [OK] {img_path.name} → {out_img}")

        except Exception as e:
            print(f"  [ERREUR] {img_path.name} : {e}")


def debug_marks_for_dir(
    copies_dir = copies_dir,
    out_dir = marks_out_dir,
):
    copies_dir = Path(copies_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in copies_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    )

    print(f"\n=== debug_draw_mark pour {len(files)} copies ===")

    for img_path in files:
        try:
            debug_draw_mark(str(img_path), str(out_dir))

            src = out_dir / "debug_bar_and_number.jpg"
            if src.exists():
                dst = out_dir / f"{img_path.stem}_debug_bar_and_number.jpg"
                src.rename(dst)

            print(f"  [OK] {img_path.name} → debug dans {out_dir}")
        except Exception as e:
            print(f"  [ERREUR] {img_path.name} : {e}")



visualize_qcm_centers_for_dir()
visualize_boxes_for_dir()
debug_marks_for_dir()
