# verification.py (ajout minimal pour niveaux de gris)

import cv2
import numpy as np
import os
import re
from pathlib import Path
from scaling2 import debug_draw_mark, scale_align_scan_to_template

def find_box_center(
    img_cv,
    x,
    y,
    roi_size=80,
    debug=False,
    debug_id="",
    debug_dir="debug_find_box"
):
    """
    Détecte le centre d'une case autour du point (x, y).
    Si debug=True, sauvegarde une image montrant le ROI et le contour détecté.
    """
    import os
    os.makedirs(debug_dir, exist_ok=True)

    h, w, _ = img_cv.shape
    x1, y1 = max(0, int(x - roi_size // 2)), max(0, int(y - roi_size // 2))
    x2, y2 = min(w, int(x + roi_size // 2)), min(h, int(y + roi_size // 2))
    roi = img_cv[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # → essaie d'abord un seuillage adaptatif (plus robuste sur scans)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx, cy = x, y  # valeur par défaut (si rien trouvé)
    chosen_contour = None

    if contours:
        contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"]) + x1
            cy = int(M["m01"] / M["m00"]) + y1
            chosen_contour = contour

    # --- mode debug ---
    if debug:
        dbg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # dessine tous les contours
        cv2.drawContours(dbg, contours, -1, (0, 255, 0), 1)

        # dessine le contour choisi
        if chosen_contour is not None:
            c_shift = chosen_contour - [x1, y1]  # réaligne
            cv2.drawContours(dbg, [c_shift], -1, (0, 0, 255), 2)

        # point du layout (bleu)
        cx_rel, cy_rel = int(x - x1), int(y - y1)
        cv2.circle(dbg, (cx_rel, cy_rel), 4, (255, 0, 0), -1)

        # centre détecté (rouge)
        cv2.circle(dbg, (int(cx - x1), int(cy - y1)), 4, (0, 0, 255), -1)

        out_path = f"{debug_dir}/find_box_{debug_id or f'{int(x)}_{int(y)}'}.jpg"
        cv2.imwrite(out_path, dbg)
        print(f"🧩 Debug saved: {out_path}")

    return cx, cy



def diff_percent_gray(aligned_scan_path: str,
                      template_image_path: str,
                      delta: int = 25,
                      debug_overlay_path: str = None) -> float:
    """
    Calcule le % de pixels différents entre le scan aligné et le modèle en niveaux de gris.
    Un pixel est 'différent' si |I_scan - I_tpl| > delta.
      - delta: seuil 0..255 (≈ 15–35 selon vos scans).
      - debug_overlay_path: si indiqué, enregistre une image où les différences sont surlignées.

    Retourne un pourcentage (0..100).
    """
    scan = cv2.imread(aligned_scan_path, cv2.IMREAD_GRAYSCALE)
    tpl  = cv2.imread(template_image_path, cv2.IMREAD_GRAYSCALE)
    if scan is None:
        raise FileNotFoundError(aligned_scan_path)
    if tpl is None:
        raise FileNotFoundError(template_image_path)

    # S'assure que les tailles coïncident (normalement déjà le cas après alignement)
    if scan.shape != tpl.shape:
        tpl = cv2.resize(tpl, (scan.shape[1], scan.shape[0]), interpolation=cv2.INTER_AREA)

    absdiff = cv2.absdiff(scan, tpl)
    changed = (absdiff > int(delta)).sum()
    total = absdiff.size
    percent = 100.0 * changed / max(1, total)

    if debug_overlay_path:
        # Surimpression simple: zones différentes en rouge
        overlay = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
        mask = (absdiff > int(delta)).astype(np.uint8) * 255
        mask = cv2.GaussianBlur(mask, (5,5), 0)
        red = np.zeros_like(overlay); red[:] = (0,0,255)
        alpha = 0.45
        overlay = cv2.addWeighted(overlay, 1.0, cv2.bitwise_and(red, red, mask=mask), alpha, 0)
        cv2.imwrite(debug_overlay_path, overlay)

    return float(percent)


from pathlib import Path
import json
from typing import Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from typing import Optional, Tuple
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json


import json
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np


import math

def draw_detected_centers_on_scan(
    scan_jpg: str,
    layout_json: str,
    out_jpg: Optional[str] = None,
    color_layout: Tuple[int, int, int] = (0, 128, 255),
    color_detected: Tuple[int, int, int] = (255, 0, 0),
    radius: int = 15,
    draw_lines: bool = True,
    label: bool = True,
    show_distances: bool = True
) -> str:
    """
    🔍 Visualise sur la copie scannée :
        - centres du layout (bleu),
        - centres détectés (rouge),
        - lignes vertes entre les deux,
        - distance maximale indiquée à la fin.
    """

    # --- charge layout ---
    with open(layout_json, "r", encoding="utf-8") as f:
        layout = json.load(f)

    centers, tpl = _pick_page_centers_and_tpl(layout, scan_jpg)

    if not centers:
        print(f"ℹ️ Pas de centers pour cette page → skip: {scan_jpg}")
        # on sort proprement sans écrire d'image
        return out_jpg or str(Path(scan_jpg).with_name(Path(scan_jpg).stem + "_centers_detected_skipped.jpg"))

    tpl_size = (tpl or {}).get("size", None)

    tpl_W = tpl_size.get("width") if tpl_size else None
    tpl_H = tpl_size.get("height") if tpl_size else None

    # --- charge le scan ---
    img_pil = Image.open(scan_jpg).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    Wscan, Hscan = img_pil.size

    # --- mise à l’échelle modèle → scan ---
    if tpl_W and tpl_H and tpl_W > 0 and tpl_H > 0:
        sx, sy = Wscan / tpl_W, Hscan / tpl_H
    else:
        sx = sy = 1.0

    vis = img_pil.copy()
    draw = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    # --- mesure des distances ---
    distances = []

    for c in centers:
        cx_model = int(round(c["cx"] * sx))
        cy_model = int(round(c["cy"] * sy))

        # 🔍 recherche du vrai centre sur la copie (détection contour)
        cx_detect, cy_detect = find_box_center(
            img_cv,
            cx_model,
            cy_model,
            roi_size=120,
            debug=False,
            debug_id=c["id"]
        )

        # Calcul distance (pixels)
        dist = math.hypot(cx_detect - cx_model, cy_detect - cy_model)
        distances.append(dist)

        # dessine le centre du layout (bleu)
        draw.ellipse([cx_model - radius, cy_model - radius, cx_model + radius, cy_model + radius],
                     outline=color_layout, width=3)

        # dessine le centre détecté (rouge)
        draw.ellipse([cx_detect - radius, cy_detect - radius, cx_detect + radius, cy_detect + radius],
                     outline=color_detected, width=3)

        # ligne reliant les deux
        if draw_lines:
            draw.line([(cx_model, cy_model), (cx_detect, cy_detect)], fill=(0, 255, 0), width=2)

        # label
        if label and "id" in c:
            draw.text((cx_detect + 12, cy_detect - 8), c["id"], fill=color_detected, font=font)

        # distance locale
        if show_distances:
            draw.text((cx_model - 20, cy_model - 30), f"{dist:.1f}px", fill=(0, 200, 0), font=font)

    # --- distance maximale ---
    max_dist = max(distances) if distances else 0.0
    avg_dist = sum(distances)/len(distances) if distances else 0.0
    print(f"📏 Distance max : {max_dist:.2f}px | moyenne : {avg_dist:.2f}px")

    # annotation sur l’image
    draw.text((20, 20), f"Max offset: {max_dist:.1f}px", fill=(255, 0, 0), font=font)
    draw.text((20, 40), f"Avg offset: {avg_dist:.1f}px", fill=(0, 128, 0), font=font)

    if out_jpg is None:
        out_jpg = str(Path(scan_jpg).with_name(Path(scan_jpg).stem + "_centers_detected.jpg"))
    vis.save(out_jpg, quality=95)
    print(f"✅ Visualisation enregistrée : {out_jpg}")
    return out_jpg






# Get the absolute path to the project root directory
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # Only go up one level since we're in tests_manuels
"""
# Construct absolute paths
path_scan = os.path.join(project_root, "data", "copies_jpg", "copie_eleve1.jpg")
path_model = os.path.join(project_root, "data", "modele.jpg")
path_diff_overlay = os.path.join(current_dir, "diff_overlay.jpg")

# Convert to raw strings to handle special characters
path_scan = str(os.path.normpath(path_scan))
path_model = str(os.path.normpath(path_model))
path_diff_overlay = str(os.path.normpath(path_diff_overlay))

print(f"Looking for scan at: {path_scan}")
print(f"Looking for model at: {path_model}")
p = diff_percent_gray(path_scan, path_model, delta=25, debug_overlay_path=path_diff_overlay)
print(f"Différence: {p:.2f}%")


out = draw_detected_centers_on_scan(
    scan_jpg="./data/copies_jpg/copie_eleve1_aligned.jpg",
    layout_json="./data/layout.json",
    draw_lines=True,
)
print("Image annotée :", out)
"""
"""
debug_path = os.path.join(current_dir, "debug")
source_img_dir = os.path.join(project_root, "data", "copies_jpg")
aligned_img_dir = os.path.join(project_root, "data", "copies_aligned")

for element in source_img_dir:
    img_path = os.path.join(source_img_dir, element)
    out_path = os.path.join(debug_path, f"debug_{element}")
    debug_draw_mark(img_path, out_path)

for element in aligned_img_dir:
    img_path = os.path.join(aligned_img_dir, element)
    out_path = os.path.join(debug_path, f"debug_centers_{element}")
    draw_detected_centers_on_scan(
        scan_jpg=img_path,
        layout_json="./data/layout.json",
        draw_lines=True,
        out_jpg=out_path
    )
"""

def _pick_page_centers_and_tpl(layout: dict, scan_jpg: str):
    # Si layout mono-page
    if "centers" in layout and "template" in layout:
        return layout["centers"], layout["template"]

    # Multi-pages : extraire numéro de page depuis le nom
    stem = Path(scan_jpg).stem  # ex: copie_eleve1_page9_aligned
    m = re.search(r"_page(\d+)", stem, flags=re.IGNORECASE)
    page_num = int(m.group(1)) if m else 1
    idx = max(0, min(page_num - 1, len(layout.get("pages", [])) - 1))

    page = layout["pages"][idx]
    centers = page.get("centers", []) or []
    tpl = page.get("template", None)
    return centers, tpl


debug_path = os.path.join(current_dir, "debug")
os.makedirs(debug_path, exist_ok=True)
source_img_dir = os.path.join(project_root, "data", "copies_jpg")
source_sujet_dir = os.path.join(project_root, "data", "modele_pages")
aligned_img_dir = os.path.join(project_root, "data", "copies_aligned")
layout_json = os.path.join(project_root, "data", "layout.json")

valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

"""# --- Boucle 1: images sources
for element in os.listdir(source_img_dir):
    if not element.lower().endswith(valid_exts):
        continue
    img_path = os.path.join(source_img_dir, element)

    if not os.path.isfile(img_path):
        continue

    out_path = os.path.join(
        debug_path,
        f"debug_{Path(element).stem}.jpg"
    )
    try:
        debug_draw_mark(img_path, out_path)
        print(f"✅ Debug bar/number: {out_path}")
    except Exception as e:
        print(f"⚠️  Échec sur {img_path}: {e}")"""

"""# --- Boucle 1: images sujet
for element in os.listdir(source_sujet_dir):
    if not element.lower().endswith(valid_exts):
        continue
    img_path = os.path.join(source_sujet_dir, element)

    if not os.path.isfile(img_path):
        continue

    out_path = os.path.join(
        debug_path,
        f"debug_{Path(element).stem}.jpg"
    )
    try:
        debug_draw_mark(img_path, out_path)
        print(f"✅ Debug bar/number: {out_path}")
    except Exception as e:
        print(f"⚠️  Échec sur {img_path}: {e}")"""

# --- Boucle 2: images alignées
"""for element in os.listdir(aligned_img_dir):
    if not element.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")):
        continue
    img_path = os.path.join(aligned_img_dir, element)
    out_path = os.path.join(debug_path, f"debug_centers_{Path(element).stem}.jpg")
    try:
        out = draw_detected_centers_on_scan(
            scan_jpg=img_path,
            layout_json=layout_json,
            draw_lines=True,
            out_jpg=out_path
        )
        print(f"✅ Centers overlay: {out}")
    except ValueError as e:
        # si jamais une autre ValueError remonte
        print(f"ℹ️ Skip (pas de centers ?) {img_path}: {e}")
    except Exception as e:
        print(f"⚠️ Erreur sur {img_path}: {e}")"""





layout_path  = os.path.join(current_dir, "layout_page5.json")
layout_path = Path("./layout_page5.json")
jpg_file     = os.path.join(current_dir, "copie_eleve1_page5.jpg")
jpg_file = Path("./copie_eleve1_page5.jpg")
aligned_dir  = os.path.join(current_dir, "debug")
aligned_dir = Path("./debug")

Path(aligned_dir).mkdir(parents=True, exist_ok=True)

aligned_jpg = os.path.join(aligned_dir, f"{Path(jpg_file).stem}_aligned.jpg")
scale_align_scan_to_template(jpg_file, layout_path, out_jpg=aligned_jpg)
