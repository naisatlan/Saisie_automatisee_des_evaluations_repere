# annotation.py
import matplotlib.pyplot as plt
import json
from PIL import Image, ImageDraw, ImageFont
import cv2
from .scaling import detect_bottom_number, detect_gray_bar
from .import_export import import_pdf_pages
import numpy as np
from pathlib import Path



def find_box_center(img_cv, x, y, roi_size=120):
    """Détecte le centre de la case autour du clic (x, y)."""
    h, w, _ = img_cv.shape
    x1, y1 = max(0, int(x - roi_size//2)), max(0, int(y - roi_size//2))
    x2, y2 = min(w, int(x + roi_size//2)), min(h, int(y + roi_size//2))
    roi = img_cv[y1:y2, x1:x2]

    # Convertir en niveaux de gris + seuillage
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Détection de contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return x, y  # pas de contour détecté

    # Contour le plus grand (la case)
    contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return x, y

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # Recentrer dans l'image originale
    return x1 + cx, y1 + cy


def annotate(jpg_file: str) -> dict:
    img_pil = Image.open(jpg_file).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    fig, ax = plt.subplots()
    ax.imshow(img_pil)
    ax.set_title("Cliquez sur chaque case OMR (ordre : Q1 A→D puis Q2 A→D)\nAppuyez sur Entrée à la fin.")
    points = plt.ginput(n=-1, timeout=0)
    plt.close()

    centers = []
    for i, (x, y) in enumerate(points):
        cx, cy = find_box_center(img_cv, x, y)
        centers.append({
            "id": f"Q{i//4+1}_{chr(65 + i%4)}",
            "cx": int(cx),
            "cy": int(cy),
            "type": "omr_center"
        })

    # visuel (facultatif mais utile)
    vis = img_pil.copy()
    draw = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for c in centers:
        cx, cy = c["cx"], c["cy"]
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], outline=(255, 0, 0), width=3)
        draw.text((cx + 12, cy - 8), c["id"], fill=(255, 0, 0), font=font)

    out_jpg = str(Path(jpg_file).with_name(Path(jpg_file).stem + "_centers.jpg"))
    vis.save(out_jpg, quality=95)
    print(f"🖼️  Image annotée enregistrée : {out_jpg}")

    return {
        "image": jpg_file,
        "centers": centers
    }


def annotate_template_meta(model_jpg: str) -> dict:
    bgr = cv2.imread(model_jpg)
    if bgr is None:
        raise FileNotFoundError(model_jpg)
    H, W = bgr.shape[:2]

    quad_bar = detect_gray_bar(bgr)
    xb, yb, wb, hb = cv2.boundingRect(quad_bar.astype(np.int32))

    quad_num = detect_bottom_number(bgr)
    xn, yn, wn, hn = cv2.boundingRect(quad_num.astype(np.int32))

    return {
        "template": {
            "size": {"width": int(W), "height": int(H)},
            "gray_bar": {"x": int(xb), "y": int(yb), "w": int(wb), "h": int(hb)},
            "bottom_number": {"x": int(xn), "y": int(yn), "w": int(wn), "h": int(hn)}
        }
    }


def build_layout(pdf_file: str, jpg_dir: str, layout_path: str) -> dict:
    # Extraction de toutes les pages du PDF
    pages = import_pdf_pages(pdf_file, jpg_dir)

    # Annotation de chaque page (tout en mémoire)
    layout_data = {"pages": []}
    for i, jpg_file in enumerate(pages):
        print(f"\n=== Annotation de la page {i+1}/{len(pages)} ===")

        page_omr = annotate(jpg_file)                 # dict
        page_meta = annotate_template_meta(jpg_file)  # dict

        # fusion simple + index
        page_data = {**page_omr, **page_meta}
        page_data["index"] = i + 1
        layout_data["pages"].append(page_data)

    # Sauvegarde du layout multi-page (seul fichier écrit)
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Layout multi-pages créé : {layout_path}")

    return layout_data











































def annotate_json(jpg_file, layout):
    img_pil = Image.open(jpg_file).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    fig, ax = plt.subplots()
    ax.imshow(img_pil)
    ax.set_title("Cliquez sur chaque case OMR (ordre : Q1 A→D puis Q2 A→D)\nAppuyez sur Entrée à la fin.")
    points = plt.ginput(n=-1, timeout=0)
    plt.close()

    centers = []
    for i, (x, y) in enumerate(points):
        cx, cy = find_box_center(img_cv, x, y)
        centers.append({
            "id": f"Q{i//4+1}_{chr(65 + i%4)}",
            "cx": int(cx),
            "cy": int(cy),
            "type": "omr_center"
        })

    with open(layout, "w", encoding="utf-8") as f:
        json.dump({"image": jpg_file, "centers": centers}, f, indent=2, ensure_ascii=False)

    vis = img_pil.copy()
    draw = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for c in centers:
        cx, cy = c["cx"], c["cy"]
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], outline=(255, 0, 0), width=3)
        draw.text((cx + 12, cy - 8), c["id"], fill=(255, 0, 0), font=font)

    out_jpg = str(Path(jpg_file).with_name(Path(jpg_file).stem + "_centers.jpg"))
    vis.save(out_jpg, quality=95)
    print(f"✅ Centres enregistrés dans {layout}")
    print(f"🖼️  Image annotée enregistrée : {out_jpg}")




def annotate_template_meta_json(model_jpg: str, layout_json: str) -> None:
    bgr = cv2.imread(model_jpg)
    if bgr is None:
        raise FileNotFoundError(model_jpg)
    H, W = bgr.shape[:2]

    quad_bar = detect_gray_bar(bgr)
    xb, yb, wb, hb = cv2.boundingRect(quad_bar.astype(np.int32))

    quad_num = detect_bottom_number(bgr)
    xn, yn, wn, hn = cv2.boundingRect(quad_num.astype(np.int32))

    try:
        with open(layout_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {}

    data["template"] = {
        "size": {"width": W, "height": H},
        "gray_bar": {"x": int(xb), "y": int(yb), "w": int(wb), "h": int(hb)},
        "bottom_number": {"x": int(xn), "y": int(yn), "w": int(wn), "h": int(hn)}
    }

    with open(layout_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✅ Méta template (auto) écrite dans {layout_json}")