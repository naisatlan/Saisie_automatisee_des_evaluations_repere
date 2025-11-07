import matplotlib.pyplot as plt
import json
from PIL import Image, ImageDraw, ImageFont
import cv2
from .scaling import detect_bottom_number, detect_gray_bar
from .import_export import import_pdf_pages
import numpy as np
from pathlib import Path


def find_box(img_cv, x, y, w, h, margin=10):
    """
    Affine une boîte (x,y,w,h) en détectant la case réelle à l'intérieur
    via analyse de contours.
    Retourne une boîte rectifiée (x', y', w', h').
    """
    H, W = img_cv.shape[:2]
    x1 = max(0, int(x - margin))
    y1 = max(0, int(y - margin))
    x2 = min(W, int(x + w + margin))
    y2 = min(H, int(y + h + margin))

    roi = img_cv[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        # Aucun contour détecté, on garde la boîte initiale
        return int(x), int(y), int(w), int(h)

    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)

    # Correction relative aux coordonnées globales
    bx += x1
    by += y1
    return int(bx), int(by), int(bw), int(bh)


def annotate_boxes(jpg_file: str) -> dict:
    """
    Permet à l'utilisateur de tracer des rectangles (zones à chiffres) sur une image.
    Chaque rectangle est ensuite affiné automatiquement par analyse de contours.
    """

    img_pil = Image.open(jpg_file).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    fig, ax = plt.subplots()
    ax.imshow(img_pil)
    ax.set_title("Dessinez chaque case à chiffres (clic et glisser)\nFermez la fenêtre quand terminé.")

    from matplotlib.widgets import RectangleSelector
    rects = []

    def on_select(eclick, erelease):
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        rects.append((x, y, w, h))
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='red', linewidth=2))
        plt.draw()

    selector = RectangleSelector(
        ax, on_select,
        useblit=True,
        button=[1],
        minspanx=5, minspany=5,
        spancoords='pixels',
        interactive=True
    )
    plt.show()

    boxes = []
    for i, (x, y, w, h) in enumerate(rects):
        fx, fy, fw, fh = find_box(img_cv, x, y, w, h)
        boxes.append({
            "id": f"Box_{i+1}",
            "x": fx,
            "y": fy,
            "w": fw,
            "h": fh,
            "type": "numeric_box"
        })

    # Visualisation des résultats
    vis = img_pil.copy()
    draw = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
        draw.text((x + 5, y - 10), b["id"], fill=(255, 0, 0), font=font)

    out_jpg = str(Path(jpg_file).with_name(Path(jpg_file).stem + "_boxes.jpg"))
    vis.save(out_jpg, quality=95)
    print(f"Image annotée enregistrée : {out_jpg}")

    return {
        "image": jpg_file,
        "boxes": boxes
    }


def annotate_template_meta(model_jpg: str) -> dict:
    """Détecte automatiquement les repères de position (barre grise et numéro bas)."""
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
    """Construit un layout multi-pages pour des cases numériques."""
    pages = import_pdf_pages(pdf_file, jpg_dir)

    layout_data = {"pages": []}
    for i, jpg_file in enumerate(pages):
        print(f"\n=== Annotation de la page {i+1}/{len(pages)} ===")

        page_boxes = annotate_boxes(jpg_file)
        page_meta = annotate_template_meta(jpg_file)

        page_data = {**page_boxes, **page_meta}
        page_data["index"] = i + 1
        layout_data["pages"].append(page_data)

    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout_data, f, indent=2, ensure_ascii=False)
    print(f"Layout multi-pages créé : {layout_path}")

    return layout_data
