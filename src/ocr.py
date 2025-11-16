import os
import cv2
import json
import numpy as np
from pathlib import Path
import logging
from .detection import _load_layout

logging.getLogger("ppocr").setLevel(logging.ERROR)

try:
    from paddleocr import PaddleOCR
    print("PaddleOCR détecté")
    PADDLE_AVAILABLE = True
except ImportError:
    print("PaddleOCR non installé — installez-le avec : pip install paddleocr paddlepaddle")
    PADDLE_AVAILABLE = False

ocr_engine = None
if PADDLE_AVAILABLE:

    ocr_engine = PaddleOCR(
        use_angle_cls=False,
        lang="fr",
        use_gpu=False,
        det=False,
        show_log=False
    )
    

def read_boxes_with_ocr(jpg_file, layout_like, margin=5, page_index=None):
    if not PADDLE_AVAILABLE or ocr_engine is None:
        raise RuntimeError("PaddleOCR non initialisé")

    img = cv2.imdecode(np.fromfile(jpg_file, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Impossible d'ouvrir {jpg_file}")

    data = _load_layout(layout_like)

    if "boxes" in data:
        boxes = data["boxes"]
    elif "pages" in data:
        if page_index is None:
            stem = Path(jpg_file).stem
            if "_page" in stem:
                try:
                    page_index = int(stem.split("_page")[-1]) - 1
                except ValueError:
                    page_index = 0
            else:
                page_index = 0
        boxes = data["pages"][page_index].get("boxes", [])
    else:
        raise KeyError("Layout invalide : aucune clé 'boxes' ou 'pages'.")

    results = {}

    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        x += margin
        y += margin
        w = max(1, w - 2 * margin)
        h = max(1, h - 2 * margin)
        H, W = img.shape[:2]
        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        w = min(w, W - x)
        h = min(h, H - y)

        roi = img[int(y):int(y + h), int(x):int(x + w)]
        if roi.size == 0:
            results[b["id"]] = ""
            continue

        preprocessed = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        tmp_path = Path("temp_box.jpg")
        cv2.imwrite(str(tmp_path), preprocessed)

        ocr_result = ocr_engine.ocr(str(tmp_path), det=False, cls=False)
        os.remove(tmp_path)

        if ocr_result and len(ocr_result[0]) > 0:
            text = ocr_result[0][0][0]
        else:
            text = ""

        text = "".join(c for c in text if c not in " .,()[]-").translate(str.maketrans({"Z": "2", "z": "2", "S": "5", "s": "5", "%": "8", "B": "8", "b": "6"}))
        results[b["id"]] = text or ""

    print("\nRésultats OCR :")
    for k, v in results.items():
        print(f"  {k} : '{v}'")

    return results