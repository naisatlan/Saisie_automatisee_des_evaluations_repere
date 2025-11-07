import os
import cv2
import json
import numpy as np
from pathlib import Path

# easyocr (OCR principal)
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    print("⚠️ easyocr non installé — fallback vers Tesseract.")
    EASYOCR_AVAILABLE = False

# Tesseract (fallback)
import pytesseract

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# Initialise easyocr une seule fois (meilleure perf)
ocr_engine = None
if EASYOCR_AVAILABLE:
    # tu peux ajuster les langues ici
    ocr_engine = easyocr.Reader(['fr', 'en'], gpu=False)


def _load_layout(layout_like):
    """Charge le layout depuis un fichier ou un dict."""
    if isinstance(layout_like, (str, Path)):
        with open(layout_like, "r", encoding="utf-8") as f:
            return json.load(f)
    elif isinstance(layout_like, dict):
        return layout_like
    else:
        raise TypeError("layout must be a path or a dict")


# ---------------------------------------------------------------------------
# PRÉTRAITEMENT
# ---------------------------------------------------------------------------

def preprocess_for_ocr(roi):
    """Prépare une zone pour OCR : niveaux de gris, contraste, nettoyage."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


# ---------------------------------------------------------------------------
# OCR : easyocr puis fallback Tesseract
# ---------------------------------------------------------------------------

def ocr_easyocr(preprocessed_image):
    """Effectue l’OCR avec easyocr (chiffres uniquement)."""
    if not EASYOCR_AVAILABLE or ocr_engine is None:
        return ""

    # allowlist ne marche que sur certaines versions, donc on filtre ensuite
    results = ocr_engine.readtext(preprocessed_image, detail=0, paragraph=False)
    if not results:
        return ""
    text = "".join(results).strip()
    # Nettoyage : ne garder que les chiffres
    text = "".join(c for c in text if c.isdigit())
    return text


def ocr_tesseract(preprocessed_image):
    """Fallback avec Tesseract."""
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    text = pytesseract.image_to_string(preprocessed_image, config=config)
    text = text.strip().replace("\n", "").replace("\f", "")
    # Ne garder que les chiffres
    text = "".join(c for c in text if c.isdigit())
    return text


# ---------------------------------------------------------------------------
# LECTURE DES BOXES
# ---------------------------------------------------------------------------

def read_boxes_with_ocr(jpg_file, layout_like, margin=5, page_index=None):
    """
    Lis chaque case numérique définie dans le layout et renvoie le texte OCRisé.
    """
    img = cv2.imdecode(np.fromfile(jpg_file, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Impossible d'ouvrir {jpg_file}")

    data = _load_layout(layout_like)

    # Trouve les cases à lire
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
        # (optionnel) si tu veux limiter aux zones numériques :
        # if b.get("type") != "numeric_box":
        #     continue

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

        preprocessed = preprocess_for_ocr(roi)

        # OCR principal : easyocr
        text = ""
        if EASYOCR_AVAILABLE:
            text = ocr_easyocr(preprocessed)

        # fallback si rien détecté ou easyocr absent
        if not text:
            text = ocr_tesseract(preprocessed)

        results[b["id"]] = text or ""

    # Log lisible
    print("\nRésultats OCR :")
    for k, v in results.items():
        print(f"  {k} : '{v}'")

    return results


# ---------------------------------------------------------------------------
# PAGE COMPLÈTE
# ---------------------------------------------------------------------------

def read_numeric_page(jpg_file, layout_like, page_index=None):
    results = read_boxes_with_ocr(jpg_file, layout_like, page_index=page_index)
    print("\nValeurs finales :")
    for k, v in results.items():
        print(f"  {k} → {v}")
    return results
