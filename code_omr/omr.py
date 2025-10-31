#omr
import cv2
import json
from pathlib import Path

import numpy as np

def _load_layout(layout_like):
    """Accepte soit un chemin (str/Path), soit un dict déjà chargé."""
    if isinstance(layout_like, (str, Path)):
        with open(layout_like, "r", encoding="utf-8") as f:
            return json.load(f)
    elif isinstance(layout_like, dict):
        return layout_like
    else:
        raise TypeError("layout must be a path or a dict")

def find_box_center(
    img_cv,
    x,
    y,
    roi_size=120,
    debug=False,
    debug_id="",
    debug_dir="debug_find_box"
):
    """
    Détecte le centre et la bounding box d'une case autour du point (x, y).
    Retourne (cx, cy, bbox) où bbox = (x_min, y_min, w, h) en coordonnées globales.
    """
    import os
    os.makedirs(debug_dir, exist_ok=True)

    h, w, _ = img_cv.shape
    x1, y1 = max(0, int(x - roi_size // 2)), max(0, int(y - roi_size // 2))
    x2, y2 = min(w, int(x + roi_size // 2)), min(h, int(y + roi_size // 2))
    roi = img_cv[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Seuillage adaptatif pour les scans
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx, cy = x, y
    bbox = None
    chosen_contour = None

    if contours:
        contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"]) + x1
            cy = int(M["m01"] / M["m00"]) + y1
            chosen_contour = contour
            x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
            bbox = (x1 + x_c, y1 + y_c, w_c, h_c)

    # --- Debug visuel ---
    if debug:
        dbg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(dbg, contours, -1, (0, 255, 0), 1)
        if chosen_contour is not None:
            c_shift = chosen_contour - [x1, y1]
            cv2.drawContours(dbg, [c_shift], -1, (0, 0, 255), 2)
        cx_rel, cy_rel = int(x - x1), int(y - y1)
        cv2.circle(dbg, (cx_rel, cy_rel), 3, (255, 0, 0), -1)
        cv2.circle(dbg, (int(cx - x1), int(cy - y1)), 3, (0, 0, 255), -1)
        cv2.imwrite(f"{debug_dir}/find_box_{debug_id or f'{int(x)}_{int(y)}'}.jpg", dbg)

    return cx, cy, bbox


def reading_qcm(jpg_file, layout, margin=5, page_index=None):
    img = cv2.imread(jpg_file)
    #img= cv2.imdecode(np.fromfile(jpg_file, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Impossible d'ouvrir {jpg_file}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)

    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35, 10
    )
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # --- Lecture du layout ---
    with open(layout, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 🔹 Compatibilité mono/multi-pages
    if "centers" in data:
        centers = data["centers"]
    elif "pages" in data:
        if page_index is None:
            # essaie de deviner la page à partir du nom du fichier
            stem = Path(jpg_file).stem
            if "_page" in stem:
                try:
                    page_index = int(stem.split("_page")[-1]) - 1
                except ValueError:
                    page_index = 0
            else:
                page_index = 0
        centers = data["pages"][page_index]["centers"]
    else:
        raise KeyError("Layout invalide : aucune clé 'centers' ou 'pages'.")

    # --- Boucle habituelle ---
    results = {}
    for c in centers:
        cx, cy = c["cx"], c["cy"]
        new_cx, new_cy, bbox = find_box_center(img, cx, cy, roi_size=120)
        if bbox is None:
            results[c["id"]] = 0
            continue
        x, y, w, h = bbox
        x += margin; y += margin; w -= 2 * margin; h -= 2 * margin
        H, W = binary.shape
        x = max(0, x); y = max(0, y)
        w = max(1, min(w, W - x)); h = max(1, min(h, H - y))
        fill_percent = binary[y:y+h, x:x+w].mean() / 255.0
        results[c["id"]] = round(fill_percent, 3)

    print("Taux de remplissage :")
    for k, v in results.items():
        print(f"{k} : {v}")

    # (optionnel) debug visuel
    debug_vis = img.copy()
    for c in centers:
        cx, cy = c["cx"], c["cy"]
        _, _, bbox = find_box_center(img, cx, cy, roi_size=120)
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(debug_vis, (x, y), (x+w, y+h), (0, 0, 255), 2)
    cv2.imwrite("debug_boxes_detected.jpg", debug_vis)

    return results




def interpretation(results, layout_like, min_abs=0.06, gap=0.02):
    data = _load_layout(layout_like)
    choices = {}
    print("🧩 Exemple de résultats transmis :", list(results.items())[:8])
    print("🔎 Questions détectées dans layout :", extract_questions(data))


    for q in extract_questions(data):
        opts = []
        for o in "ABCD":
            oid = f"{q}_{o}"
            if oid in results:
                try:
                    val = float(results[oid])
                    if np.isnan(val):
                        val = 0.0
                except Exception:
                    val = 0.0
                opts.append((oid, val))

        if not opts:
            choices[q] = "non défini"
            continue

        vals = sorted(opts, key=lambda t: t[1], reverse=True)
        best_id, best = vals[0]
        second = vals[1][1] if len(vals) > 1 else 0.0

        # debug local
        print(f"\n{q} → valeurs : {vals}")
        print(f"  meilleur={best_id} ({best:.3f}), second={second:.3f}")

        if best >= min_abs and (best - second) >= gap:
            choices[q] = best_id.split("_")[-1]
        else:
            choices[q] = "non défini"

    print("✅ Réponses extraites :", choices)
    return choices






def extract_questions(layout_like):
    data = _load_layout(layout_like)

    # On récupère toutes les zones OMR, qu’elles soient à la racine ou dans des pages
    items = []

    # Cas 1 : layout simple
    if "centers" in data or "bboxes" in data:
        items.extend(data.get("centers", []))
        items.extend(data.get("bboxes", []))

    # Cas 2 : layout multi-page
    if "pages" in data:
        for page in data["pages"]:
            items.extend(page.get("centers", []))
            items.extend(page.get("bboxes", []))

    # Extraction unique des questions (Q1, Q2, ...)
    questions = []
    seen = set()
    for it in items:
        q = it["id"].split("_")[0]  # garde le "Q" déjà présent
        if q not in seen:
            seen.add(q)
            questions.append(q)

    # Tri numérique pour garder l’ordre Q1, Q2, Q10, ...
    import re
    def qkey(q):
        m = re.search(r"\d+", q)
        return int(m.group(0)) if m else 9999
    questions.sort(key=qkey)

    print(f"🔎 Questions détectées dans layout : {questions}")
    return questions



