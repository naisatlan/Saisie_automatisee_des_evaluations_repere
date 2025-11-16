import cv2
import json
from pathlib import Path
import numpy as np
from .detection import find_box_qcm, _load_layout


def reading_qcm(jpg_file, layout, margin=5, page_index=None):
    img = cv2.imread(jpg_file)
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

    with open(layout, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "centers" in data:
        centers = data["centers"]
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
        centers = data["pages"][page_index]["centers"]
    else:
        raise KeyError("Layout invalide : aucune clé 'centers' ou 'pages'.")

    results = {}
    for c in centers:
        cx, cy = c["cx"], c["cy"]
        new_cx, new_cy, bbox = find_box_qcm(img, cx, cy, roi_size=120)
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

    for k, v in results.items():
        print(f"{k} : {v}")

    return results


def interpretation(results, layout_like, min_abs=0.06, gap=0.02):
    data = _load_layout(layout_like)
    choices = {}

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

        if best >= min_abs and (best - second) >= gap:
            choices[q] = best_id.split("_")[-1]
        else:
            choices[q] = "non défini"

    print("Réponses extraites :", choices)
    return choices


def extract_questions(layout_like):
    data = _load_layout(layout_like)

    items = []

    if "centers" in data or "bboxes" in data:
        items.extend(data.get("centers", []))
        items.extend(data.get("bboxes", []))

    if "pages" in data:
        for page in data["pages"]:
            items.extend(page.get("centers", []))
            items.extend(page.get("bboxes", []))

    questions = []
    seen = set()
    for it in items:
        q = it["id"].split("_")[0]
        if q not in seen:
            seen.add(q)
            questions.append(q)

    import re
    def qkey(q):
        m = re.search(r"\d+", q)
        return int(m.group(0)) if m else 9999
    questions.sort(key=qkey)
    return questions
