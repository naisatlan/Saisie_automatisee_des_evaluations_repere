import cv2
import json
from pathlib import Path


def _load_layout(layout_like):
    if isinstance(layout_like, (str, Path)):
        with open(layout_like, "r", encoding="utf-8") as f:
            return json.load(f)
    elif isinstance(layout_like, dict):
        return layout_like
    else:
        raise TypeError("layout must be a path or a dict")
    

def find_box(img_cv, x1, y1, x2, y2):
    H, W = img_cv.shape[:2]

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(W, int(x2))
    y2 = min(H, int(y2))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = img_cv[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    c = max(cnts, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    bx += x1
    by += y1
    M = cv2.moments(c)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"]) + x1
        cy = int(M["m01"] / M["m00"]) + y1
    else:
        cx = cy = None

    return bx, by, bw, bh, cx, cy


def find_box_text(img_cv, x, y, w, h, margin=10):
    x1 = x - margin
    y1 = y - margin
    x2 = x + w + margin
    y2 = y + h + margin

    res = find_box(img_cv, x1, y1, x2, y2)
    if res is None:
        return int(x), int(y), int(w), int(h)

    bx, by, bw, bh, _, _ = res
    return int(bx), int(by), int(bw), int(bh)


def find_box_qcm(img_cv, x, y, roi_size=120):
    x1 = x - roi_size // 2
    y1 = y - roi_size // 2
    x2 = x + roi_size // 2
    y2 = y + roi_size // 2

    res = find_box(img_cv, x1, y1, x2, y2)
    if res is None:
        return int(x), int(y), None

    bx, by, bw, bh, cx, cy = res
    if cx is None or cy is None:
        return int(x), int(y), None
    bbox = (int(bx), int(by), int(bw), int(bh))
    return int(cx), int(cy), bbox
