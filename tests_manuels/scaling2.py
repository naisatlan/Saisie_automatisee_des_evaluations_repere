from __future__ import annotations
from typing import Optional
import json
import cv2
import numpy as np
from pathlib import Path
import os


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = np.argmin(s)
    br = np.argmax(s)
    tr = np.argmin(d)
    bl = np.argmax(d)
    return np.array([pts[tl], pts[tr], pts[br], pts[bl]], dtype=np.float32)


"""def detect_gray_bar(bgr: np.ndarray) -> np.ndarray:

    H, W = bgr.shape[:2]
    roi_y0 = int(round(0.07 * H))   # 7% de la hauteur
    roi_y1 = int(round(0.10  * H))   # 10%  de la hauteur
    roi_h  = max(1, roi_y1 - roi_y0)
    roi = bgr[roi_y0:roi_y1, int(round(0.03*W)):int(round(0.97*W))].copy()

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (0, 0, 110), (179, 60, 220))
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (W // 15 | 1, max(5, roi_h // 60) | 1))
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, k1, iterations=2)

    cnts, _ = cv2.findContours(mask1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quad = None
    if cnts:
        best = None
        best_score = -1.0
        for c in cnts:
            rect = cv2.minAreaRect(c)
            (cx, cy), (w, h), _ = rect
            if w < h: w, h = h, w
            area = w * h
            aspect = w / max(h, 1)
            top_frac = cy / roi_h
            score = area * (aspect / 10.0)
            if top_frac < 0.6 and w > 0.5 * W and aspect > 6 and score > best_score:
                best = rect
                best_score = score
        if best is not None:
            box = cv2.boxPoints(best)
            box[:, 1] += roi_y0
            quad = _order_quad_tl_tr_br_bl(box)

    if quad is None:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (W // 12 | 1, max(5, roi_h // 80) | 1))
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, k2, iterations=2)

        cnts, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best = max(cnts, key=cv2.contourArea)
            box = cv2.boxPoints(cv2.minAreaRect(best))
            box[:, 1] += roi_y0
            quad = _order_quad_tl_tr_br_bl(box)

    if quad is None:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        prof = gray.mean(axis=1)
        win = max(11, roi_h // 50 | 1)
        prof_smooth = np.convolve(prof, np.ones(win) / win, mode="same")
        thresh = np.percentile(prof_smooth, 35)
        mask_rows = (prof_smooth < thresh).astype(np.uint8)
        mask_rows = cv2.dilate(mask_rows.reshape(-1, 1), np.ones((win, 1), np.uint8), iterations=1).ravel()
        best_len = 0
        best_start = 0
        cur = 0
        start = 0
        for i, v in enumerate(mask_rows):
            if v:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best_len:
                    best_len = cur
                    best_start = start
            else:
                cur = 0
        if best_len > roi_h * 0.05:
            y1 = int(best_start)
            y2 = int(best_start + best_len)
            y2 = min(y2, y1 + max(8, roi_h // 8))
            quad = np.array(
                [[0, y1 + roi_y0], [W - 1, y1 + roi_y0], [W - 1, y2 + roi_y0], [0, y2 + roi_y0]],
                dtype=np.float32,
            )

    if quad is None:
        raise RuntimeError("Bande grise introuvable.")

    dbg = bgr.copy()
    cv2.polylines(dbg, [quad.reshape(-1, 1, 2).astype(np.int32)], True, (0, 0, 255), 2)
    for (x, y), lab in zip(quad, ["TL", "TR", "BR", "BL"]):
        p = (int(round(x)), int(round(y)))
        cv2.circle(dbg, p, 5, (0, 255, 0), -1)
        cv2.putText(dbg, lab, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    return quad.astype(np.float32)"""


def detect_bottom_number(bgr: np.ndarray) -> np.ndarray:
    H, W = bgr.shape[:2]
    roi_y0 = int(0.95 * H)   # zone basse du document
    roi = bgr[roi_y0:H, 0:int(0.25 * W)].copy()  # quart inférieur gauche

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("Numéro bas introuvable.")

    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    quad = np.array([
        [x, y + roi_y0],
        [x + w, y + roi_y0],
        [x + w, y + roi_y0 + h],
        [x, y + roi_y0 + h]
    ], dtype=np.float32)

    return quad



def detect_gray_bar(bgr: np.ndarray) -> np.ndarray:
    H, W = bgr.shape[:2]
    roi_y0 = int(round(0.07 * H))
    roi_y1 = int(round(0.105 * H))
    roi = bgr[roi_y0:roi_y1, :].copy()

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        fx, fy, fw, fh = 177, 268, 2126, 59
        quad = np.array([
        [fx,       fy      ],
        [fx + fw,  fy      ],
        [fx + fw,  fy + fh ],
        [fx,       fy + fh ]
        ], dtype=np.float32)
        return quad


    c = max(cnts, key=cv2.contourArea)

    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box[:, 1] += roi_y0
    quad = box.astype(np.float32)

    return quad

def scale_align_scan_to_template(scan_jpg: str,
                                 layout_json: str,
                                 out_jpg: Optional[str] = None) -> str:

    with open(layout_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "template" in data:
        tpl = data["template"]
    elif "pages" in data:
        page_num = None
        stem = Path(scan_jpg).stem
        if "_page" in stem:
            try:
                page_num = int(stem.split("_page")[-1])
            except ValueError:
                page_num = 1
        if page_num and len(data["pages"]) >= page_num:
            tpl = data["pages"][page_num - 1]["template"]
        else:
            tpl = data["pages"][0]["template"]
    else:
        raise KeyError("Aucune section 'template' ni 'pages' trouvée dans le layout.")

    Wt, Ht = tpl["size"]["width"], tpl["size"]["height"]


    gx, gy, gw, gh = tpl["gray_bar"]["x"], tpl["gray_bar"]["y"], tpl["gray_bar"]["w"], tpl["gray_bar"]["h"]
    has_bottom = "bottom_number" in tpl and all(k in tpl["bottom_number"] for k in ("x", "y", "w", "h"))
    if has_bottom:
        bx, by, bw, bh = (tpl["bottom_number"]["x"], tpl["bottom_number"]["y"],
                          tpl["bottom_number"]["w"], tpl["bottom_number"]["h"])

    #scan = cv2.imread(scan_jpg)
    scan = cv2.imdecode(np.fromfile(scan_jpg, np.uint8), cv2.IMREAD_UNCHANGED)
    
    if scan is None:
        raise FileNotFoundError(scan_jpg)

    src_bar = detect_gray_bar(scan)
    src_bar = _order_quad_tl_tr_br_bl(src_bar)

    src_num = None
    if has_bottom:
        try:
            src_num = detect_bottom_number(scan)
            src_num = _order_quad_tl_tr_br_bl(src_num)
        except Exception:
            src_num = None

    dst_bar = np.array([[gx,     gy],
                        [gx+gw,  gy],
                        [gx+gw,  gy+gh],
                        [gx,     gy+gh]], dtype=np.float32)
    dst_bar = _order_quad_tl_tr_br_bl(dst_bar)

    if has_bottom:
        dst_num = np.array([[bx,     by],
                            [bx+bw,  by],
                            [bx+bw,  by+bh],
                            [bx,     by+bh]], dtype=np.float32)
        dst_num = _order_quad_tl_tr_br_bl(dst_num)
    else:
        dst_num = None

    src_pts = [src_bar]
    dst_pts = [dst_bar]
    if has_bottom and (src_num is not None):
        src_pts.append(src_num)
        dst_pts.append(dst_num)

    src_pts = np.vstack(src_pts).astype(np.float32)
    dst_pts = np.vstack(dst_pts).astype(np.float32)

    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=2000, confidence=0.99)

    if M is None:
        M, inliers = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC,
                                          ransacReprojThreshold=3.0, maxIters=2000, confidence=0.99)
    if M is None:
        src3 = np.vstack([src_bar[0], src_bar[1], src_bar[3]])
        dst3 = np.vstack([dst_bar[0], dst_bar[1], dst_bar[3]])
        M = cv2.getAffineTransform(src3.astype(np.float32), dst3.astype(np.float32))

    aligned = cv2.warpAffine(scan, M, (Wt, Ht), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    if out_jpg is None:
        out_jpg = str(Path(scan_jpg).with_name(Path(scan_jpg).stem + "_aligned.jpg"))
    cv2.imwrite(out_jpg, aligned)
    return out_jpg


def debug_draw_mark(img_path: str, debug_path):
    #bgr = cv2.imread(img_path)
    bgr= cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_UNCHANGED)
    bar = detect_gray_bar(bgr)
    num = detect_bottom_number(bgr)
    dbg = bgr.copy()
    cv2.polylines(dbg, [bar.reshape(-1,1,2).astype(np.int32)], True, (0,0,255), 2)
    cv2.polylines(dbg, [num.reshape(-1,1,2).astype(np.int32)], True, (255,0,0), 2)
    cv2.imwrite("debug_bar_and_number.jpg", debug_path)



def cv2_save_utf8(path: str, img) -> None:
    path = str(path)
    ext = Path(path).suffix
    if not ext:
        ext = ".jpg"
        path = path + ext
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Échec imencode pour {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf.tofile(path)  # ✅ supporte les chemins Unicode sous Windows


def debug_draw_mark(img_path: str, debug_path: str):
    bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise FileNotFoundError(f"Impossible de lire l'image: {img_path}")

    bar = detect_gray_bar(bgr)
    num = detect_bottom_number(bgr)

    dbg = bgr.copy()
    cv2.polylines(dbg, [bar.reshape(-1,1,2).astype(np.int32)], True, (0,0,255), 2)
    cv2.polylines(dbg, [num.reshape(-1,1,2).astype(np.int32)], True, (255,0,0), 2)

    cv2_save_utf8(debug_path, dbg)  # <-- au lieu de cv2.imwrite
    print(f"✅ Image debug écrite: {os.path.abspath(debug_path)}")
