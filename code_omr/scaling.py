from __future__ import annotations
from typing import Optional
import json
import cv2
import numpy as np
from pathlib import Path


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = np.argmin(s)
    br = np.argmax(s)
    tr = np.argmin(d)
    bl = np.argmax(d)
    return np.array([pts[tl], pts[tr], pts[br], pts[bl]], dtype=np.float32)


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


def detect_bottom_number(bgr: np.ndarray) -> np.ndarray:
    H, W = bgr.shape[:2]
    roi_y0 = int(0.95 * H)
    roi = bgr[roi_y0:H, 0:int(0.25 * W)].copy()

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

    bx, by, bw, bh = (tpl["bottom_number"]["x"], tpl["bottom_number"]["y"],
                    tpl["bottom_number"]["w"], tpl["bottom_number"]["h"])

    #scan = cv2.imread(scan_jpg)
    scan = cv2.imdecode(np.fromfile(scan_jpg, np.uint8), cv2.IMREAD_UNCHANGED)
    
    if scan is None:
        raise FileNotFoundError(scan_jpg)

    src_bar = detect_gray_bar(scan)
    src_bar = _order_quad_tl_tr_br_bl(src_bar)
    src_num = detect_bottom_number(scan)
    src_num = _order_quad_tl_tr_br_bl(src_num)

    dst_bar = np.array([[gx,     gy],
                        [gx+gw,  gy],
                        [gx+gw,  gy+gh],
                        [gx,     gy+gh]], dtype=np.float32)
    dst_bar = _order_quad_tl_tr_br_bl(dst_bar)

    dst_num = np.array([[bx,     by],
                        [bx+bw,  by],
                        [bx+bw,  by+bh],
                        [bx,     by+bh]], dtype=np.float32)
    dst_num = _order_quad_tl_tr_br_bl(dst_num)

    src_pts = [src_bar]
    dst_pts = [dst_bar]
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
