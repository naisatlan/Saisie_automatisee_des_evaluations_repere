import json
import numpy as np
import cv2
import pytest
from pathlib import Path

from src.scaling import _order_quad_tl_tr_br_bl, detect_bottom_number, detect_gray_bar, scale_align_scan_to_template, debug_draw_mark
from src.detection import find_box_qcm

@pytest.fixture
def test_dir():
    return Path(__file__).parent

@pytest.fixture
def tmp_image(test_dir):
    return test_dir / "copie_eleve1_page5.jpg"

@pytest.fixture
def layout_json(test_dir):
    return test_dir / "layout_page5.json"


def test_order_quad_function():
    pts = np.array([[100, 200], [200, 200], [100, 100], [200, 100]], np.float32)
    ordered = _order_quad_tl_tr_br_bl(pts)
    expected = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], np.float32)
    assert np.allclose(ordered, expected)

def test_detect_gray_bar(tmp_image):
    img = cv2.imdecode(np.fromfile(tmp_image, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, "Impossible de lire l’image test."

    quad = detect_gray_bar(img)
    assert quad.shape == (4, 2)

    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    expected = dict(x=160, y=253, w=2102, h=69)
    tol = 20

    for key, exp in expected.items():
        val = locals()[key]
        assert abs(val - exp) <= tol, f"{key} = {val}, attendu ≈ {exp} ±{tol}"

    assert quad[:, 1].mean() < 0.25 * img.shape[0]

def test_detect_gray_bar_no_contours():
    img = np.full((1000, 2000, 3), 255, np.uint8)
    quad = detect_gray_bar(img)
    expected = np.array([
        [177, 268],
        [2303, 268],
        [2303, 327],
        [177, 327]
    ], dtype=np.float32)
    assert np.allclose(quad, expected)


def test_detect_bottom_number(tmp_image):
    img = cv2.imdecode(np.fromfile(tmp_image, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, "Impossible de lire l’image test."

    quad = detect_bottom_number(img)
    assert quad.shape == (4, 2)

    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    expected = dict(x=230, y=3358, w=119, h=28)
    tol = 20

    for key, exp in expected.items():
        val = locals()[key]
        assert abs(val - exp) <= tol, f"{key} = {val}, attendu ≈ {exp} ±{tol}"

    assert quad[:, 1].mean() > 0.85 * img.shape[0]

def test_detect_bottom_number_no_contours():
    img = np.full((1000, 1000, 3), 255, np.uint8)
    with pytest.raises(RuntimeError, match="Numéro bas introuvable"):
        detect_bottom_number(img)


def test_scale_align_scan_to_template(tmp_image, layout_json, tmp_path):

    out_path = tmp_path / "aligned_test.jpg"
    result_path = scale_align_scan_to_template(str(tmp_image), str(layout_json), str(out_path))
    assert Path(result_path).exists(), "L’image alignée n’a pas été créée."

    with open(layout_json, "r", encoding="utf-8") as f:
        layout = json.load(f)

    aligned = cv2.imdecode(np.fromfile(result_path, np.uint8), cv2.IMREAD_UNCHANGED)
    assert aligned is not None, "Impossible de charger l’image alignée."

    crop_margin = 100
    H, W = aligned.shape[:2]
    cropped = aligned[0:H, crop_margin:W - crop_margin]
    assert cropped.shape[0] > 0 and cropped.shape[1] > 0, "Le recadrage a vidé l’image !"

    centers = []
    if "pages" in layout:
        for p in layout["pages"]:
            centers.extend(p.get("centers", []))
    elif "centers" in layout:
        centers = layout["centers"]

    assert centers, "Aucun centre trouvé dans le layout."

    deviations = []
    for c in centers[:10]:
        cx, cy = c["cx"], c["cy"]
        new_cx, new_cy, bbox = find_box_qcm(aligned, cx, cy, roi_size=60)
        dx = abs(new_cx - cx)
        dy = abs(new_cy - cy)
        deviations.append(np.hypot(dx, dy))

    mean_dev = np.mean(deviations)
    assert mean_dev < 10, f"Alignement trop imprécis ({mean_dev:.1f}px d’erreur moyenne)"

    template = layout["template"]
    gray = template["gray_bar"]
    num = template["bottom_number"]

    x_gray_layout, y_gray_layout, w_gray_layout, h_gray_layout = gray["x"], gray["y"], gray["w"], gray["h"]
    x_num_layout, y_num_layout, w_num_layout, h_num_layout = num["x"], num["y"], num["w"], num["h"]
    
    x_gray_img, y_gray_img, w_gray_img, h_gray_img = cv2.boundingRect(
        detect_gray_bar(cropped).astype(np.int32)
    )
    x_num_img, y_num_img, w_num_img, h_num_img = cv2.boundingRect(
        detect_bottom_number(cropped).astype(np.int32)
    )

    x_gray_img += crop_margin
    x_num_img += crop_margin

    tol = 25

    assert abs(x_gray_img - x_gray_layout) <= tol, f"x barre grise : {x_gray_img} vs {x_gray_layout}"
    assert abs(y_gray_img - y_gray_layout) <= tol, f"y barre grise : {y_gray_img} vs {y_gray_layout}"
    assert abs(w_gray_img - w_gray_layout) <= tol, f"w barre grise : {w_gray_img} vs {w_gray_layout}"
    assert abs(h_gray_img - h_gray_layout) <= tol, f"h barre grise : {h_gray_img} vs {h_gray_layout}"

    assert abs(x_num_img - x_num_layout) <= tol, f"x numéro bas : {x_num_img} vs {x_num_layout}"
    assert abs(y_num_img - y_num_layout) <= tol, f"y numéro bas : {y_num_img} vs {y_num_layout}"
    assert abs(w_num_img - w_num_layout) <= tol, f"w numéro bas : {w_num_img} vs {w_num_layout}"
    assert abs(h_num_img - h_num_layout) <= tol, f"h numéro bas : {h_num_img} vs {h_num_layout}"


def test_scale_align_scan_to_template_missing_file():
    with pytest.raises(FileNotFoundError):
        scale_align_scan_to_template("inexistant.jpg", "layout.json")

def test_scale_align_scan_to_template_affine_m_none(monkeypatch, tmp_path):
    img_path = tmp_path / "fake.jpg"
    layout_path = tmp_path / "layout.json"
    img = np.full((1000, 2000, 3), 255, np.uint8)

    cv2.rectangle(img, (100, 80), (1900, 120), (100, 100, 100), -1)
    cv2.putText(img, "12345", (150, 950), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)

    cv2.imwrite(str(img_path), img)

    layout = {
        "template": {
            "size": {"width": 2000, "height": 1000},
            "gray_bar": {"x": 100, "y": 80, "w": 1800, "h": 40},
            "bottom_number": {"x": 150, "y": 950, "w": 200, "h": 50}
        }
    }

    with open(layout_path, "w") as f:
        json.dump(layout, f)

    monkeypatch.setattr(cv2, "estimateAffinePartial2D", lambda *a, **kw: (None, None))
    monkeypatch.setattr(cv2, "estimateAffine2D", lambda *a, **kw: (None, None))

    out_path = tmp_path / "aligned_fallback.jpg"
    result = scale_align_scan_to_template(str(img_path), str(layout_path), str(out_path))

    assert Path(result).exists(), "Le fallback getAffineTransform n’a pas produit de fichier."
    aligned = cv2.imdecode(np.fromfile(result, np.uint8), cv2.IMREAD_UNCHANGED)
    assert aligned is not None and aligned.shape[:2] == (1000, 2000)

def test_scale_align_scan_to_template_no_template_no_pages(tmp_path):
    img = np.full((50, 50, 3), 255, np.uint8)
    scan_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(scan_path), img)

    layout_path = tmp_path / "layout_no_template_pages.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump({"foo": 42}, f)

    with pytest.raises(KeyError):
        scale_align_scan_to_template(str(scan_path), str(layout_path))


def test_scale_align_scan_to_template_scan_none(tmp_path, monkeypatch):
    scan_path = tmp_path / "broken.jpg"
    scan_path.write_bytes(b"not an image at all")

    layout_path = tmp_path / "layout_template.json"
    layout = {
        "template": {
            "size": {"width": 100, "height": 50},
            "gray_bar": {"x": 10, "y": 10, "w": 50, "h": 10},
            "bottom_number": {"x": 10, "y": 30, "w": 50, "h": 10},
        }
    }
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    monkeypatch.setattr(cv2, "imdecode", lambda *a, **kw: None)

    with pytest.raises(FileNotFoundError):
        scale_align_scan_to_template(str(scan_path), str(layout_path))

def test_scale_align_scan_to_template_default_out_path(tmp_image, layout_json):
    result = scale_align_scan_to_template(str(tmp_image), str(layout_json))
    expected = tmp_image.with_name(tmp_image.stem + "_aligned.jpg")

    assert Path(result) == expected
    assert expected.exists()


def test_missing_template_section(tmp_path):
    bad_json = tmp_path / "bad_layout.json"
    with open(bad_json, "w") as f:
        json.dump({"pages": []}, f)
    fake_img = np.full((100,100,3), 255, np.uint8)
    fake_path = tmp_path / "fake.jpg"
    cv2.imwrite(str(fake_path), fake_img)
    with pytest.raises((KeyError, IndexError)):
        scale_align_scan_to_template(str(fake_path), str(bad_json))

def test_debug_draw_mark(tmp_image, tmp_path):
    debug_draw_mark(str(tmp_image), str(tmp_path))
    assert (Path(tmp_path) / "debug_bar_and_number.jpg").exists()
