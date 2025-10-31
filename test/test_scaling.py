import json
import numpy as np
import cv2
import pytest
from pathlib import Path

from code_omr.scaling import _order_quad_tl_tr_br_bl, detect_bottom_number, detect_gray_bar, scale_align_scan_to_template, debug_draw_mark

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
    """Teste que la barre grise est détectée sur l’image synthétique."""
    #img = cv2.imread(str('copie_eleve1_page5.jpg'))
    img = cv2.imdecode(np.fromfile(tmp_image, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None
    quad = detect_gray_bar(img)
    assert quad.shape == (4, 2)
    assert quad[:, 1].mean() < 0.2 * img.shape[0]


def test_detect_bottom_number(tmp_image):
    """Teste la détection du numéro en bas à gauche."""
    #img = cv2.imread(str(tmp_image))
    img = cv2.imdecode(np.fromfile(tmp_image, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None
    quad = detect_bottom_number(img)
    assert quad.shape == (4, 2)
    assert quad[:, 1].mean() > 0.85 * img.shape[0]


def test_scale_align_scan_to_template(tmp_image, layout_json):
    """Teste l’alignement complet avec layout JSON."""
    out_path = scale_align_scan_to_template(str(tmp_image), str(layout_json))
    assert Path(out_path).exists()
    #aligned = cv2.imread(out_path)
    aligned = cv2.imdecode(np.fromfile(out_path, np.uint8), cv2.IMREAD_UNCHANGED)
    with open(layout_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    Ht = data["template"]["size"]["height"]
    Wt = data["template"]["size"]["width"]
    assert aligned.shape[:2] == (Ht, Wt)



def test_missing_file_raisaes():
    """Teste la levée d’erreur si le fichier image est introuvable."""
    with pytest.raises(FileNotFoundError):
        scale_align_scan_to_template("inexistant.jpg", "layout.json")


def test_missing_template_section(tmp_path):
    """Teste la levée d’erreur si le layout JSON est invalide."""
    bad_json = tmp_path / "bad_layout.json"
    with open(bad_json, "w") as f:
        json.dump({"pages": []}, f)
    fake_img = np.full((100,100,3), 255, np.uint8)
    fake_path = tmp_path / "fake.jpg"
    cv2.imwrite(str(fake_path), fake_img)
    with pytest.raises((KeyError, IndexError)):
        scale_align_scan_to_template(str(fake_path), str(bad_json))

def test_debug_draw_mark(tmp_image):
    debug_draw_mark(str(tmp_image))
    assert Path("debug_bar_and_number.jpg").exists()
