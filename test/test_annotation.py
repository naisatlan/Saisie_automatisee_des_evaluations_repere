import pytest
import json
import numpy as np
import cv2
from PIL import Image
from code_omr.annotation import find_box_center, annotate, annotate_template_meta, build_layout

def test_find_box_center_with_and_without_contours():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (80, 80), (120, 120), (0, 0, 0), -1)
    cx, cy = find_box_center(img, 100, 100)
    assert isinstance(cx, int)
    assert isinstance(cy, int)
    assert 80 <= cx <= 120 and 80 <= cy <= 120

    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cx2, cy2 = find_box_center(img, 50, 50)
    assert (cx2, cy2) == (50, 50)

def test_find_box_center_zero_moment(monkeypatch):
    img = np.ones((20, 20, 3), dtype=np.uint8) * 255
    img[10, 10] = (0, 0, 0)

    monkeypatch.setattr("cv2.moments", lambda contour: {"m00": 0})

    cx, cy = find_box_center(img, 10, 10)
    assert (cx, cy) == (10, 10)


def test_annotate_creates_centers_and_image(tmp_path, monkeypatch):
    img = Image.new("RGB", (200, 200), color="white")
    jpg_path = tmp_path / "test.jpg"
    img.save(jpg_path)

    monkeypatch.setattr("matplotlib.pyplot.ginput", lambda n, timeout=0: [(50, 50), (100, 50), (150, 50), (50, 100)])

    result = annotate(str(jpg_path))
    out_jpg = tmp_path / "test_centers.jpg"

    assert out_jpg.exists()
    assert "centers" in result and len(result["centers"]) == 4
    assert result["centers"][0]["id"] == "Q1_A"


def test_annotate_template_meta_basic(monkeypatch, tmp_path):
    img = np.ones((100, 200, 3), dtype=np.uint8) * 255
    jpg_path = tmp_path / "model.jpg"
    cv2.imwrite(str(jpg_path), img)

    quad = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    monkeypatch.setattr("code_omr.annotation.detect_gray_bar", lambda _: quad)
    monkeypatch.setattr("code_omr.annotation.detect_bottom_number", lambda _: quad)

    meta = annotate_template_meta(str(jpg_path))

    assert "template" in meta
    assert "gray_bar" in meta["template"]
    assert meta["template"]["size"]["width"] == 200


def test_annotate_template_meta_file_not_found():
    with pytest.raises(FileNotFoundError):
        annotate_template_meta("fichier_inexistant.jpg")


def test_build_layout_creates_json(monkeypatch, tmp_path):
    pdf_path = tmp_path / "fake.pdf"
    layout_path = tmp_path / "layout.json"
    jpg_dir = tmp_path / "jpgs"

    pages = [str(tmp_path / "page1.jpg"), str(tmp_path / "page2.jpg")]
    monkeypatch.setattr("code_omr.annotation.import_pdf_pages", lambda pdf, out: pages)
    monkeypatch.setattr("code_omr.annotation.annotate", lambda f: {"image": f, "centers": []})
    monkeypatch.setattr("code_omr.annotation.annotate_template_meta", lambda f: {"template": {}})

    layout = build_layout(str(pdf_path), str(jpg_dir), str(layout_path))

    assert layout_path.exists()
    assert "pages" in layout and len(layout["pages"]) == 2
