import json
import cv2
import numpy as np
import pytest
from src.ocr import read_boxes_with_ocr, PADDLE_AVAILABLE, ocr_engine
import src.ocr as ocr_mod


class FakeOCREngine:
    def __init__(self, text="HELLO"):
        self.text = text

    def ocr(self, img_path, det=False, cls=False):
        return [[[self.text, 0.99]]]


class FakeOCREngineEmpty:
    def ocr(self, img_path, det=False, cls=False):
        return []


def test_read_boxes_with_ocr_paddle_not_available(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", False, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", None, raising=False)

    img_path = tmp_path / "img.jpg"
    img = np.full((100, 100, 3), 255, np.uint8)
    cv2.imwrite(str(img_path), img)

    layout = {"boxes": [{"id": "B1", "x": 10, "y": 10, "w": 30, "h": 20}]}

    with pytest.raises(RuntimeError, match="PaddleOCR non initialisé"):
        read_boxes_with_ocr(str(img_path), layout)


def test_read_boxes_with_ocr_file_not_found(monkeypatch, tmp_path):   
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(), raising=False)

    img_path = tmp_path / "does_not_exist.jpg"
    layout = {"boxes": [{"id": "B1", "x": 0, "y": 0, "w": 10, "h": 10}]}

    with pytest.raises(FileNotFoundError):
        read_boxes_with_ocr(str(img_path), layout)


def test_read_boxes_with_ocr_imdecode_none(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(), raising=False)

    img_path = tmp_path / "corrupted.jpg"
    img_path.write_bytes(b"not an image")

    def fake_imdecode(*args, **kwargs):
        return None

    monkeypatch.setattr(ocr_mod.cv2, "imdecode", fake_imdecode, raising=False)

    with pytest.raises(FileNotFoundError, match="Impossible d'ouvrir"):
        read_boxes_with_ocr(str(img_path), {"boxes": []})


def test_read_boxes_with_ocr(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(text="12345%B"), raising=False)

    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.putText(img, "BJR", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    img_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {
        "boxes": [
            {"id": "B1", "x": 10, "y": 20, "w": 100, "h": 60},
        ]
    }

    results = read_boxes_with_ocr(str(img_path), layout)

    assert "B1" in results
    assert results["B1"] == "1234588"


def test_read_boxes_with_ocr_pages_auto_index(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(text="PAGE2"), raising=False)

    img = np.full((200, 200, 3), 255, np.uint8)
    img_path = tmp_path / "doc_page2.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {
        "pages": [
            {"boxes": [{"id": "B1", "x": 0, "y": 0, "w": 50, "h": 50}]},
            {"boxes": [{"id": "B2", "x": 20, "y": 20, "w": 60, "h": 40}]},
        ]
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    results = read_boxes_with_ocr(str(img_path), str(layout_path))

    assert set(results.keys()) == {"B2"}
    assert results["B2"] == "PAGE2"


def test_read_boxes_with_ocr_pages_page_suffix_valueerror(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(text="65746986"), raising=False)

    img = np.full((200, 200, 3), 255, np.uint8)
    img_path = tmp_path / "doc_pageX.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {
        "pages": [
            {"boxes": [{"id": "B1", "x": 10, "y": 10, "w": 50, "h": 30}]},
            {"boxes": [{"id": "B2", "x": 20, "y": 20, "w": 60, "h": 40}]},
        ]
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    results = read_boxes_with_ocr(str(img_path), str(layout_path))

    assert set(results.keys()) == {"B1"}
    assert results["B1"] == "65746986"


def test_read_boxes_with_ocr_invalid_layout(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(), raising=False)

    img = np.full((100, 100, 3), 255, np.uint8)
    img_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {"foo": []}

    with pytest.raises(KeyError, match="Layout invalide"):
        read_boxes_with_ocr(str(img_path), layout)


def test_read_boxes_with_ocr_empty_roi(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngine(text="SHOULD_NOT_BE_USED"), raising=False)

    img_path = tmp_path / "empty.jpg"
    img_path.write_bytes(b"dummy")

    def fake_imdecode(*args, **kwargs):
        return np.zeros((0, 0, 3), dtype=np.uint8)

    monkeypatch.setattr(ocr_mod.cv2, "imdecode", fake_imdecode, raising=False)
    layout = {"boxes": [{"id": "B_EMPTY", "x": 10, "y": 10, "w": 50, "h": 30}]}
    results = read_boxes_with_ocr(str(img_path), layout)

    assert results["B_EMPTY"] == ""


def test_read_boxes_with_ocr_empty_ocr_result(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_mod, "PADDLE_AVAILABLE", True, raising=False)
    monkeypatch.setattr(ocr_mod, "ocr_engine", FakeOCREngineEmpty(), raising=False)

    img = np.full((100, 200, 3), 255, np.uint8)
    img_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {"boxes": [{"id": "B1", "x": 10, "y": 10, "w": 80, "h": 40}]}

    results = read_boxes_with_ocr(str(img_path), layout)
    assert results["B1"] == ""


@pytest.mark.skipif(not PADDLE_AVAILABLE or ocr_engine is None, reason="PaddleOCR non disponible")
def test_read_boxes_with_ocr_real_paddleocr(tmp_path):
    img = np.full((200, 600, 3), 255, np.uint8)
    cv2.putText(
        img, "TEST", (50, 120),
        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 5
    )
    img_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {
        "boxes": [
            {"id": "B1", "x": 20, "y": 40, "w": 300, "h": 120},
        ]
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    results = read_boxes_with_ocr(str(img_path), str(layout_path))

    assert "B1" in results
    text = results["B1"]
    assert isinstance(text, str)
    assert text.strip() != ""



@pytest.mark.skipif(not PADDLE_AVAILABLE or ocr_engine is None, reason="PaddleOCR non disponible")
def test_read_boxes_with_ocr_real_paddleocr_pages(tmp_path):
    img = np.full((200, 600, 3), 255, np.uint8)
    cv2.putText(
        img, "PAGE2", (50, 120),
        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 5
    )
    img_path = tmp_path / "doc_page2.jpg"
    cv2.imwrite(str(img_path), img)

    layout = {
        "pages": [
            {"boxes": [{"id": "B1", "x": 10, "y": 10, "w": 200, "h": 100}]},
            {"boxes": [{"id": "B2", "x": 20, "y": 40, "w": 300, "h": 120}]},
        ]
    }
    layout_path = tmp_path / "layout_pages.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    results = read_boxes_with_ocr(str(img_path), str(layout_path))

    assert set(results.keys()) == {"B2"}
    assert results["B2"].strip() != ""
