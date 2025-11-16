import csv
import json
import cv2
import numpy as np
import pytest
from src.import_export import export_csv
from src.omr import reading_qcm, interpretation
from src.ocr import read_boxes_with_ocr, PADDLE_AVAILABLE


def test_e2e_omr_to_csv(tmp_path, monkeypatch):
    img = np.ones((200, 200), dtype=np.uint8) * 255

    cv2.rectangle(img, (20, 20), (60, 60), 0, -1)
    cv2.rectangle(img, (120, 20), (160, 60), 180, -1)

    copie_path = tmp_path / "eleve1_page1.jpg"
    cv2.imwrite(str(copie_path), img)

    layout = {
        "pages": [
            {
                "centers": [
                    {"id": "Q1_A", "cx": 40, "cy": 40, "type": "omr_center"},
                    {"id": "Q1_B", "cx": 140, "cy": 40, "type": "omr_center"},
                ]
            }
        ]
    }
    layout_path = tmp_path / "layout_omr.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    def fake_find_box_qcm(img_cv, x, y, roi_size=120):
        bx = int(x - 20)
        by = int(y - 20)
        bw = 40
        bh = 40
        return int(x), int(y), (bx, by, bw, bh)

    monkeypatch.setattr("src.omr.find_box_qcm", fake_find_box_qcm)
    answers = reading_qcm(str(copie_path), str(layout_path), margin=5, page_index=0)
    choices = interpretation(answers, str(layout_path), min_abs=0.1, gap=0.0)

    omr_results = [{"fichier": copie_path.name,**choices}]
    ocr_results = []

    out_csv = tmp_path / "resultats_e2e_omr.csv"
    export_csv(ocr_results, omr_results, str(layout_path), str(out_csv))

    assert out_csv.exists(), "Le CSV OMR n'a pas été créé."

    with open(out_csv, newline="", encoding="utf-8") as f:
        lines = list(csv.reader(f))

    assert lines[0] == ["eleve_id", "P1_Q1"]
    assert lines[1][0] == "eleve1"
    assert lines[1][1] == "A"


@pytest.mark.skipif(not PADDLE_AVAILABLE, reason="PaddleOCR non disponible")
def test_e2e_ocr_and_omr_to_csv(tmp_path, monkeypatch):
    img = np.ones((300, 500, 3), dtype=np.uint8) * 255

    cv2.putText(
        img, "NOTE42", (50, 250),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3
    )

    cv2.rectangle(img, (50, 50), (100, 100), 0, -1)
    cv2.rectangle(img, (150, 50), (200, 100), 180, -1)

    jpg_path = tmp_path / "eleve42_page1.jpg"
    cv2.imwrite(str(jpg_path), img)

    layout = {
        "pages": [
            {
                "boxes": [
                    {"id": "B1", "x": 40, "y": 200, "w": 250, "h": 80}
                ],
                "centers": [
                    {"id": "Q1_A", "cx": 75, "cy": 75, "type": "omr_center"},
                    {"id": "Q1_B", "cx": 175, "cy": 75, "type": "omr_center"},
                ]
            }
        ]
    }
    layout_path = tmp_path / "layout_ocr_omr.json"
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f)

    def fake_find_box_qcm(img_cv, x, y, roi_size=120):
        bx = int(x - 25)
        by = int(y - 25)
        bw = 50
        bh = 50
        return int(x), int(y), (bx, by, bw, bh)

    monkeypatch.setattr("src.omr.find_box_qcm", fake_find_box_qcm)

    ocr_values = read_boxes_with_ocr(str(jpg_path), str(layout_path), margin=5, page_index=0)

    ocr_results = [{"fichier": jpg_path.name,**ocr_values}]

    answers = reading_qcm(str(jpg_path), str(layout_path), margin=5, page_index=0)
    choices = interpretation(answers, str(layout_path), min_abs=0.1, gap=0.0)

    omr_results = [{
        "fichier": jpg_path.name,
        **choices
    }]

    out_csv = tmp_path / "resultats_e2e_ocr_omr.csv"
    export_csv(ocr_results, omr_results, str(layout_path), str(out_csv))

    assert out_csv.exists(), "Le CSV OCR+OMR n'a pas été créé."

    with open(out_csv, newline="", encoding="utf-8") as f:
        lines = list(csv.reader(f))

    assert lines[0] == ["eleve_id", "P1_Q1", "P1_B1"]
    assert lines[1][0] == "eleve42"
    assert lines[1][1] == "A"
    assert lines[1][2] != ""
