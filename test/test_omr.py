import json
import pytest
from pathlib import Path
import numpy as np
import cv2
from code_omr.omr import reading_qcm, interpretation, extract_questions


def test_reading_qcm_detects_filled_boxes(tmp_path):
    img = np.ones((200, 200), dtype=np.uint8) * 255

    cv2.rectangle(img, (10, 10), (50, 50), 0, -1)
    cv2.rectangle(img, (110, 10), (150, 50), 0, 2)

    jpg_path = tmp_path / "qcm.jpg"
    cv2.imwrite(str(jpg_path), img)

    layout = {
        "image": str(jpg_path),
        "centers": [
            {"id": "Q1_A", "cx": 30,  "cy": 30,  "type": "omr_center"},
            {"id": "Q1_B", "cx": 80,  "cy": 30,  "type": "omr_center"},
            {"id": "Q1_C", "cx": 130, "cy": 30,  "type": "omr_center"},
        ],
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump(layout, f)

    results = reading_qcm(str(jpg_path), str(layout_path))

    assert "Q1_A" in results and "Q1_B" in results and "Q1_C" in results
    assert results["Q1_A"] > results["Q1_B"]
    assert results["Q1_A"] > results["Q1_C"]
    assert 0 <= results["Q1_A"] <= 1


def test_reading_qcm_file_not_found(tmp_path):
    jpg_path = tmp_path / "non_existant.jpg"
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump({"bboxes": []}, f)

    with pytest.raises(FileNotFoundError):
        reading_qcm(str(jpg_path), str(layout_path))

"""def make_layout_file(tmp_path, questions):
    bboxes = []
    for q in questions:
        for opt in "ABCD":
            bboxes.append({"id": f"{q}_{opt}", "x": 0, "y": 0, "w": 10, "h": 10, "type": "omr"})
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump({"bboxes": bboxes}, f)
    return layout_path"""

def test_extract_questions(tmp_path, make_layout_file):
    layout_path = make_layout_file(["Q1", "Q2", "Q3"])
    questions = extract_questions(layout_path)
    assert questions == ["Q1", "Q2", "Q3"]


def test_interpretation_selects_max(tmp_path, make_layout_file):
    results = {
        "Q1_A": 0.1, "Q1_B": 0.9, "Q1_C": 0.2, "Q1_D": 0.3,
        "Q2_A": 0.8, "Q2_B": 0.2, "Q2_C": 0.1, "Q2_D": 0.4,
        "Q3_A": 0.3, "Q3_B": 0.4, "Q3_C": 0.5, "Q3_D": 0.6,
    }
    layout_path = make_layout_file(["Q1", "Q2", "Q3"])

    choices = interpretation(results, str(layout_path), min_abs=0.5)

    assert choices["Q1"] == "B"
    assert choices["Q2"] == "A"
    assert choices["Q3"] == "D"


def test_interpretation_below_threshold(tmp_path, make_layout_file):
    results = {
        "Q1_A": 0.1, "Q1_B": 0.2, "Q1_C": 0.3, "Q1_D": 0.4,
        "Q2_A": 0.1, "Q2_B": 0.1, "Q2_C": 0.1, "Q2_D": 0.1,
        "Q3_A": 0.1, "Q3_B": 0.1, "Q3_C": 0.1, "Q3_D": 0.1,
    }
    layout_path = make_layout_file(["Q1", "Q2", "Q3"])

    choices = interpretation(results, str(layout_path), min_abs=0.5)

    assert choices["Q1"] == "non défini"
    assert choices["Q2"] == "non défini"
    assert choices["Q3"] == "non défini"
