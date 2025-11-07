import json
import pytest
import numpy as np
import cv2
from code_omr.omr import reading_qcm, interpretation, extract_questions, _load_layout, find_box_center

def test__load_layout_accepts_dict(tmp_path):
    data = {"centers": [{"id": "Q1_A"}]}
    assert _load_layout(data) == data


def test__load_layout_invalid_type_raises():
    with pytest.raises(TypeError):
        _load_layout(12345)


def test_find_box_center_with_contour(tmp_path):
    img = np.ones((200,200,3), dtype=np.uint8) * 255
    cv2.rectangle(img, (90,90), (110,110), (0,0,0), -1)
    cx, cy, bbox = find_box_center(img, 100, 100)
    assert isinstance(cx, int)
    assert isinstance(cy, int)
    assert bbox is not None

def test_find_box_center_no_contour(tmp_path):
    img = np.ones((200,200,3), dtype=np.uint8) * 255
    cx, cy, bbox = find_box_center(img, 100, 100)
    assert bbox is None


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


def test_reading_qcm_with_pages(tmp_path):
    img = np.ones((100,100,3), dtype=np.uint8)*255
    cv2.rectangle(img, (10,10), (30,30), (0,0,0), -1)
    jpg_path = tmp_path / "doc_page1.jpg"
    cv2.imwrite(str(jpg_path), img)

    layout = {
        "pages": [
            {"centers": [{"id": "Q1_A", "cx": 20, "cy": 20, "type": "omr_center"}]}
        ]
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump(layout, f)

    results = reading_qcm(str(jpg_path), str(layout_path))
    assert "Q1_A" in results


def test_reading_qcm_file_not_found(tmp_path):
    jpg_path = tmp_path / "non_existant.jpg"
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump({"bboxes": []}, f)

    with pytest.raises(FileNotFoundError):
        reading_qcm(str(jpg_path), str(layout_path))


def test_reading_qcm_page_index_valueerror(tmp_path):
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    jpg_path = tmp_path / "test_pageX.jpg"
    cv2.imwrite(str(jpg_path), img)

    layout = {
        "pages": [
            {"centers": [{"id": "Q1_A", "cx": 20, "cy": 20, "type": "omr_center"}]}
        ]
    }
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump(layout, f)

    results = reading_qcm(str(jpg_path), str(layout_path))
    assert "Q1_A" in results


def test_extract_questions_multipage_and_duplicates(tmp_path):
    layout = {
        "pages": [
            {"centers": [{"id": "Q1_A"}, {"id": "Q2_A"}]},
            {"bboxes": [{"id": "Q2_B"}, {"id": "Q3_A"}]}
        ]
    }
    layout_path = tmp_path / "layout.json"
    import json
    with open(layout_path, "w") as f:
        json.dump(layout, f)
    qs = extract_questions(layout_path)
    assert qs == ["Q1", "Q2", "Q3"]

def test_reading_qcm_invalid_layout(tmp_path):
    img = np.ones((100,100,3), dtype=np.uint8)*255
    jpg_path = tmp_path / "test.jpg"
    cv2.imwrite(str(jpg_path), img)
    layout_path = tmp_path / "layout.json"
    with open(layout_path, "w") as f:
        json.dump({"invalid": []}, f)
    with pytest.raises(KeyError):
        reading_qcm(str(jpg_path), str(layout_path))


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


def test_interpretation_handles_nan(tmp_path, make_layout_file):
    results = {"Q1_A": np.nan, "Q1_B": "abc", "Q1_C": 0.5, "Q1_D": 0.1}
    layout = make_layout_file(["Q1"])
    out = interpretation(results, str(layout))
    assert "Q1" in out


def test_interpretation_no_opts(tmp_path, make_layout_file):
    from code_omr.omr import interpretation
    layout = make_layout_file(["Q1"])
    results = {}
    choices = interpretation(results, str(layout))
    assert choices["Q1"] == "non défini"

