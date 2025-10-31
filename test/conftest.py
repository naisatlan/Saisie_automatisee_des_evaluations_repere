import json
import pytest

@pytest.fixture
def make_layout_file(tmp_path):
    def _make_layout_file(questions):
        bboxes = []
        for q in questions:
            for opt in "ABCD":
                bboxes.append({
                    "id": f"{q}_{opt}", "x": 0, "y": 0, "w": 10, "h": 10, "type": "omr"
                })
        layout_path = tmp_path / "layout.json"
        with open(layout_path, "w") as f:
            json.dump({"bboxes": bboxes}, f)
        return layout_path
    return _make_layout_file