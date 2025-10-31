import json
from PIL import Image
from code_omr.annotation import annotate
import matplotlib.pyplot as plt

"""
def test_annotate_creates_json(tmp_path, monkeypatch):
    jpg_path = tmp_path / "dummy.jpg"
    layout_path = tmp_path / "layout.json"

    img = Image.new("RGB", (500, 500), color="white")
    img.save(jpg_path)

    fake_clicks = [(100, 100), (150, 100), (200, 100), (250, 100),
                   (100, 150), (150, 150), (200, 150), (250, 150)]

    monkeypatch.setattr(plt, "ginput", lambda n=-1, timeout=0: fake_clicks)
    annotate(str(jpg_path), str(layout_path))

    assert layout_path.exists()

    with open(layout_path) as f:
        data = json.load(f)

    assert data["image"] == str(jpg_path)
    assert "centers" in data
    assert len(data["centers"]) == 8
    assert data["centers"][0]["id"] == "Q1_A"
    assert data["centers"][4]["id"] == "Q2_A"
    assert all("cx" in z and "cy" in z for z in data["centers"])

    
ANNOTATE NE CREE PLUS DE FICHIER JSON    
"""