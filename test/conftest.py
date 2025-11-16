import json
import pytest

@pytest.fixture
def make_layout_file(tmp_path):
    def _make_layout_file(spec):
        layout_path = tmp_path / "layout.json"
        if spec and isinstance(spec[0], str):
            centers = []
            for q in spec:
                for o in "ABCD":
                    centers.append({"id": f"{q}_{o}"})
            with open(layout_path, "w", encoding="utf-8") as f:
                json.dump({"centers": centers}, f)
            return layout_path

        pages = []
        for page in spec:
            centers = [{"id": cid} for cid in page.get("centers", [])]
            boxes = [{"id": bid} for bid in page.get("boxes", [])]
            pages.append({"centers": centers, "boxes": boxes})

        with open(layout_path, "w", encoding="utf-8") as f:
            json.dump({"pages": pages}, f)
        return layout_path

    return _make_layout_file