import matplotlib
matplotlib.use("Agg")
import pytest
import json
import numpy as np
import cv2
from types import SimpleNamespace
from src.annotation import annotate_template_meta, AnnotatorGUI


@pytest.fixture
def simple_gui(monkeypatch, tmp_path):
    img = np.ones((100, 150, 3), dtype=np.uint8) * 255
    jpg_path = tmp_path / "page1.jpg"
    cv2.imwrite(str(jpg_path), img)

    def fake_import_pdf_pages(pdf_file, jpg_dir):
        return [str(jpg_path)]

    monkeypatch.setattr("src.annotation.import_pdf_pages", fake_import_pdf_pages)
    monkeypatch.setattr("src.annotation.plt.show", lambda *a, **k: None)
    monkeypatch.setattr("src.annotation.plt.close", lambda *a, **k: None)

    layout_path = tmp_path / "layout.json"
    gui = AnnotatorGUI("fake.pdf", str(tmp_path / "jpgs"), str(layout_path))
    return gui, layout_path


def test_annotate_template_meta(monkeypatch, tmp_path):
    img = np.ones((100, 200, 3), dtype=np.uint8) * 255
    jpg_path = tmp_path / "model.jpg"
    cv2.imwrite(str(jpg_path), img)

    quad = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    monkeypatch.setattr("src.annotation.detect_gray_bar", lambda _: quad)
    monkeypatch.setattr("src.annotation.detect_bottom_number", lambda _: quad)

    meta = annotate_template_meta(str(jpg_path))

    assert "template" in meta
    assert "gray_bar" in meta["template"]
    assert "bottom_number" in meta["template"]
    assert meta["template"]["size"]["width"] == 200
    assert meta["template"]["size"]["height"] == 100


def test_annotate_template_meta_file_not_found():
    with pytest.raises(FileNotFoundError):
        annotate_template_meta("fichier_inexistant.jpg")


def test_annotatorgui_next_page_text_layout(simple_gui, monkeypatch):
    gui, layout_path = simple_gui
    monkeypatch.setattr(
        "src.annotation.annotate_template_meta",
        lambda f: {"template": {"size": {"width": 150, "height": 100}}}
    )

    gui.mode = "text"
    gui.annotations = [
        {"id": "Box_1", "x": 10, "y": 20, "w": 30, "h": 40, "type": "numeric_box"}
    ]

    gui.next_page(None)

    assert layout_path.exists()
    with open(layout_path, "r", encoding="utf-8") as f:
        layout = json.load(f)

    assert "pages" in layout
    assert len(layout["pages"]) == 1

    page = layout["pages"][0]
    assert page["index"] == 1
    assert "template" in page
    assert "boxes" in page
    assert "centers" not in page
    assert len(page["boxes"]) == 1
    assert page["boxes"][0]["id"] == "Box_1"


def test_annotatorgui_next_page_qcm_layout(simple_gui, monkeypatch):
    gui, layout_path = simple_gui

    monkeypatch.setattr(
        "src.annotation.annotate_template_meta",
        lambda f: {"template": {"size": {"width": 150, "height": 100}}}
    )

    gui.mode = "qcm"
    gui.annotations = [
        {"id": "Q1_A", "cx": 50, "cy": 60, "type": "omr_center"}
    ]

    gui.next_page(None)

    assert layout_path.exists()
    with open(layout_path, "r", encoding="utf-8") as f:
        layout = json.load(f)

    assert "pages" in layout
    assert len(layout["pages"]) == 1

    page = layout["pages"][0]
    assert "centers" in page
    assert "boxes" not in page
    assert len(page["centers"]) == 1
    assert page["centers"][0]["id"] == "Q1_A"


def test_annotatorgui_next_page_else_branch_calls_show_page(monkeypatch, simple_gui, tmp_path):
    gui, layout_path = simple_gui
    img2 = np.ones((100, 150, 3), dtype=np.uint8) * 200
    jpg2 = tmp_path / "page2.jpg"
    cv2.imwrite(str(jpg2), img2)
    gui.pages.append(str(jpg2))

    monkeypatch.setattr(
        "src.annotation.annotate_template_meta",
        lambda f: {"template": {"size": {"width": 150, "height": 100}}}
    )

    called = {"show_page": False}

    def fake_show_page(self):
        called["show_page"] = True

    monkeypatch.setattr(AnnotatorGUI, "show_page", fake_show_page)

    assert gui.current_page == 0
    assert len(gui.pages) == 2

    gui.mode = "text"
    gui.annotations = []

    gui.next_page(None)

    assert gui.current_page == 1
    assert called["show_page"] is True
    assert not layout_path.exists()


def test_annotatorgui_set_mode_text_and_qcm(simple_gui):
    gui, _ = simple_gui

    gui.set_mode_text()
    assert gui.mode == "text"
    assert gui.selector is not None
    assert gui.cid_click is None

    gui.set_mode_qcm()
    assert gui.mode == "qcm"
    assert gui.selector is None
    assert gui.cid_click is not None


def test_annotatorgui_on_key_triggers_next_page(monkeypatch, simple_gui):
    gui, _ = simple_gui

    called = {"ok": False}

    def fake_next_page(evt):
        called["ok"] = True

    monkeypatch.setattr(gui, "next_page", fake_next_page)

    event = SimpleNamespace(key="enter")
    gui.on_key(event)

    assert called["ok"] is True

    called["ok"] = False
    event2 = SimpleNamespace(key="a")
    gui.on_key(event2)
    assert called["ok"] is False


def test_annotatorgui_on_scroll_changes_limits(simple_gui):
    gui, _ = simple_gui

    old_xlim = gui.ax.get_xlim()
    old_ylim = gui.ax.get_ylim()

    event = SimpleNamespace(
        inaxes=gui.ax,
        xdata=(old_xlim[0] + old_xlim[1]) / 2,
        ydata=(old_ylim[0] + old_ylim[1]) / 2,
        button="up",
    )

    gui.on_scroll(event)

    xlim = gui.ax.get_xlim()
    ylim = gui.ax.get_ylim()

    assert xlim != old_xlim or ylim != old_ylim

    event = SimpleNamespace(
        inaxes=gui.ax,
        xdata=(xlim[0] + xlim[1]) / 2,
        ydata=(ylim[0] + ylim[1]) / 2,
        button="down",
    )

    gui.on_scroll(event)

    new_xlim = gui.ax.get_xlim()
    new_ylim = gui.ax.get_ylim()

    assert new_xlim != xlim or new_ylim != ylim

def test_on_scroll_ignores_invalid_button(simple_gui):
    gui, _ = simple_gui

    old_xlim = gui.ax.get_xlim()
    old_ylim = gui.ax.get_ylim()

    event = SimpleNamespace(
        inaxes=gui.ax,
        xdata=(old_xlim[0] + old_xlim[1]) / 2,
        ydata=(old_ylim[0] + old_ylim[1]) / 2,
        button="middle",
    )

    gui.on_scroll(event)

    new_xlim = gui.ax.get_xlim()
    new_ylim = gui.ax.get_ylim()

    assert new_xlim == old_xlim
    assert new_ylim == old_ylim


def test_on_select_text_adds_annotation(monkeypatch, simple_gui):
    gui, _ = simple_gui

    monkeypatch.setattr(
        "src.annotation.find_box_text",
        lambda img, x, y, w, h: (10, 20, 30, 40)
    )

    gui.set_mode_text()

    eclick = SimpleNamespace(xdata=50, ydata=60)
    erelease = SimpleNamespace(xdata=80, ydata=90)

    n_before = len(gui.ax.patches)

    gui.on_select_text(eclick, erelease)

    assert len(gui.annotations) == 1
    ann = gui.annotations[0]
    assert ann["type"] == "numeric_box"
    assert ann["x"] == 10
    assert ann["y"] == 20
    assert ann["w"] == 30
    assert ann["h"] == 40

    n_after = len(gui.ax.patches)
    assert n_after == n_before + 1


def test_on_select_text_ignores_none_coords(simple_gui):
    gui, _ = simple_gui

    gui.mode = "text"

    eclick = SimpleNamespace(xdata=None, ydata=50)
    erelease = SimpleNamespace(xdata=80, ydata=90)

    before = len(gui.annotations)
    gui.on_select_text(eclick, erelease)
    after = len(gui.annotations)

    assert after == before


def test_on_click_qcm_adds_annotation(monkeypatch, simple_gui):
    gui, _ = simple_gui

    monkeypatch.setattr(
        "src.annotation.find_box_qcm",
        lambda img, x, y: (42, 43, None)
    )

    gui.set_mode_qcm()

    event = SimpleNamespace(
        inaxes=gui.ax,
        button=1,
        xdata=100,
        ydata=120,
    )

    gui.on_click_qcm(event)

    assert len(gui.annotations) == 1
    ann = gui.annotations[0]
    assert ann["type"] == "omr_center"
    assert ann["id"] == "Q1_A"
    assert ann["cx"] == 42
    assert ann["cy"] == 43


def test_on_click_qcm_ignores_click_outside_axes(simple_gui):
    gui, _ = simple_gui

    gui.mode = "qcm"

    event = SimpleNamespace(
        inaxes=None,
        xdata=50,
        ydata=60,
        button=1,
    )

    before = len(gui.annotations)
    gui.on_click_qcm(event)
    after = len(gui.annotations)

    assert after == before


def test_undo_last_removes_last_annotation_and_redraws(simple_gui):
    gui, _ = simple_gui

    gui.mode = "text"
    gui.annotations = [
        {"id": "Q1_A","cx": 272,"cy": 695,"type": "omr_center"},
        {"id": "Box_1", "x": 10, "y": 20, "w": 30, "h": 40, "type": "numeric_box"},
        {"id": "Box_2", "x": 50, "y": 60, "w": 70, "h": 80, "type": "numeric_box"},
    ]

    gui.undo_last()

    assert len(gui.annotations) == 2
    assert gui.annotations[1]["id"] == "Box_1"
    assert gui.annotations[0]["id"] == "Q1_A"

    gui.mode = "qcm"
    gui.undo_last()
    assert len(gui.annotations) == 1



def test_undo_last_without_annotations_does_nothing(simple_gui):
    gui, _ = simple_gui

    gui.mode = "qcm"
    gui.annotations = []

    n_patches_before = len(gui.ax.patches)
    gui.undo_last()
    n_patches_after = len(gui.ax.patches)

    assert gui.annotations == []
    assert n_patches_before == n_patches_after


def test_on_key_backspace_calls_undo_last(monkeypatch, simple_gui):
    gui, _ = simple_gui

    called = {"ok": False}

    def fake_undo():
        called["ok"] = True

    monkeypatch.setattr(gui, "undo_last", fake_undo)

    event = SimpleNamespace(key="backspace")
    gui.on_key(event)

    assert called["ok"] is True
