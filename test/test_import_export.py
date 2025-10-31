from code_omr.import_export import export_csv, import_file
import csv
import fitz
import pytest
import cv2


def test_export_csv_basic(tmp_path, make_layout_file):
    data = [
        {"fichier": "file1.pdf", "Q1": "A", "Q2": "B", "Q3": "C"},
        {"fichier": "file2.pdf", "Q1": "D", "Q2": "E", "Q3": "F"},
    ]
    output = tmp_path / "résultats_test_export_csv_basique.csv"
    layout_path = make_layout_file(["Q1", "Q2", "Q3"])
    export_csv(data, layout_path, path=str(output))

    with open(output, newline="") as f:
        lines = list(csv.reader(f))
    assert lines[0] == ["fichier", "Q1", "Q2", "Q3"]
    assert lines[1] == ["file1.pdf", "A", "B", "C"]
    assert lines[2] == ["file2.pdf", "D", "E", "F"]


def test_export_csv_empty(tmp_path, make_layout_file):
    output = tmp_path / "résultats_test_export_csv_empty.csv"
    layout_path = make_layout_file(["Q1", "Q2", "Q3"])
    export_csv([], layout_path, path=str(output))

    with open(output, newline="") as f:
        lines = list(csv.reader(f))
    assert lines == [["fichier", "Q1", "Q2", "Q3"]]


def test_import_file_creates_image(tmp_path):
    pdf_path = tmp_path / "test_import_file_creates_image.pdf"
    jpg_path = tmp_path / "page5_test_import_file_creates_image.jpg"

    doc = fitz.open()
    for _ in range(5):
        doc.new_page()
    doc.save(pdf_path)

    image_path = import_file(str(pdf_path), str(jpg_path))

    assert jpg_path.exists()
    assert image_path == str(jpg_path)
    img = cv2.imread(str(jpg_path))
    assert img is not None and img.shape[0] > 0 and img.shape[1] > 0


def test_import_file_not_enough_pages(tmp_path):
    pdf_path = tmp_path / "short_test_import_file_not_enough_pages.pdf"
    jpg_path = tmp_path / "output_test_import_file_not_enough_pages.jpg"

    doc = fitz.open()
    doc.new_page()
    doc.save(pdf_path)

    with pytest.raises(IndexError):
        import_file(str(pdf_path), str(jpg_path), page_index=4)
