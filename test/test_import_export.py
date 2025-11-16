import csv
import fitz
import pytest
import cv2
from pathlib import Path
from src.import_export import export_csv, import_file, import_pdf_pages, parse_eleve_and_page,natural_sort_ids,build_fields_from_layout


def test_import_file(tmp_path):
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


def test_import_pdf(tmp_path):
    pdf_path = tmp_path / "multi_page.pdf"
    out_dir = tmp_path / "images_out"

    doc = fitz.open()
    for _ in range(3):
        doc.new_page()
    doc.save(pdf_path)

    jpg_files = import_pdf_pages(str(pdf_path), str(out_dir))

    assert len(jpg_files) == 3
    for jpg in jpg_files:
        img_path = Path(jpg)
        assert img_path.exists()
        img = cv2.imread(str(img_path))
        assert img is not None and img.shape[0] > 0 and img.shape[1] > 0


def test_parse_eleve_and_page_eleve():
    eleve_id, page_idx = parse_eleve_and_page("eleve1.pdf")
    assert eleve_id == "eleve1"
    assert page_idx is None


def test_parse_eleve_and_page_eleve_and_page():
    eleve_id, page_idx = parse_eleve_and_page("eleve1_page2.pdf")
    assert eleve_id == "eleve1"
    assert page_idx == 2


def test_parse_eleve_and_page_eleve_and_invalid_page():
    eleve_id, page_idx = parse_eleve_and_page("eleve1_pageX.pdf")
    assert eleve_id == "eleve1"
    assert page_idx is None

def test_natural_sort_ids():
    ids = ["Q1", "Q10", "Q2"]
    result = natural_sort_ids(ids)
    assert result == ["Q1", "Q2", "Q10"]

def test_build_fields_from_layout_basic(make_layout_file):
    layout_path = make_layout_file([
        {
            "centers": ["Q1_A", "Q1_B", "Q2_A"],
            "boxes": ["B1", "B10", "B2"],
        },
        {
            "centers": ["Q3_A"],
            "boxes": [],
        },
    ])

    fields = build_fields_from_layout(layout_path)
    expected = [
        ("P1_Q1", 1, "qcm", "Q1"),
        ("P1_Q2", 1, "qcm", "Q2"),
        ("P1_B1", 1, "box", "B1"),
        ("P1_B2", 1, "box", "B2"),
        ("P1_B10", 1, "box", "B10"),
        ("P2_Q3", 2, "qcm", "Q3"),
    ]
    assert fields == expected

def test_export_csv_with_ocr_and_omr(tmp_path, make_layout_file):
    layout_path = make_layout_file([
        {
            "centers": ["Q1_A", "Q2_A"],
            "boxes": ["B1", "B2"],
        },
        {
            "centers": ["Q3_A"],
            "boxes": ["B3"],
        },
    ])

    ocr_results = [
        {"fichier": "eleve1_page1.pdf", "B1": "foo", "B2": "bar"},
        {"fichier": "eleve1_page2.pdf", "B3": "baz"},
        {"fichier": "eleve2_page1.pdf", "B1": "x"},
    ]

    omr_results = [
        {"fichier": "eleve1_page1.pdf", "Q1": "A", "Q2": "B"},
        {"fichier": "eleve1_page2.pdf", "Q3": "C"},
        {"fichier": "eleve2_page1.pdf", "Q1": "D"},
    ]

    out_csv = tmp_path / "resultats_par_eleve.csv"
    export_csv(ocr_results, omr_results, layout_path, out_csv)

    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert rows[0] == [
        "eleve_id",
        "P1_Q1", "P1_Q2",
        "P1_B1", "P1_B2",
        "P2_Q3", "P2_B3",
    ]

    assert rows[1] == [
        "eleve1",
        "A", "B",
        "foo", "bar",
        "C", "baz",
    ]

    assert rows[2] == [
        "eleve2",
        "D", "",
        "x", "",
        "", "",
    ]

def test_export_csv_no_results(tmp_path, make_layout_file, capsys):
    layout_path = make_layout_file([
        {"centers": ["Q1_A"], "boxes": ["B1"]},
    ])
    out_csv = tmp_path / "resultats_vide.csv"

    export_csv([], [], layout_path, out_csv)

    captured = capsys.readouterr()
    assert "Aucun résultat OCR/OMR à exporter." in captured.out
    assert not out_csv.exists()
