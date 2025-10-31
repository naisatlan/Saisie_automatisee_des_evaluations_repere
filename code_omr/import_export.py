#import_export
import csv
import fitz
from pathlib import Path
from .omr import extract_questions

"""def export_csv(results, path="data/résultats.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        headers = ["fichier", "Q1", "Q2", "Q3"]
        writer.writerow(headers)
        for r in results:
            row = [r["fichier"], r["Q1"], r["Q2"], r["Q3"]]
            writer.writerow(row)"""


import fitz
from pathlib import Path

def import_file(pdf_file, jpg_file, page_index=0):
    """Extrait une seule page du PDF en JPEG (par défaut la 5e page index=4)."""
    doc = fitz.open(pdf_file)
    page = doc[page_index]
    pix = page.get_pixmap(dpi=300)
    pix.save(jpg_file)
    return jpg_file


def import_pdf_pages(pdf_file, out_dir):
    """
    Extrait TOUTES les pages d'un PDF en JPEG dans out_dir.
    Renvoie la liste des chemins d'images générés.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_file)
    jpg_files = []
    for i, page in enumerate(doc):
        jpg_path = out_dir / f"{Path(pdf_file).stem}_page{i+1}.jpg"
        pix = page.get_pixmap(dpi=300)
        pix.save(jpg_path)
        jpg_files.append(str(jpg_path))
    print(f"✅ {len(jpg_files)} pages extraites depuis {pdf_file}")
    return jpg_files



def export_csv(results, layout, path="data/résultats.csv"):
    questions = extract_questions(layout)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        headers = ["fichier"] + questions
        writer.writerow(headers)

        for r in results:
            row = [r.get("fichier", "")]
            row.extend([r.get(q, "") for q in questions])
            writer.writerow(row)