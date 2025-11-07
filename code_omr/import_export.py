#import_export
import csv
import fitz
from pathlib import Path
from .omr import extract_questions


def import_file(pdf_file, jpg_file, page_index=0):
    doc = fitz.open(pdf_file)
    page = doc[page_index]
    pix = page.get_pixmap(dpi=300)
    pix.save(jpg_file)
    return jpg_file


def import_pdf_pages(pdf_file, out_dir):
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

import csv
from pathlib import Path

def export_csv_generic(results, path="data/resultats_ocr.csv"):
    if not results:
        print("⚠️ Aucun résultat à exporter.")
        return

    # Récupère toutes les colonnes possibles
    all_keys = sorted(set(k for r in results for k in r.keys()))
    fieldnames = ["fichier"] + [k for k in all_keys if k != "fichier"]

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Fichier CSV créé : {out_path}")
    print(f"Colonnes : {', '.join(fieldnames)}")
