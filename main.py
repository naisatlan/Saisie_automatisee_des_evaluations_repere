import os
from pathlib import Path
from src.import_export import export_csv, import_pdf_pages
from src.scaling import scale_align_scan_to_template
from src.omr import reading_qcm, interpretation
from src.ocr import read_boxes_with_ocr

layout_path    = "./data/layout.json"
pdf_folder     = "./data/copies_pdf"
jpg_folder     = "./data/copies_jpg"
aligned_folder = "./data/copies_aligned"

os.makedirs(jpg_folder, exist_ok=True)
os.makedirs(aligned_folder, exist_ok=True)

for pdf_file in sorted(os.listdir(pdf_folder)):
    if not pdf_file.lower().endswith(".pdf"):
        continue

    pdf_path = os.path.join(pdf_folder, pdf_file)
    print(f"Conversion de {pdf_file}...")
    import_pdf_pages(pdf_path, jpg_folder)

omr_results = []
ocr_results = []

for file in sorted(os.listdir(jpg_folder)):
    if not file.lower().endswith(".jpg"):
        continue
    if any(skip in file for skip in ["_aligned", "_centers", "_boxes", "_bar_debug"]):
        continue

    path = os.path.join(jpg_folder, file)
    print(f"\nTraitement de {file}...")

    page_num_str = Path(file).stem.split("_page")[-1]
    try:
        page_num = int(page_num_str)
    except ValueError:
        print(f"Nom de fichier inattendu : {file} — page_num=1 par défaut")
        page_num = 1

    aligned_jpg = os.path.join(aligned_folder, f"{Path(file).stem}_aligned.jpg")
    aligned_jpg = scale_align_scan_to_template(
        path,
        layout_path,
        out_jpg=aligned_jpg,
    )

    try:
        answers = reading_qcm(aligned_jpg, layout_path, page_index=page_num - 1)
        choix = interpretation(answers, layout_path)
        choix["fichier"] = file
        omr_results.append(choix)
    except Exception as e:
        pass
    try:
        ocr_values = read_boxes_with_ocr(aligned_jpg, layout_path, page_index=page_num - 1)
        row = {"fichier": file}
        row.update(ocr_values)
        ocr_results.append(row)
    except Exception as e:
        pass

export_csv(ocr_results, omr_results, layout_path="./data/layout.json", out_csv="data/resultats.csv")

