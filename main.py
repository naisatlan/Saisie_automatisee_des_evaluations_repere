import os
from pathlib import Path
from code_omr.omr import reading_qcm, interpretation
from code_omr.import_export import export_csv, import_pdf_pages
from code_omr.scaling import scale_align_scan_to_template

layout_path = "./data/layout.json"
pdf_folder = "./data/copies_pdf"
jpg_folder = "./data/copies_jpg"
aligned_folder = "./data/copies_aligned"


for pdf_file in os.listdir(pdf_folder):
    if pdf_file.lower().endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, pdf_file)
        print(f"Conversion de {pdf_file}...")
        name = Path(pdf_file).stem
        import_pdf_pages(pdf_path, jpg_folder)

results = []

for file in sorted(os.listdir(jpg_folder)):
    if not file.lower().endswith(".jpg"):
        continue
    if any(skip in file for skip in ["_aligned", "_centers", "_bar_debug"]):
        continue

    path = os.path.join(jpg_folder, file)
    print(f"Traitement de {file}...")

    page_num_str = Path(file).stem.split("_page")[-1]
    try:
        page_num = int(page_num_str)
    except ValueError:
        print(f"Nom de fichier inattendu : {file} — page_num=1 par défaut")
        page_num = 1

    aligned_jpg = os.path.join(aligned_folder, f"{Path(file).stem}_aligned.jpg")
    aligned_jpg = scale_align_scan_to_template(
        path, layout_path, out_jpg=aligned_jpg,
    )

    answers = reading_qcm(aligned_jpg, layout_path, page_index=page_num - 1)
    choix = interpretation(answers, layout_path)
    choix["fichier"] = file
    results.append(choix)

export_csv(results, layout_path, path="data/résultats.csv")
print("Résultats exportés dans data/résultats.csv")
