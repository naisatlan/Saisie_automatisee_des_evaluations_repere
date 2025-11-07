import os
from pathlib import Path
from code_omr.import_export import export_csv, export_csv_generic, import_pdf_pages
from code_omr.scaling import scale_align_scan_to_template
from code_omr.ocr import read_numeric_page


layout_path = "./data/layout_ocr.json"
pdf_folder = "./data/copies_pdf"
jpg_folder = "./data/copies_jpg_ocr"
aligned_folder = "./data/copies_aligned_ocr"


os.makedirs(jpg_folder, exist_ok=True)
os.makedirs(aligned_folder, exist_ok=True)

# --- Étape 1 : conversion des PDF en JPG ---
for pdf_file in os.listdir(pdf_folder):
    if pdf_file.lower().endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, pdf_file)
        print(f"📄 Conversion de {pdf_file}...")
        #import_pdf_pages(pdf_path, jpg_folder)

# --- Étape 2 : traitement de chaque image ---
results = []

for file in sorted(os.listdir(jpg_folder)):
    if not file.lower().endswith(".jpg"):
        continue
    if any(skip in file for skip in ["_aligned", "_boxes", "_debug"]):
        continue

    path = os.path.join(jpg_folder, file)
    print(f"\nTraitement de {file}...")

    # Détection du numéro de page
    page_num_str = Path(file).stem.split("_page")[-1]
    try:
        page_num = int(page_num_str)
    except ValueError:
        print(f"Nom de fichier inattendu : {file} — page_num=1 par défaut")
        page_num = 1

    # --- Étape 2a : alignement sur le modèle ---
    aligned_jpg = os.path.join(aligned_folder, f"{Path(file).stem}_aligned.jpg")
    """    aligned_jpg = scale_align_scan_to_template(
        path, layout_path, out_jpg=aligned_jpg
    )"""

    ocr_values = read_numeric_page(aligned_jpg, layout_path, page_index=page_num - 1)

    # Crée une ligne CSV bien formée
    row = {"fichier": file}
    row.update(ocr_values)
    results.append(row)

# --- Étape 3 : export CSV ---
csv_output = "data/resultats_ocr.csv"
export_csv_generic(results, path=csv_output)

print(f"\n✅ Résultats OCR exportés dans {csv_output}")
    

