from code_omr.import_export import import_pdf_pages
#from code_omr.annotation import annotate, annotate_template_meta
from code_omr.annotation import build_layout
#from code_omr.scaling import debug_draw_gray_bar
import json, os
from pathlib import Path

pdf_file = "./data/modele.pdf"
layout_path = "./data/layout.json"
jpg_dir = "./data/modele_pages"

build_layout(pdf_file, jpg_dir, layout_path)














"""# 1️⃣ Extraction de toutes les pages du PDF
pages = import_pdf_pages(pdf_file, jpg_dir)

# 2️⃣ Annotation de chaque page
layout_data = {"pages": []}

for i, jpg_file in enumerate(pages):
    print(f"\n=== Annotation de la page {i+1}/{len(pages)} ===")
    layout_tmp = f"./data/layout_page{i+1}.json"

    annotate(jpg_file, layout_tmp)
    annotate_template_meta(jpg_file, layout_tmp)

    # on recharge les infos de cette page
    with open(layout_tmp, "r", encoding="utf-8") as f:
        page_data = json.load(f)
    page_data["index"] = i + 1
    layout_data["pages"].append(page_data)

# 3️⃣ Sauvegarde du layout multi-page
with open(layout_path, "w", encoding="utf-8") as f:
    json.dump(layout_data, f, indent=2, ensure_ascii=False)

print(f"✅ Layout multi-pages créé : {layout_path}")"""

