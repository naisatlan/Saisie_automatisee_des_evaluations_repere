from code_omr.annotation import build_layout

pdf_file = "./data/modele.pdf"
layout_path = "./data/layout.json"
jpg_dir = "./data/modele_pages"

build_layout(pdf_file, jpg_dir, layout_path)