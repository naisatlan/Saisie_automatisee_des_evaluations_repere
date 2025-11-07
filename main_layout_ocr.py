from code_omr.annotation_ocr import build_layout

pdf_file = "./data/modele.pdf"
layout_path = "./data/layout_ocr.json"
jpg_dir = "./data/modele_pages"

build_layout(pdf_file, jpg_dir, layout_path)
