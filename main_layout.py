from src.annotation import AnnotatorGUI

pdf_file = "./data/modele.pdf"
layout_path = "./data/layout.json"
jpg_dir = "./data/modele_pages"

AnnotatorGUI(pdf_file, jpg_dir, layout_path)
