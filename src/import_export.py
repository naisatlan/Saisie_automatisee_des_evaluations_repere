import csv
import fitz
from pathlib import Path
import json
import re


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
    print(f"{len(jpg_files)} pages extraites depuis {pdf_file}")
    return jpg_files


def parse_eleve_and_page(filename):
    stem = Path(filename).stem
    if "_page" in stem:
        prefix, page_str = stem.rsplit("_page", 1)
        try:
            page_idx = int(page_str)
        except ValueError:
            page_idx = None
        eleve_id = prefix
    else:
        eleve_id, page_idx = stem, None
    return eleve_id, page_idx


def natural_sort_ids(ids):
    def key(s):
        m = re.findall(r'\d+', s)
        return (re.sub(r'\d+', '', s), int(m[0]) if m else 0)
    return sorted(ids, key=key)


def build_fields_from_layout(layout_path):
    layout_path = Path(layout_path)
    with open(layout_path, "r", encoding="utf-8") as f:
        layout = json.load(f)

    pages = layout.get("pages", [])
    fields = []

    for page_idx, page in enumerate(pages, start=1):
        centers = page.get("centers", [])
        qids = []
        for c in centers:
            cid = c.get("id", "")
            if "_" in cid:
                qid = cid.split("_")[0]
            else:
                qid = cid
            if qid not in qids:
                qids.append(qid)

        qids = natural_sort_ids(qids)
        for qid in qids:
            col_name = f"P{page_idx}_{qid}"
            fields.append((col_name, page_idx, "qcm", qid))

        boxes = page.get("boxes", [])
        box_ids = [b.get("id") for b in boxes if b.get("id")]
        box_ids = natural_sort_ids(box_ids)
        for bid in box_ids:
            col_name = f"P{page_idx}_{bid}"
            fields.append((col_name, page_idx, "box", bid))

    return fields


def export_csv(ocr_results, omr_results, layout_path, out_csv):

    if not ocr_results and not omr_results:
        print("Aucun résultat OCR/OMR à exporter.")
        return

    fields = build_fields_from_layout(layout_path)
    fieldnames = ["eleve_id"] + [col_name for (col_name, _, _, _) in fields]

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}

    def add_result(res_list, kind):
        for r in res_list:
            filename = r.get("fichier", "")
            eleve_id, page_idx = parse_eleve_and_page(filename)
            if eleve_id not in data:
                data[eleve_id] = {"ocr": {}, "omr": {}}
            data[eleve_id][kind][page_idx] = r

    add_result(ocr_results, "ocr")
    add_result(omr_results, "omr")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for eleve_id in sorted(data.keys()):
            row = {"eleve_id": eleve_id}
            per_eleve = data[eleve_id]

            for (col_name, page_idx, kind, fid) in fields:
                if kind == "qcm":
                    page_dict = per_eleve["omr"].get(page_idx, {})
                    value = page_dict.get(fid, "")
                else:  
                    page_dict = per_eleve["ocr"].get(page_idx, {})
                    value = page_dict.get(fid, "")

                row[col_name] = value

            writer.writerow(row)

    print(f"CSV par élève créé : {out_path}")
    print(f"Colonnes ({len(fieldnames)}): {', '.join(fieldnames)}")
