import csv


def load_csv(path):
    rows_by_id = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            eid = row.get("eleve_id")
            if eid is None:
                continue
            rows_by_id[eid] = row
    return rows_by_id, reader.fieldnames


def eval_csv(pred_path, gt_path):
    pred_rows, pred_fields = load_csv(pred_path)
    gt_rows, gt_fields = load_csv(gt_path)

    common_fields = [c for c in pred_fields if c in gt_fields]

    omr_cols = [c for c in common_fields if "_Q" in c]
    ocr_cols = [c for c in common_fields if "Box" in c]

    omr_cols = [c for c in omr_cols if c != "eleve_id"]
    ocr_cols = [c for c in ocr_cols if c != "eleve_id"]

    omr_total = omr_correct = 0
    ocr_total = ocr_correct = 0

    common_ids = sorted(set(pred_rows.keys()) & set(gt_rows.keys()))

    for eid in common_ids:
        p_row = pred_rows[eid]
        g_row = gt_rows[eid]

        for col in omr_cols:
            gt_val = g_row.get(col, "")
            pred_val = p_row.get(col, "")

            omr_total += 1
            if pred_val == gt_val:
                omr_correct += 1

        for col in ocr_cols:
            gt_val = g_row.get(col, "")
            pred_val = p_row.get(col, "")

            ocr_total += 1
            if pred_val == gt_val:
                ocr_correct += 1

    omr_acc = omr_correct / omr_total if omr_total else 0.0
    ocr_acc = ocr_correct / ocr_total if ocr_total else 0.0

    print(f"OMR : {omr_correct}/{omr_total} corrects  → accuracy = {omr_acc:.3%}")
    print(f"OCR : {ocr_correct}/{ocr_total} corrects  → accuracy = {ocr_acc:.3%}")