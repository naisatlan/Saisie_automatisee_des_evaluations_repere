import textwrap
from src.accuracy import load_csv, eval_csv


def write_csv(path, content):
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")


def test_load_csv_basic(tmp_path):
    csv_path = tmp_path / "notes.csv"
    write_csv(
        csv_path,
        """
        eleve_id,P3_Q1,P3_Q2,P10_Box_1
        copie_eleve1,D,C,13
        copie_eleve2,D,B,43
        """,
    )

    rows_by_id, fieldnames = load_csv(csv_path)

    assert set(rows_by_id.keys()) == {"copie_eleve1", "copie_eleve2"}
    assert fieldnames == ["eleve_id", "P3_Q1", "P3_Q2", "P10_Box_1"]

    assert rows_by_id["copie_eleve1"]["P3_Q1"] == "D"
    assert rows_by_id["copie_eleve2"]["P10_Box_1"] == "43"


def test_eval_csv_perfect_match_simple(tmp_path, capsys):
    pred_path = tmp_path / "pred.csv"
    gt_path = tmp_path / "gt.csv"

    write_csv(
        pred_path,
        """
        eleve_id,P3_Q1,P3_Q2,P10_Box_1,P10_Box_2
        copie_eleve1,D,C,13,22
        copie_eleve2,D,B,43,11
        """,
    )

    write_csv(
        gt_path,
        """
        eleve_id,P3_Q1,P3_Q2,P10_Box_1,P10_Box_2
        copie_eleve1,D,C,13,22
        copie_eleve2,D,B,43,11
        """,
    )

    eval_csv(pred_path, gt_path)
    captured = capsys.readouterr().out

    assert "OMR : 4/4 corrects  → accuracy = 100.000%" in captured
    assert "OCR : 4/4 corrects  → accuracy = 100.000%" in captured


def test_eval_csv_realistic_like_project_csv(tmp_path, capsys):
    pred_path = tmp_path / "pred_real.csv"
    gt_path = tmp_path / "gt_real.csv"

    header = (
        "eleve_id,"
        "P3_Q1,P3_Q2,"
        "P5_Q1,P5_Q2,P5_Q3,"
        "P10_Box_1,P10_Box_2,P10_Box_3,"
        "P39_Box_1,P39_Box_2,"
        "P55_Q1,P55_Q2,P55_Q3"
    )

    write_csv(
        gt_path,
        f"""
        {header}
        copie_eleve1,D,C,A,B,D,13,22,91,67,257,A,B,C
        copie_eleve2,D,C,C,B,B,43,22,1,5,257,D,C,B
        copie_eleve3,D,C,B,A,C,43,22,91,67,317,"non défini",B,C
        """
    )

    write_csv(
        pred_path,
        f"""
        {header}
        copie_eleve1,X,C,A,B,D,13,22,91,67,257,A,B,C
        copie_eleve2,D,C,C,X,B,43,22,1,5,257,D,C,B
        copie_eleve3,D,C,B,A,C,43,22,91,999,317,"non défini",B,C
        """
    )

    eval_csv(pred_path, gt_path)
    captured = capsys.readouterr().out

    assert "OMR : 22/24 corrects" in captured
    assert "OCR : 14/15 corrects" in captured


def test_eval_csv_ignores_non_common_ids(tmp_path, capsys):
    pred_path = tmp_path / "pred_ids.csv"
    gt_path = tmp_path / "gt_ids.csv"

    write_csv(
        pred_path,
        """
        eleve_id,P3_Q1,P10_Box_1
        copie_eleve1,D,13
        copie_eleve2,C,22
        copie_extra,X,999
        """,
    )

    write_csv(
        gt_path,
        """
        eleve_id,P3_Q1,P10_Box_1
        copie_eleve1,D,13
        copie_eleve2,D,22
        copie_manquante,B,42
        """,
    )

    eval_csv(pred_path, gt_path)
    captured = capsys.readouterr().out

    assert "OMR : 1/2 corrects" in captured
    assert "OCR : 2/2 corrects" in captured


def test_eval_csv_no_omr_or_ocr_columns(tmp_path, capsys):
    pred_path = tmp_path / "pred_simple.csv"
    gt_path = tmp_path / "gt_simple.csv"

    write_csv(
        pred_path,
        """
        eleve_id,Nom
        copie_eleve1,Dupont
        copie_eleve2,Martin
        """,
    )

    write_csv(
        gt_path,
        """
        eleve_id,Nom
        copie_eleve1,Dupont
        copie_eleve2,Martin
        """,
    )

    eval_csv(pred_path, gt_path)
    captured = capsys.readouterr().out

    assert "OMR : 0/0 corrects  → accuracy = 0.000%" in captured
    assert "OCR : 0/0 corrects  → accuracy = 0.000%" in captured
