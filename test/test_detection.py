import cv2
import numpy as np
import pytest

from src.detection import find_box, find_box_text, find_box_qcm, _load_layout

def test__load_layout_accepts_dict():
    data = {"centers": [{"id": "Q1_A"}]}
    assert _load_layout(data) == data


def test__load_layout_invalid_type_raises():
    with pytest.raises(TypeError):
        _load_layout(12345)


def test_find_box_with_contours():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (80, 80), (120, 120), (0, 0, 0), -1)

    res = find_box(img, 0, 0, 200, 200)
    assert res is not None

    bx, by, bw, bh, cx, cy = res
    assert all(isinstance(v, int) or v is None for v in (bx, by, bw, bh, cx, cy))

    exp_bx, exp_by, exp_bw, exp_bh = 80, 80, 40, 40
    tol = 5

    assert abs(bx - exp_bx) <= tol
    assert abs(by - exp_by) <= tol
    assert abs(bw - exp_bw) <= tol
    assert abs(bh - exp_bh) <= tol

    if cx is not None and cy is not None:
        exp_cx, exp_cy = 100, 100
        assert abs(cx - exp_cx) <= tol
        assert abs(cy - exp_cy) <= tol


def test_find_box_without_contours():
    img2 = np.ones((200, 200, 3), dtype=np.uint8) * 255
    res2 = find_box(img2, 0, 0, 200, 200)
    assert res2 is None


def test_find_box_handles_out_of_bounds_roi():
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (0, 0), (20, 20), (0, 0, 0), -1)

    res = find_box(img, -10, -10, 30, 30)
    assert res is not None

    bx, by, bw, bh, _, _ = res
    assert all(isinstance(v, int) for v in (bx, by, bw, bh))

    exp_bx, exp_by, exp_bw, exp_bh = 0, 0, 20, 20
    tol = 5

    assert abs(bx - exp_bx) <= tol
    assert abs(by - exp_by) <= tol
    assert abs(bw - exp_bw) <= tol
    assert abs(bh - exp_bh) <= tol

    assert bx >= 0
    assert by >= 0



def test_find_box_text_with_contours():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (80, 80), (120, 120), (0, 0, 0), -1)

    x, y, w, h = 70, 70, 60, 60
    fx, fy, fw, fh = find_box_text(img, x, y, w, h)
    assert all(isinstance(v, int) for v in (fx, fy, fw, fh))

    exp_fx, exp_fy, exp_fw, exp_fh = 80, 80, 40, 40
    tol = 5

    assert abs(fx - exp_fx) <= tol
    assert abs(fy - exp_fy) <= tol
    assert abs(fw - exp_fw) <= tol
    assert abs(fh - exp_fh) <= tol


def test_find_box_text_without_contours():
    img2 = np.ones((200, 200, 3), dtype=np.uint8) * 255
    x2, y2, w2, h2 = 50, 50, 40, 40
    fx2, fy2, fw2, fh2 = find_box_text(img2, x2, y2, w2, h2)
    assert (fx2, fy2, fw2, fh2) == (int(x2), int(y2), int(w2), int(h2))


def test_find_box_qcm_with_contours():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (90, 90), (110, 110), (0, 0, 0), -1)

    cx, cy, _ = find_box_qcm(img, 100, 100)
    assert isinstance(cx, int)
    assert isinstance(cy, int)

    exp_cx, exp_cy = 100, 100
    tol = 5

    assert abs(cx - exp_cx) <= tol
    assert abs(cy - exp_cy) <= tol


def test_find_box_qcm_without_contours():
    img2 = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cx2, cy2, _ = find_box_qcm(img2, 50, 60)
    assert (cx2, cy2) == (50, 60)


def test_find_box_qcm_zero_moment(monkeypatch):
    img = np.ones((20, 20, 3), dtype=np.uint8) * 255
    img[10, 10] = (0, 0, 0)
    monkeypatch.setattr("cv2.moments", lambda contour: {"m00": 0})

    cx, cy, _ = find_box_qcm(img, 10, 10)
    assert (cx, cy) == (10, 10)