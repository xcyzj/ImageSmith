"""OCR 层：韩文双 rec 的路由边界（不加载真模型）。

日文/韩文共用 det；JP rec 读韩文是汉字乱码，KO rec 读日/英文不产出
谚文。这里用假 recognizer 固化这些判据，真实模型质量仍由 out/ 跑图负责。
"""
from __future__ import annotations

import types

import cv2
import numpy as np

from imagesmith.config import Config
from imagesmith.core.pipeline import is_meaningful
from imagesmith.models import onnx_ocr
from imagesmith.models.onnx_ocr import PPOcr, crop_quad


class _FakeOcr(PPOcr):
    def __init__(self, jp, ko):
        self.ko = object()
        self.ko_dict = ["blank", "가", "나", " "]
        self._ko_in = "ko"
        self._jp = list(jp)
        self._ko = list(ko)
        self.seen_ko: list[np.ndarray] = []

    def _rec(self, crop: np.ndarray, maxw: int = 640):
        for key, value in self._jp:
            if crop.shape == key.shape and np.array_equal(crop, key):
                return value
        return "", 0.0

    def _rec_ko(self, crop: np.ndarray, maxw: int = 640):
        self.seen_ko.append(crop.copy())
        for key, value in self._ko:
            if crop.shape == key.shape and np.array_equal(crop, key):
                return value
        return "", 0.0


def _img(h: int, w: int) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2] = 40
    img[h // 2 :] = 220
    return img


def _quad(w: int, h: int) -> np.ndarray:
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)


def test_horizontal_korean_is_routed():
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    ocr = _FakeOcr([(base, ("漢字", 0.90))], [(base, ("한국어", 0.90))])
    regions = ocr.recognize(img, [quad], Config())
    assert len(regions) == 1
    assert regions[0].source_text == "한국어"
    assert regions[0].direction == "h"


def test_japanese_kana_never_routed_to_korean():
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    # 模拟 KO 在日文行上偶发吐谚文：假名是日文的强证据，不能抢走。
    ocr = _FakeOcr([(base, ("あのさ", 0.90))], [(base, ("한국어", 0.99))])
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "あのさ"


def test_single_hangul_is_not_enough():
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    ocr = _FakeOcr([(base, ("へえ", 0.90))], [(base, ("츠", 0.99))])
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "へえ"


def test_low_confidence_korean_is_not_routed():
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    ocr = _FakeOcr([(base, ("漢字", 0.90))], [(base, ("한국어", 0.40))])
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "漢字"


def test_vertical_korean_uses_winning_rotation():
    img = _img(120, 30)
    quad = _quad(30, 120)
    base = crop_quad(img, quad)
    ccw = cv2.rotate(base, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cw = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)
    # JP 顺时针胜出：KO 必须读同一份旋转，不能固定逆时针。
    ocr = _FakeOcr(
        [(base, ("", 0.0)), (ccw, ("JP-CCW", 0.80)), (cw, ("JP-CW", 0.90))],
        [(ccw, ("잘못", 0.99)), (cw, ("한국어", 0.99))],
    )
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "한국어"
    assert np.array_equal(ocr.seen_ko[0], cw)


def test_single_hangul_sfx_accepted():
    """单字拟声（컥）不能因为"只有 1 个谚文"被丢掉。"""
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    ocr = _FakeOcr([(base, ("漢", 0.90))], [(base, ("컥", 0.90))])
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "컥"


def test_single_hangul_rejected_when_main_reads_latin():
    """主模型读出纯拉丁（EH）说明那是英文，KO 的 태 是噪声（03 号实测）。"""
    img = _img(60, 200)
    quad = _quad(200, 60)
    base = crop_quad(img, quad)
    ocr = _FakeOcr([(base, ("EH", 1.00))], [(base, ("태", 0.93))])
    regions = ocr.recognize(img, [quad], Config())
    assert regions[0].source_text == "EH"


def test_page_prior_probes_only_three_boxes():
    """日文页定出先验后，其余框不再跑韩文识别（否则等于没优化）。"""
    img = np.zeros((5 * 60, 200, 3), np.uint8)
    for i in range(5):
        img[i * 60 : (i + 1) * 60] = 10 + i * 30
    quads = [np.array([[0, i * 60], [200, i * 60], [200, (i + 1) * 60], [0, (i + 1) * 60]], np.float32)
             for i in range(5)]
    pairs = [(crop_quad(img, q), ("あのさ", 0.90)) for q in quads]
    ocr = _FakeOcr(pairs, [])
    regions = ocr.recognize(img, quads, Config())
    assert len(regions) == 5
    assert len(ocr.seen_ko) == 3          # 只探测 3 次

    ocr2 = _FakeOcr(pairs, [])
    regions2 = ocr2.recognize(img, quads, Config.from_dict({"ocr_lang_prior": "off"}))
    assert len(regions2) == 5
    assert len(ocr2.seen_ko) == 5         # off = 每框都跑，回到改动前


def test_korean_punctuation_normalization():
    assert PPOcr._normalize_ko("가요'?'") == "가요?"
    assert PPOcr._normalize_ko("담배':'던힐") == "담배:던힐"
    assert PPOcr._normalize_ko("그는 '가'라고") == "그는 '가'라고"


def test_hangul_counts_as_meaningful_text():
    assert is_meaningful("한국어")
    assert not is_meaningful("가")


def test_incomplete_korean_files_stay_jp_only(tmp_path):
    (tmp_path / "ko_rec.onnx").write_bytes(b"")
    o = object.__new__(PPOcr)
    o.ko = None
    o.ko_dict = []
    o._ko_in = ""
    o._load_korean(tmp_path, 0, True)
    assert o.ko is None


def test_korean_class_count_mismatch_stays_jp_only(tmp_path, monkeypatch):
    (tmp_path / "ko_rec.onnx").write_bytes(b"x")
    (tmp_path / "ko_dict.txt").write_text("가\n나\n", encoding="utf-8")

    class _Sess:
        def get_inputs(self):
            return [types.SimpleNamespace(name="x")]

        def get_outputs(self):
            return [types.SimpleNamespace(shape=[None, None, 3])]

    monkeypatch.setattr(onnx_ocr, "_sess", lambda *a, **k: _Sess())
    o = object.__new__(PPOcr)
    o.ko = None
    o.ko_dict = []
    o._ko_in = ""
    o._load_korean(tmp_path, 0, True)
    assert o.ko is None
