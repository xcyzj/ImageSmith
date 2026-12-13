from pathlib import Path

import numpy as np
import pytest

from imagesmith.models import signals


def test_ctd_output_prefers_single_channel_seg():
    blk = np.zeros((1, 8, 7), np.float32)
    det = np.zeros((1, 2, 4, 4), np.float32)
    seg = np.ones((1, 1, 4, 4), np.float32)
    got = signals._ctd_output([blk, det, seg])
    assert got.shape == (4, 4)
    assert float(got.mean()) == 1.0


def test_ctd_output_rejects_unknown_layout():
    with pytest.raises(ValueError):
        signals._ctd_output([np.zeros((1, 8, 7), np.float32)])


def test_assign_ctd_off_skips_ctd_inference(monkeypatch):
    img = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr(signals, "_koharu_session", lambda: None)

    def boom(*args, **kwargs):
        raise AssertionError("CTD must not run when ctd_enabled=False")

    monkeypatch.setattr(signals, "ctd_page_seg", boom)
    signals.assign(img, None, [], [], np.array([]), ctd_seg=None,
                   ctd_backend="off", ctd_enabled=False)


def test_ctd_engine_auto_falls_back_to_ort(monkeypatch, tmp_path):
    fake_path = tmp_path / "ctd.onnx"
    fake_path.write_bytes(b"x")
    signals._CTD_ENGINES.clear()
    monkeypatch.setattr(signals, "_ctd_path", lambda: fake_path)

    class BrokenOpenCV:
        def __init__(self, path):
            raise RuntimeError("dnn exploded")

    class FakeOrt:
        def __init__(self, path):
            self.path = path

        def seg(self, img):
            return np.zeros(img.shape[:2], np.float32)

    monkeypatch.setattr(signals, "_CtdOpenCV", BrokenOpenCV)
    monkeypatch.setattr(signals, "_CtdOrt", FakeOrt)
    try:
        eng = signals._ctd_engine("auto")
        assert isinstance(eng, FakeOrt)
        assert signals._ctd_engine("auto") is eng
    finally:
        signals._CTD_ENGINES.clear()
