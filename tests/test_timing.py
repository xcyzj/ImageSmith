"""textline_merge 子项计时：键齐全、不破坏 textline_merge 总时、子项和不超过总时。"""
from __future__ import annotations

import numpy as np

from imagesmith.config import Config
from imagesmith.core import pipeline as pl
from imagesmith.models import signals


class _Page:
    def __init__(self):
        self.image = np.zeros((16, 16, 3), np.uint8)
        self.lines = []
        self.regions = []


def test_merge_textlines_timing_breakdown(monkeypatch):
    p = pl.Pipeline.__new__(pl.Pipeline)
    p.cfg = Config(bubble_detector="off", translator="none")
    seen = {}

    monkeypatch.setattr(pl, "label_bubbles", lambda img, lines: [])
    monkeypatch.setattr(pl, "merge_lines", lambda lines, cfg, labels, bubbles, fills: [])
    monkeypatch.setattr(pl, "_sanitize", lambda regions: regions)
    monkeypatch.setattr(pl, "merge_by_instance", lambda regions, cfg: regions)
    monkeypatch.setattr(pl, "_mark_art_flags", lambda img, regions: None)

    def fake_ctd(img, backend="auto"):
        return np.zeros((16, 16), bool)

    def fake_assign(img, prob, regions, boxes, labels, ctd_seg=None, timing=None):
        assert timing is not None
        seen["timing"] = timing
        timing["koharu_detect"] = 0.01
        timing["koharu_mask"] = 0.02

    monkeypatch.setattr(signals, "ctd_page_seg", fake_ctd)
    monkeypatch.setattr(signals, "assign", fake_assign)

    timing = {}
    regions, ctd_seg, boxes = p._merge_textlines(_Page(), [], None, timing)

    sub = ("bubble_det", "merge_geom", "ctd", "koharu", "merge_post")
    for k in sub + ("koharu_detect", "koharu_mask", "textline_merge"):
        assert k in timing, k
        assert timing[k] >= 0
    assert seen["timing"] is timing
    assert timing["koharu_detect"] == 0.01
    assert timing["koharu_mask"] == 0.02
    # 子项互不重叠，和不超过阶段总时（差额是计时外开销）
    assert sum(timing[k] for k in sub) <= timing["textline_merge"] + 1e-9


def test_pick_bubble_records_decode_timing(monkeypatch):
    def fake_decode(cand, meta):
        return np.ones((10, 10), bool), 0

    monkeypatch.setattr(signals, "_koh_decode_mask", fake_decode)
    cand = (1, 0.9, (0, 0, 10, 10), np.zeros(32, np.float32))
    meta = (None, 1.0, 0, 0, 10, 10, 10, 10)
    timing = {"koharu_mask": 0.0}
    picked = signals._pick_bubble([cand], meta, (0, 0, 10, 10), 0.5, {}, timing)
    assert picked is not None
    assert timing["koharu_mask"] > 0


def test_assign_records_koharu_detect_and_self_ctd_timing(monkeypatch):
    img = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr(signals, "_koharu_session", lambda: object())
    monkeypatch.setattr(signals, "_koh_detect", lambda sess, bgr, conf: ([], None))
    monkeypatch.setattr(signals, "ctd_page_seg",
                        lambda img, backend="auto": np.zeros((8, 8), bool))
    timing = {}
    signals.assign(img, None, [], [], np.array([]), ctd_seg=None,
                   timing=timing)
    assert timing["koharu_detect"] >= 0
    assert timing["ctd"] >= 0
