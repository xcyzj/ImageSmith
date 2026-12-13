"""压图艺术字的两条免费判据（`_mark_art_flags` + `is_art_text` 快速通道）。

背景（30 号，2026-11-20）
------------------------
`is_art_text` 的纸色判据要求"笔画缝隙里是画"（`paper_share < 0.5`）。30 号整格
艺术字压在**大片留白**上，实测 `paper_share=0.62`，于是放行，`ああああんおああ
EMI OSHI!…`（OCR prob 0.89）被当正文翻成巨型中文盖住整格。

两条判据都不算掩码，只读几何（42 页 420 区实测）：

① `fs_ratio` = 行高 / 本页行高中位数 ≥ 5。命中 8 个区全是艺术字/拟声/作者名/logo，
   正常台词 1.0–1.8×；30 号漏网的 `ああ` 是 8.5×。
② `block_art` = 面积 ≥10% + 行数 ≥6 + 行宽离散 ≥0.6。全库只有 30 号整格和 t4 封面块
   满足；t3 韩文设定页行宽离散 0.49 被挡住——它必须保持可翻译。

②单独存在的原因：t4 封面整页字号都大，本页行高中位数被抬到约 100px，它那块只有
4.3×，单靠 ① 抓不到。
"""
from __future__ import annotations

import numpy as np

from imagesmith.config import Config
from imagesmith.core.ir import Region
from imagesmith.core.pipeline import _mark_art_flags, is_art_text


def _line(x0: int, y0: int, w: int, h: int) -> Region:
    return Region(quad=np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]],
                                np.float32), source_text="x")


def _region(x0: int, y0: int, x1: int, y1: int, widths: list[int]) -> Region:
    r = Region(quad=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32),
               source_text="x")
    r.lines = [_line(x0, y0 + i * 30, w, 24) for i, w in enumerate(widths)]
    return r


def test_big_font_ratio_flags_art() -> None:
    """30 号 `ああ`：185×221 的单行块，行高是全页中位数的 8.5 倍。"""
    img = np.zeros((1600, 1128, 3), np.uint8)
    normal = [_region(0, i * 40, 200, i * 40 + 30, [150] * 3) for i in range(6)]
    big = Region(quad=np.array([[928, -18], [1113, -18], [1113, 203], [928, 203]], np.float32),
                 source_text="ああ")
    big.lines = [Region(quad=big.quad.copy(), source_text="ああ")]
    regions = normal + [big]
    _mark_art_flags(img, regions)
    assert big.sig["fs_ratio"] > 5
    assert is_art_text(img, None, big, Config()) is False   # prob=None → 老入口仍早退
    assert is_art_text(img, np.zeros((1600, 1128), np.float32), big, Config()) is True


def test_normal_dialogue_is_not_art() -> None:
    img = np.zeros((1600, 1128, 3), np.uint8)
    regions = [_region(0, i * 40, 200, i * 40 + 30, [150, 160, 140]) for i in range(6)]
    _mark_art_flags(img, regions)
    for r in regions:
        assert r.sig["fs_ratio"] < 5
        assert not r.sig["block_art"]


def test_t3_like_table_is_not_block_art() -> None:
    """t3 那种大表格：面积够、行数够，但**行宽离散 0.49 < 0.6** → 必须保持可翻译。"""
    img = np.zeros((1122, 641, 3), np.uint8)
    r = _region(36, 124, 544, 593, [400, 420, 380, 430, 410, 390, 440, 400, 420, 380,
                                    430, 410, 390, 440, 400])
    _mark_art_flags(img, [r])
    assert r.width * r.height / (1122 * 641) > 0.10
    assert not r.sig["block_art"]


def test_cover_block_is_block_art() -> None:
    """t4 封面块：45% 面积、14 行、行宽离散 1.22（字号只有 4.3×，靠这条抓）。"""
    img = np.zeros((1600, 1204, 3), np.uint8)
    widths = [80, 300, 140, 900, 520, 200, 60, 700, 340, 160, 880, 240, 480, 120]
    r = _region(251, 720, 1241, 1602, widths)
    _mark_art_flags(img, [r])
    assert r.sig["block_art"]
    assert r.sig["fs_ratio"] < 5          # 字号判据抓不到它
    assert is_art_text(img, np.zeros((1600, 1204), np.float32), r, Config()) is True


def test_art_flag_beats_bubble_evidence() -> None:
    """t4 那块 detector 给了 det_cls=1（把封面大标题当气泡承载体），仍要判艺术字。"""
    img = np.zeros((1600, 1204, 3), np.uint8)
    widths = [80, 300, 140, 900, 520, 200, 60, 700, 340, 160, 880, 240, 480, 120]
    r = _region(251, 720, 1241, 1602, widths)
    _mark_art_flags(img, [r])
    r.sig["det_cls"] = 1
    r.in_bubble = True
    assert is_art_text(img, np.zeros((1600, 1204), np.float32), r, Config()) is True
