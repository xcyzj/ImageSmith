"""大字行不与正文行合并（仅无气泡框的页）。

30 号（`test_images/A2_黑白高对比反相/30_*.jpg`）事故
-----------------------------------------------------
那块 20 行的区域里混着两类字：

    台词  'REMILIA-' / 'TAN WAS' / … / 'ALL!'        行高 25–29（0.7–1.1× 本页中位数）
    艺术字 'ああ'(344px, 13.2×) / 'EMI'(120px) / 'んおああ'(160px) / 'OSHI!'(117px)

几何链式合并不区分这两类，于是 20 行并成一块；整块判 arttext 之后**台词也不翻了**。
两类字的行高完全不重叠（1.1× 与 2.0× 之间有空档），所以按行高分类、禁止跨类合并。

为什么只在无气泡页生效：有气泡框的页由 label/气泡框隔开；且 t4 封面靠
`block_art` 整块保留原文，按行高拆碎反而会让封面出现一堆中文小块。
"""
from __future__ import annotations

import numpy as np

from imagesmith.config import Config
from imagesmith.core.ir import Region
from imagesmith.core.merge import merge_lines


def _line(x0: int, y0: int, x1: int, y1: int, ratio: float) -> Region:
    r = Region(quad=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32),
               source_text="x")
    r.sig["line_ratio"] = ratio
    return r


def test_big_line_does_not_merge_with_text_line() -> None:
    """无气泡页：8× 的大字行与 1× 的正文行相邻，也不许并成一段。"""
    lines = [_line(100, 100, 200, 130, 1.0), _line(100, 140, 240, 330, 8.0)]
    assert len(merge_lines(lines, Config(), labels=[-1, -1])) == 2


def test_same_class_still_merges() -> None:
    """同类（都是正文）照旧合并，不受这条闸门影响。"""
    lines = [_line(100, 100, 200, 130, 1.0), _line(100, 140, 200, 170, 1.1)]
    assert len(merge_lines(lines, Config(), labels=[-1, -1])) == 1


def test_gate_inactive_when_bubble_evidence_exists() -> None:
    """有气泡 label 时几何不参与（同一个泡里的断行必须整段翻）。"""
    lines = [_line(100, 100, 200, 130, 1.0), _line(100, 140, 240, 330, 8.0)]
    assert len(merge_lines(lines, Config(), labels=[0, 0])) == 1
