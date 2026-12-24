"""对齐容差的作用域：只在「整页没有气泡证据」时收紧。

背景（30 号页）
---------------------------
30 号左下画格是两块并排的横排文字（`…MEMO-RIES,` 与 `I bought the latest
romance novel!`），manga-image-translator 日志里这页是 13 个区、两块的翻译文本各自完整；我们
把它们并成一段，译出来是「留在她的记忆里，我买了最新的一本言情小说」。

成因：对齐容差 `ALIGN_TOL × 行高`。这一对框行高 29 → 容差 43.5，而实际
错位只有 31 → 判为对齐。行高受检测分辨率影响能差 30%（同一对框在
`detection_limit=1024` 下行高 19 → 容差 28.5，就分开了），拿它当唯一基数
等于让「能不能合并」取决于分辨率。

改法：容差再受「较窄那组跨度」封顶，但**只在整页没有任何气泡 label 时**启用。
19/24/29/35 的封面艺术字标题（`ぷりこねっ! ★☆よ りだいよ`，字高 130、
错位 281）必须保持宽松——收紧会把标题拆成单行，拆完不再满足 `is_sfx`
条件，反而被当正文翻成大字盖住画面（实测 kind 从 sfx 变 text）。
"""
from __future__ import annotations

import numpy as np

from imagesmith.config import Config
from imagesmith.core.ir import Region
from imagesmith.core.merge import _aligned, merge_lines


def _line(x0: int, y0: int, x1: int, y1: int, text: str) -> Region:
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return Region(quad=quad, source_text=text, prob=1.0, direction="h")


# 30 号左下两块的交界处（真实坐标）：`RIES,` 与 `I bought`
_RIES = _line(472, 1090, 528, 1119, "RIES,")
_BOUGHT = _line(421, 1118, 496, 1147, "I bought")


def test_tight_flag_only_rejects_misaligned_pair() -> None:
    # 宽松：中心差 41.5 < 43.5（1.5×行高 29）→ 判为对齐（旧行为，会合并）
    assert _aligned(_RIES, _BOUGHT, tight=False) is True
    # 收紧：容差 = min(43.5, 0.5×56=28) → 中心差 41.5、边缘差 32/51 全部超出
    assert _aligned(_RIES, _BOUGHT, tight=True) is False


def _two_blocks() -> list[Region]:
    """A 块 9 行 + B 块 4 行，坐标取自 30 号页的真实检测框。"""
    a = [(_line(463 + i % 3 * 3, 929 + i * 20, 540, 951 + i * 20, f"A{i}")) for i in range(9)]
    b = [(_line(421 + i % 2 * 5, 1118 + i * 20, 496, 1147 + i * 20, f"B{i}")) for i in range(4)]
    return a + b


def test_no_bubble_evidence_keeps_blocks_apart() -> None:
    """整页没有气泡框（pipeline 把 labels 全传 -1）→ 收紧，两块各自成区。"""
    lines = _two_blocks()
    regions = merge_lines(lines, Config(), labels=[-1] * len(lines))
    texts = [r.source_text for r in regions]
    assert len(regions) == 2, f"应当分成两块，实际 {len(texts)}: {texts}"
    assert any(t.startswith("A") for t in texts) and any(t.startswith("B") for t in texts)


def test_bubble_label_still_merges_unconditionally() -> None:
    """有气泡 label 时几何不参与（同一个泡里的断行必须整段翻），维持宽松。"""
    lines = _two_blocks()
    regions = merge_lines(lines, Config(), labels=[0] * len(lines))
    assert len(regions) == 1
