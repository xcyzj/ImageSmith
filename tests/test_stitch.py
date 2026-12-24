"""并句判据只看文字框，不看气泡框。

30 号页（`test_images/A2_黑白高对比反相/30_*.jpg`）事故
-----------------------------------------------------
左下画格里两块并排的横排文字：

    旁白块 文字框 458..545、右边台词 589..705 → gap 44 > 阈值 39（不该并）
    但两者的**气泡框**是 403..595 / 580..714，重叠 15px

气泡框来自 `label_bubbles`（白色连通域），整格一片白时比文字块大得多，于是
这一对被判成「同一句」，拼成一条文本送去翻译、再按长度比例切回。切回是猜的：
切口落在半句中间时某一块会分到空串 → 那一块静默保留原文。

manga-image-translator 的翻译阶段是严格 1:1（`manga_translator.py:1096-1120`），不存在拼一句再
切回这一步；它把断句问题交给上游 textline_merge。我们的并句只在文本几何确实
挨着时才该发生。
"""
from __future__ import annotations

import numpy as np

from imagesmith.core.ir import Region
from imagesmith.core.paragraph import stitch_groups


def _r(x0: int, y0: int, x1: int, y1: int, text: str,
       bubble: tuple[int, int, int, int] | None = None,
       direction: str = "h", trusted: bool = False) -> Region:
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return Region(quad=quad, direction=direction, source_text=text, bubble=bubble,
                  sig={"bubble_trusted": trusted})


def test_bubble_overlap_does_not_stitch_unrelated_blocks() -> None:
    """气泡框重叠、但文字框隔了 44px（> 0.45×87）→ 不许并成一句。"""
    a = _r(458, 929, 545, 1119, "EMI'S REAL FAMILY ALWAYS STAYED WITH HER IN HER MEMO- RIES,",
           bubble=(403, 904, 595, 1149))
    b = _r(589, 962, 705, 1074, "You always make such funny faces. don't you Emi?",
           bubble=(580, 954, 714, 1082))
    groups = stitch_groups([a, b])
    assert [len(g) for g in groups] == [1, 1], (
        "并句判据读了气泡框：两块是不同气泡里的不同段落，不能当一句翻"
    )


def test_adjacent_text_rects_still_stitch() -> None:
    """竖排上下紧邻（gap 5 < 0.45×行高）、同列重叠够 → 仍然并成一句。"""
    a = _r(300, 100, 340, 200, "落ち着いて…", direction="v")
    b = _r(300, 205, 340, 320, "えっと…ミサト先生", direction="v")
    groups = stitch_groups([a, b])
    assert [len(g) for g in groups] == [2]


def test_trusted_bubble_box_still_stitches_separate_balloons() -> None:
    """气泡检测器给的真气泡框可以当相邻证据（17 号那两句就是这样并起来的）。"""
    a = _r(900, 100, 1000, 260, "By the way, I think an ice cream shop opened",
           bubble=(895, 95, 1005, 265), trusted=True)
    b = _r(900, 275, 1000, 430, "I DON'T THINK IT WOULD WORK OUT WELL",
           bubble=(895, 270, 1005, 435), trusted=True)
    a.direction = b.direction = "v"
    groups = stitch_groups([a, b])
    assert [len(g) for g in groups] == [2]


def test_untrusted_bubble_box_is_ignored() -> None:
    """同样是重叠的气泡框，但来自白底连通域（trusted=False）→ 退回文字框判据。"""
    a = _r(458, 929, 545, 1119, "EMI'S REAL FAMILY ALWAYS STAYED WITH HER",
           bubble=(403, 904, 595, 1149), trusted=False)
    b = _r(589, 962, 705, 1074, "You always make such funny faces.",
           bubble=(580, 954, 714, 1082), trusted=False)
    assert [len(g) for g in stitch_groups([a, b])] == [1, 1]
