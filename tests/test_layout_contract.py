"""布局判据的「契约测试」：不再靠 36 页真译 + 肉眼看，几毫秒锁住行为。

为什么要有这一层
----------------
2026-11 修掉的一批 bug，几乎全是**判据写错**，而不是算法不对：
- 行级去重先用 IoU（短框被长框包住时只有 0.3）→ 漏掉；再用前缀（`KNC` vs `KNOCKS`
  第 3 个字符读错就不是前缀）→ 又漏；最后才落到「包含度 + 相似度」。
- 对齐闸门写了「两两 / 组级 / 同实例」三处，少一处罚不掉（12 号两个泡共用一个检测框）。
- 字色采样「取最远 30% 再中位」被白描边带偏 → 白字压在紫框上；实测两簇法才对。
- `_inner_stats` / `_textured` 从整页改成窗口内计算，必须证明**结果完全一致**。

这些判据全部是纯函数，喂合成数据就能测，**不需要模型、不需要图片**。
真实几何的回归在 `test_merge_regression.py`（快照重放），这里只锁“规则本身”。

⚠️ 这里的断言都对应**已确认的意图**（注释里写了为什么）。改判据前先确认意图是否变了。
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from imagesmith.config import Config
from imagesmith.core import merge as M
from imagesmith.core.ir import Region
from imagesmith.core.pipeline import _rect_hit
from imagesmith.layout import render as R
from imagesmith.models import signals as S


# ---------------------------------------------------------------- 构造小工具

def _quad(x0: float, y0: float, x1: float, y1: float, angle: float = 0.0) -> np.ndarray:
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    if angle:
        c = pts.mean(0)
        th = np.radians(angle)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
        pts = (pts - c) @ rot.T + c
    return pts


def _region(x0, y0, x1, y1, text="あ", *, angle=0.0, direction="h") -> Region:
    return Region(quad=_quad(x0, y0, x1, y1, angle), source_text=text, direction=direction)


# ---------------------------------------------------------------- 行级去重

@pytest.mark.parametrize("a,b,expected", [
    ("KNC", "KNOCKS", True),        # 12 号：同一行两次检测，第 3 字符读错
    ("ME O", "ME OFF MY", True),    # 12 号：短框是长框的前缀
    ("FEE", "FEET!!!", True),       # 12 号
    ("これは台詞", "これは台詞です", True),
    ("YOU REALLY", "LOOK GOOD", False),   # 真不同的两行，不许误删
])
def test_similar_只认同一行的两次识别(a, b, expected):
    assert M._similar(a, b) is expected


def test_dedupe_短框被长框包住时按包含度而不是IoU():
    """短框完全被长框包住时，IoU 会被“长框更大”稀释到 0.35 以下而漏判；
    包含度（交面积/较小框面积）恒为 1.0。12 号区7「the」⊂「the cult」就是这一类。"""
    short = _region(0, 0, 40, 20, "the")
    long_ = _region(0, 0, 140, 20, "the cult")
    assert M._iou(short.rect, long_.rect) < 0.35        # 旧的 IoU 判据会漏掉它
    assert M._contain(short.rect, long_.rect) == 1.0    # 现判据能抓到
    out = M._dedupe_lines([short, long_])
    assert len(out) == 1
    assert out[0].source_text == "the cult"             # 保留覆盖更全的那行


def test_dedupe_12号KNC对_包含度与相似度都要满足():
    """12 号实测：IoU 0.416（> 0.35 才发现不了问题），但文本是同一行的两次识别。"""
    short = _region(179, 437, 267, 502, "KNC")
    long_ = _region(183, 442, 367, 498, "KNOCKS")
    assert M._contain(short.rect, long_.rect) > 0.6
    assert M._similar("KNC", "KNOCKS") is True          # 不是前缀，前缀判据会漏
    out = M._dedupe_lines([short, long_])
    assert [l.source_text for l in out] == ["KNOCKS"]


def test_dedupe_只是部分重叠且内容不同时不删():
    a = _region(0, 0, 100, 40, "今日は晴れ")
    b = _region(60, 0, 160, 40, "HELLO WORLD")
    assert M._contain(a.rect, b.rect) < 0.6             # 包含度不够 → 不进入去重判断
    assert len(M._dedupe_lines([a, b])) == 2


def test_dedupe_已知弱点_中文相似度阈值偏松():
    """记录现状（不是期望行为）：difflib 对中文的相似度天然偏高，
    「今日は晴れ」vs「明日は雨だ」= 0.40，正好落在阈值上被判为“同一行”。

    只有两框**几乎完全重合**（包含度 >0.6）时才会走到这一步，实际影响低；
    但将来若出现“中文行被误删”，先从这里查。要改就得重新定标阈值，
    并跑 merge 回归确认不误伤 KNC 那类真重复。
    """
    assert M._similar("今日は晴れ", "明日は雨だ") is True   # 现状：判为同一行（偏松）


# ---------------------------------------------------------------- 对齐闸门

def test_aligned_同列堆叠可以合_并列错位不可以():
    a = _region(0, 0, 200, 30, "一行")
    b = _region(0, 40, 200, 70, "二行")
    c = _region(210, 40, 410, 70, "错位")
    assert M._aligned(a, b) is True
    assert M._aligned(a, c) is False


# ---------------------------------------------------------------- 斜排角度

def test_line_angle_取长边方向():
    assert abs(M._line_angle(_quad(0, 0, 100, 30))) < 1e-6
    assert round(M._line_angle(_quad(100, 100, 300, 130, -17)), 1) == pytest.approx(-17.0, abs=0.5)


def test_group_angle_三个边界():
    """水平→0；细长组一致→保留；单字方框方向是噪声→0（24 号「お」实测 10.1°）。"""
    flat = [_region(100, 100, 300, 125, "テスト"), _region(100, 130, 300, 155, "テスト")]
    assert M._group_angle(flat) == 0.0

    tilted = [_region(100, 100, 300, 125, "テスト", angle=-17),
              _region(120, 130, 320, 155, "テスト", angle=-17)]
    assert round(M._group_angle(tilted), 1) == pytest.approx(-17.0, abs=1.0)

    single_square = [_region(100, 100, 141, 143, "お")]
    assert M._group_angle(single_square) == 0.0


# ---------------------------------------------------------------- 字色

def test_ink_color_浅底采样到白时改黑():
    """17 号紫框：原文黑字+白描边，采样把白边当字色，渲染成白字压紫底（看不清）。"""
    img = np.full((80, 80, 3), 235, np.uint8)
    reg = _region(5, 5, 75, 75, "x")
    reg.fg_color = (255, 255, 255)          # BGR：白
    reg.bg_color = (235, 235, 235)          # 浅灰底
    assert R._ink_color(img, reg, Config()) == (0, 0, 0)


def test_ink_color_有对比时保留原文颜色():
    """红字压浅底（灰度差足够）不该被改成黑白。"""
    img = np.full((80, 80, 3), 220, np.uint8)
    reg = _region(5, 5, 75, 75, "x")
    reg.fg_color = (40, 40, 200)            # BGR → RGB (200,40,40) 红
    reg.bg_color = (220, 220, 220)
    assert R._ink_color(img, reg, Config()) == (200, 40, 40)


# ---------------------------------------------------------------- 纹理判据

def test_textured_环干净就判干净_环脏且框内暗才判纹理():
    h = w = 240
    glyph = np.zeros((h, w), bool)
    clean = np.full((h, w), 255, np.float32)

    busy = np.full((h, w), 120, np.float32)   # 环（框外 8px）是深灰
    busy[70:170, 70:170] = 30                 # 框内更暗 → 中调/暗占比超标

    assert S._textured(clean, glyph, [(70, 70, 170, 170)], h, w) is False
    assert S._textured(busy, glyph, [(70, 70, 170, 170)], h, w) is True


# ---------------------------------------------------------------- 窗口化等价

def test_inner_stats_窗口版与整页手算完全一致():
    """15 号 338ms → 138ms 的窗口化改动，必须逐位等价，不能只是“差不多”。"""
    h = w = 200
    gray = np.full((h, w), 210, np.float32)
    gray[80:120, 80:120] = 150
    mask = np.zeros((h, w), np.uint8)
    mask[55:145, 55:145] = 255
    excl = np.zeros((h, w), bool)

    bright, m_std, n_inner, n_total, dark = S._inner_stats(gray, gray, mask, excl, erode=7)

    # 整页手算（改动前的实现语义）
    core = cv2.erode((mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inner = core & ~excl
    vals = gray[inner]
    assert n_inner == int(inner.sum())
    assert n_total == int((mask > 0).sum())
    assert bright == pytest.approx(float((vals >= 200).mean()), abs=1e-9)
    assert m_std == pytest.approx(float(vals.std()), abs=1e-9)
    assert dark == pytest.approx(float((vals <= 60).mean()), abs=1e-9)


# ---------------------------------------------------------------- 重叠路径的矩形判据

def test_rect_hit_相交才算_相切不算():
    assert _rect_hit((0, 0, 10, 10), (5, 5, 20, 20)) is True
    assert _rect_hit((0, 0, 10, 10), (20, 20, 30, 30)) is False
    assert _rect_hit((0, 0, 10, 10), (10, 0, 20, 10)) is False   # 边贴边，无面积交集
