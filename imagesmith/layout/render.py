"""排版：把译文写回气泡。

首版是"能看"的实现，P1 会移植上游 MMT 的 text_render 算法。已经做了
上游两个最关键的决定（不这么做就会翻车）：

1. **排版框用气泡而不是文字框**——否则字号被行框卡死，竖排直接冲出气泡。
2. **字号是二分查找出来的**，不是按行框估的；竖排列数从右往左排。
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import Config
from ..thresholds import (BLOCK_PAD_RATIO as _BLOCK_PAD_RATIO,
                          SHAPE_INSET as _SHAPE_INSET,
                          STROKE_CONTRAST as _STROKE_CONTRAST,
                          STROKE_RATIO as _STROKE_RATIO)
from ..core.ir import Page, Region

log = logging.getLogger("imagesmith.render")

_FONT_CANDIDATES = {
    "win32": [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/YuGothR.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ],
    "linux": [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    ],
    "darwin": ["/System/Library/Fonts/PingFang.ttc"],
}

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def resolve_font(cfg: Config) -> str:
    if cfg.font_path and Path(cfg.font_path).is_file():
        return cfg.font_path
    import sys

    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        d = base / "assets" / "fonts"
        if d.is_dir():
            # 目录里可能同时放多个字重（思源黑体 SC 常见 7 档）。正文用 Medium：
            # 比 Regular 厚、比 Bold 稳，小字号最清楚。按偏好顺序挑，
            # 其余字重留着给「按角色分字重」用（见 HY/待办/10）。
            files = [p for p in d.iterdir()
                     if p.suffix.lower() in (".ttf", ".otf", ".ttc")]
            for want in ("medium", "regular", "normal", "light", "bold"):
                for p in sorted(files):
                    if want in p.name.lower():
                        return str(p)
            if files:
                return str(sorted(files)[0])
    for p in _FONT_CANDIDATES.get(sys.platform, []) + _FONT_CANDIDATES["linux"]:
        if Path(p).is_file():
            return p
    raise FileNotFoundError("no CJK font found; set config.font_path or put a font in assets/fonts/")


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    return draw.textlength(text, font=font)


# 不能出现在行首/列首的字符（避头尾）。这里只做"挂"（允许一个字吊在上一行尾），
# 不做出现在行尾的句读（避尾）——那需要整段重排，收益小于风险。
_NO_LINE_START = "、。，．,.!?！？：；;:）)」』】〉》…ー〜～"

# 竖排标点：横排字形在竖排里会"躺横"、位置也不对（全角「！」的墨迹在格子左侧，
# 看着像左对齐）。Unicode 有一整套 **Vertical Forms**（U+FE10–FE19 / U+FE30–FE4F），
# 字形自带到竖排该有的位置（如 ︒ 的墨迹就在格子右上），换过去即可。
# 表取自 MMT `rendering/text_render.py::CJK_H2V`，只去掉重复项，并把省略号映射到
# `︙`(U+FE19)——`⋮`(U+22EE) 在思源黑体里没有字形（实测），落到 U+FE19 更保险。
_H2V = {
    "‥": "︰",
    "—": "︱", "―": "︱", "–": "︲", "-": "︲", "−": "︲",
    "(": "︵", ")": "︶", "（": "︵", "）": "︶",
    "{": "︷", "}": "︸", "〔": "︹", "〕": "︺",
    "【": "︻", "】": "︼", "《": "︽", "》": "︾",
    "〈": "︿", "〉": "﹀", "[": "﹇", "]": "﹈",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄",
    "…": "︙", "⋯": "︙", "⋮": "︙",
    "~": "︴", "〜": "︴", "～": "︴", "〰": "︴",
    "!": "︕", "！": "︕", "¡": "︕",
    "?": "︖", "？": "︖", "¿": "︖",
    ".": "︒", "。": "︒", ";": "︔", "；": "︔",
    ":": "︓", "：": "︓", ",": "︐", "，": "︐", "、": "︑", "｡": "︒", "､": "︐",
}
# 需要整体旋转 90° 的：长音符「ー」在竖排里要写成竖线，字体没有对应的竖排字形。
_V_ROTATE = set("ー")


# 竖排里**保持字形自带位置**（右上）的：句号、逗号、顿号 —— 中文竖排的句读惯例。
# 其余竖排符号（！？…—～：；）要按墨迹居中：︕ 的墨迹本来贴在格子右侧，
# 不居中就会读成"右对齐"（用户 2026-11-16 指出：同一个 ！ 有的居中有的偏左）。
# 默认：句读（。，、）保留字形自带的**右上**位置 —— 用户 2026-11-16 17:22 试过
# 全居中后判定"感觉一般"，改回 v17 观感。`HY_V_CENTER_ALL=1` 可切到全居中 A/B。
_V_KEEP_POS: set[str] = set() if os.environ.get("HY_V_CENTER_ALL") else {"︒", "︐", "︑"}


_INK_OFF: dict[tuple[int, str], tuple[float, float]] = {}


def _ink_offset(font, ch: str) -> tuple[float, float]:
    """字形墨迹中心相对 (anchor="la") 锚点的偏移，按 (字体, 字) 缓存。

    不能用 `font.getbbox()`：它给的是**排版框**（按步进/行高算），不是墨迹框。
    实测 `︕` 用 getbbox 居中后仍偏右 10px、`︴` 偏左 20px，所以这里直接渲染
    一次量墨迹（每个字形只算一次，页内唯一符号也就十来个）。
    """
    key = (id(font), ch)
    hit = _INK_OFF.get(key)
    if hit is not None:
        return hit
    size = int(getattr(font, "size", 24))
    pad = size
    tmp = Image.new("L", (size * 3, size * 3), 255)
    ImageDraw.Draw(tmp).text((pad, pad), ch, font=font, anchor="la", fill=0)
    a = np.array(tmp)
    ys, xs = np.where(a < 128)
    off = (0.0, 0.0) if not len(xs) else (
        (xs.min() + xs.max()) / 2.0 - pad, (ys.min() + ys.max()) / 2.0 - pad)
    _INK_OFF[key] = off
    return off


def _draw_centered_ink(draw, cx: float, cy: float, ch: str, font, fill, text_kw) -> None:
    """把字的**墨迹中心**对到格子中心。

    `anchor="mm"` 是按**步进宽**居中（全角字的 em 中心），而竖排专用字形的墨迹
    并不在 em 中心（︕ 在右侧、︴ 在左侧），所以看起来像对齐错了。
    """
    ox, oy = _ink_offset(font, ch)
    draw.text((cx - ox, cy - oy), ch, font=font, anchor="la", fill=fill, **text_kw)


# 竖排里「！！」「！？」这类**两个符号挤一格**（縦中横 / tate-chu-yoko）：
# 原图常见（19 号「悪いっ!!」就是半角双叹号占一格）。做法是把一对符号换成
# 一个私有区占位符，让它只算**一格**——这样列拆分、字号适配、避头尾全都不用改，
# 绘制时再把占位符展开成两个半角字形并排。
_PAIR_CHARS = "！？!?"
_PAIR_BASE = 0xE010
_PAIR_REV: dict[str, str] = {}


def _pair_punct(text: str) -> str:
    """把相邻的两个 ！？ 合成一个占位符（竖排专用，横向排版不调用）。"""
    out: list[str] = []
    i = 0
    while i < len(text):
        if i + 1 < len(text) and text[i] in _PAIR_CHARS and text[i + 1] in _PAIR_CHARS:
            key = text[i] + text[i + 1]
            ph = next((k for k, v in _PAIR_REV.items() if v == key), None)
            if ph is None:
                ph = chr(_PAIR_BASE + len(_PAIR_REV))
                _PAIR_REV[ph] = key
            out.append(ph)
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


_HALF = {"！": "!", "？": "?", "!": "!", "?": "?"}


def _draw_pair(draw, cx: float, cy: float, pair: str, font, fill,
               text_kw, cell: float) -> None:
    """一格画两个半角符号（各占约半格宽），保持墨迹居中。"""
    a, b = (_HALF.get(c, c) for c in pair)
    off = max(2.0, cell * 0.24)
    _draw_centered_ink(draw, cx - off, cy, a, font, fill, text_kw)
    _draw_centered_ink(draw, cx + off, cy, b, font, fill, text_kw)


def _vform(ch: str) -> tuple[str, int]:
    """竖排单字 → (要画的字, 旋转角度)。找不到竖排字形就原样画。"""
    if ch in _V_ROTATE:
        return ch, 90
    return _H2V.get(ch, ch), 0


def _paste_rotated(img, cx: float, cy: float, ch: str, font, fill,
                   stroke_w: int = 0, stroke_fill=None, angle: int = 90) -> None:
    """把单字旋转后贴回画布（PIL 的 draw.text 不能旋转字形）。"""
    from PIL import Image as _Image

    size = int(getattr(font, "size", 24)) * 2 + 8
    tmp = _Image.new("RGBA", (size, size), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    kw = {"stroke_width": stroke_w, "stroke_fill": stroke_fill} if stroke_w else {}
    td.text((size / 2, size / 2), ch, font=font, anchor="mm", fill=fill, **kw)
    tmp = tmp.rotate(angle, resample=_Image.BICUBIC, expand=False)
    img.paste(tmp, (int(cx - size / 2), int(cy - size / 2)), tmp)


def _wrap_horizontal(draw, text: str, font, maxw: float) -> list[str]:
    return _wrap_widths(draw, text, font, [], maxw)


def _wrap_widths(draw, text: str, font, widths: list[float], default: float) -> list[str]:
    """按「逐行可用宽度」换行：第 i 行的上限 = widths[i]，超出列表用 default。

    这是 MTT `text_render_eng.py::layout_lines_aligncenter` 的思路（行宽由气泡
    在该行的实际宽度长出来，不是固定框宽）。用 `_wrap_shaped` 驱动时，
    靠近弧顶的行短、中段的行长，同样的面积能塞下更大的字。
    """
    lines: list[str] = []
    cur = ""
    for ch in text:
        maxw = widths[len(lines)] if len(lines) < len(widths) else default
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if ch in _NO_LINE_START and cur:
            # 避头尾：标点不能起行，跟着上一行走。但**不能无条件挂**——上一行
            # 已经满时硬挂会直接顶出框（17 号「提升。」在 69px 框里挂出 18px，
            # 占框宽 26%，比换行难看）。挂不下就把上一行末字一起推到下一行
            # （追い出し），保证每行仍 ≤ maxw。
            if _text_width(draw, cur + ch, font) <= maxw:
                cur += ch
            elif len(cur) > 1:
                lines.append(cur[:-1])
                cur = cur[-1] + ch
            else:
                cur += ch          # 单字行无字可推，只能轻微出框
            continue
        if _text_width(draw, cur + ch, font) <= maxw or not cur:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines or [""]


def _block_top(region, box, block_h: float) -> float:
    """块顶 y：先按框居中，再按原文位置滑一段（与 `plan()` 完全同一口径）。"""
    bx0, by0, bx1, by1 = box
    bh = by1 - by0
    ty = by0 + (bh - block_h) / 2.0
    if region is None:
        return ty
    ry0, ry1 = region.rect[1], region.rect[3]
    slack = max(0.0, (bh - block_h) / 2.0)
    shift = (ry0 + ry1) / 2.0 - (by0 + bh / 2.0)
    return ty + max(-slack, min(slack, shift))


def _wrap_shaped(draw, text: str, font, box, shape_mask, lh: float,
                 region=None, rounds: int = 3) -> list[str] | None:
    """形状驱动换行（MTT 第一层）：每行的宽度上限 = 气泡在该行那一带的可用段。

    迭代三次：先按框宽断行 → 量出每行所在带的段宽 → 用段宽重排 → 再量。
    行数变化会带动块高与带位置，所以要重来；三次内基本稳定（行数一次就收敛）。
    返回 None = 块高已超过框高（放不下），交给字号二分继续往下试。
    """
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    lines = _wrap_widths(draw, text, font, [], bw)
    for _ in range(rounds):
        total = len(lines) * lh
        if total > bh:
            return None
        ty = _block_top(region, box, total)
        widths: list[float] = []
        clean = True
        for ln in lines:
            sa, sb = _shape_span(shape_mask, ty, ty + lh, bx0, bx1,
                                 vertical=False, fallback=(bx0, bx1))
            widths.append(max(8.0, sb - sa))
            if _text_width(draw, ln, font) > (sb - sa) + 1:
                clean = False
            ty += lh
        if clean:
            return lines
        lines = _wrap_widths(draw, text, font, widths, bw)
    return lines


def _columns_vertical(text: str, size: int, maxh: float, spacing: float) -> tuple[list[str], float]:
    step = size * spacing
    per_col = max(1, int(maxh // step))
    n = -(-len(text) // per_col)          # 需要几列
    # 均分：11 个字、每列最多 5 个 → 不要 5/5/1，要 4/4/3，否则最后一列只剩一个字很难看
    per_col = -(-len(text) // max(1, n))
    cols = [text[i : i + per_col] for i in range(0, len(text), per_col)] or [""]
    # 避头尾（竖排）：列首不能是句读，拽回上一列末尾
    for ci in range(1, len(cols)):
        while cols[ci] and cols[ci][0] in _NO_LINE_START:
            cols[ci - 1] += cols[ci][0]
            cols[ci] = cols[ci][1:]
    cols = [c for c in cols if c]
    return cols, step


def _fits(draw, text: str, size: int, maxw: float, maxh: float, vertical: bool, spacing: float,
          shape_mask=None, box=None, region=None, use_shaped: bool = False,
          stroke: bool = False) -> bool:
    font = _font(_FONT_PATH[0], size) if _FONT_PATH else None
    if font is None:
        return False
    if vertical:
        cols, step = _columns_vertical(text, size, maxh, spacing)
        # 严格判定：总列宽不超框宽，每列高度不超框高（带一点容差会直接冲出气泡）
        sw = 2 * _stroke_px(size, stroke,                       # 描边往两侧各扩 sw/2
                            int(getattr(region, "halo_px", 0) or 0),
                            float(getattr(region, "orig_fs", 0) or 0))
        return (len(cols) * step + sw <= maxw
                and all(len(c) * step + sw <= maxh for c in cols))
    if use_shaped and shape_mask is not None and box is not None:
        # 形状驱动换行（MTT 第一层）：每行宽度上限取气泡在该行的段宽，
        # 而不是整块共用一个框宽——椭圆中段的行能写满、弧顶的行自动变短。
        lines = _wrap_shaped(draw, text, font, box, shape_mask, size * spacing, region=region)
        if lines is None:
            return False
    else:
        lines = _wrap_horizontal(draw, text, font, maxw)
    sw = 2 * _stroke_px(size, stroke,
                        int(getattr(region, "halo_px", 0) or 0),
                        float(getattr(region, "orig_fs", 0) or 0))
    if len(lines) * size * spacing + sw > maxh:
        return False
    # 逐行校验「这一行真的放得进它所在那一带的可用段」。
    # 只验高度是不够的：`bubble_mask` 在部分页是**字形掩码**（有空洞），
    # `_shape_span` 的可用段会明显窄于外接框（17 号区4 实测 27px vs 框宽 124px），
    # 字号按框宽选出来就会让每行顶到段外，绘制时被 tx_ clamp 夹成左对齐并溢出。
    if shape_mask is None or box is None:
        return True
    bx0, by0, bx1, by1 = box
    lh = size * spacing
    ty = _block_top(region, box, len(lines) * lh)
    for ln in lines:
        sa, sb = _shape_span(shape_mask, ty, ty + lh, bx0, bx1,
                            vertical=False, fallback=(bx0, bx1))
        if _text_width(draw, ln, font) + sw > (sb - sa) - 1:
            return False
        ty += lh
    return True


def _fit_one(draw, text: str, maxw: float, maxh: float, vertical: bool, cfg: Config,
             shape_mask, box, region, use_shaped: bool, stroke: bool = False) -> int:
    lo, hi = int(cfg.font_size_min), int(cfg.font_size_max)
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(draw, text, mid, maxw, maxh, vertical, cfg.line_spacing,
                 shape_mask=shape_mask, box=box, region=region,
                 use_shaped=use_shaped, stroke=stroke):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    # 二分只在"判定随字号单调"时成立；而换行数会随字号跳变，`_fits` 因此有空洞
    # （18 区0 实测：36px 折 4 行放不下，38/40px 折 5 行反而放得下）。二分会在
    # 空洞处提前收敛，把字号白白压小。拿到候选后向上扫一段取真正可行的最大值。
    for s in range(best + 1, min(int(cfg.font_size_max), best + 24) + 1):
        if _fits(draw, text, s, maxw, maxh, vertical, cfg.line_spacing,
                 shape_mask=shape_mask, box=box, region=region,
                 use_shaped=use_shaped, stroke=stroke):
            best = s
    return best


def fit_font_size(draw, text: str, maxw: float, maxh: float, vertical: bool, cfg: Config,
                  shape_mask=None, box=None, region=None, stroke: bool = False) -> int:
    """两种换行各算一次，**取字号大的那个**（平局保留旧的整块换行）。

    形状驱动换行能让椭圆中段吃满宽度（18 区0 21→40px），但也会让窄条气泡的
    首行变短、行数增加，反而把字号压小（17 区1 20→12px）。既然两种都合法，
    就按"字号大者胜"选，保证相对 v14 只赚不亏、且都不出泡。
    """
    flat = _fit_one(draw, text, maxw, maxh, vertical, cfg, shape_mask, box, region, False,
                    stroke)
    shaped = flat
    if not vertical and shape_mask is not None and box is not None:
        shaped = _fit_one(draw, text, maxw, maxh, vertical, cfg, shape_mask, box, region, True,
                          stroke)
    if region is not None:
        region._wrap_shaped = shaped > flat
    return max(flat, shaped)


_FONT_PATH: list[str] = []


def _ink_color(img: np.ndarray, region: Region, cfg: Config) -> tuple[int, int, int]:
    """字色：手动指定 > 原文采样色 > 底色二选一兜底。

    采样色让灰字/深蓝字这类"原文本来就不是纯黑白"的字保住自己的颜色；
    采样失败（小字/概率图缺失）时回退旧的按底色亮度二选一。
    """
    if cfg.font_color is not None:
        return tuple(cfg.font_color)  # type: ignore[return-value]
    fg = region.fg_color
    if fg is not None:
        # 采样色是 cv2 域的 BGR（onnx_ocr._sample_colors 用 cv2 中位采样），
        # PIL 画字要 RGB——不转的话红字变蓝字、棕字变蓝字（35#06 实测）。
        # 黑/白两色 BGR=RGB，所以黑白页从来没暴露过这个 bug。
        rgb = tuple(int(c) for c in reversed(fg))
        # 对比兜底：原文字色若与底色灰度差 < 70（白字压浅底、浅蓝压浅灰），
        # 忠实还原只会得到看不清的字 —— 改按底色二选一，保证能读。
        bg = region.bg_color
        if bg is not None:
            ig = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            bgg = 0.299 * float(bg[2]) + 0.587 * float(bg[1]) + 0.114 * float(bg[0])
            if abs(ig - bgg) < _STROKE_CONTRAST:
                return (0, 0, 0) if bgg > 127 else (255, 255, 255)
        return rgb
    x0, y0, x1, y1 = region.bubble or region.rect
    roi = img[max(0, y0) : y1, max(0, x0) : x1]
    if roi.size == 0:
        return (0, 0, 0)
    bg = float(np.median(roi))
    return (0, 0, 0) if bg > 127 else (255, 255, 255)


def _carve(box, holes):
    """从 box 里挖掉 holes（嵌套气泡），返回剩下面积最大的矩形。

    嵌套气泡（大气泡里套一个小气泡）如果不挖，外层的译文会压在内层的译文上。
    只做"沿洞的四条边切一刀、取最大块"，不做通用多边形空洞。
    """
    if not holes:
        return box
    x0, y0, x1, y1 = box
    cands = [(x0, y0, x1, y1)]
    for hx0, hy0, hx1, hy1 in holes:
        nxt = []
        for c in cands:
            cx0, cy0, cx1, cy1 = c
            if hx1 <= cx0 or hx0 >= cx1 or hy1 <= cy0 or hy0 >= cy1:
                nxt.append(c)
                continue
            if hy0 > cy0:
                nxt.append((cx0, cy0, cx1, min(cy1, hy0)))
            if hy1 < cy1:
                nxt.append((cx0, max(cy0, hy1), cx1, cy1))
            if hx0 > cx0:
                nxt.append((cx0, cy0, min(cx1, hx0), cy1))
            if hx1 < cx1:
                nxt.append((max(cx0, hx1), cy0, cx1, cy1))
        cands = nxt
    if not cands:
        return box
    return max(cands, key=lambda c: max(0, c[2] - c[0]) * max(0, c[3] - c[1]))


def _safe_box(region, holes=None, shape_mask=None) -> tuple[float, float, float, float]:
    """渲染安全区 = 气泡内接框 ∩ 文字块外扩框。

    这一条是"文字永远在框中、永不压到别的气泡上"的结构性保证：
    - 气泡内接框决定"能写多大"，用连通域填充率近似椭圆内切；
    - 文字块外扩框兜底——气泡要是判歪了（比如连到版面留白），也不会写到画面别处。

    2026-11-15：有 Koharu 实例 mask（region.bubble_mask，signals.assign 已挂上）
    时改用 **mask 在气泡框内的实际外接矩形** 代替 0.70 系数的保守内接框。
    依据：MMT `rendering/__init__.py::resize_regions_to_font_size` 是让文字块
    适配原区域形状，而我们此前一律按最保守的内接矩形缩字。边界来自 mask 本身，
    不引入任何新倍率；mask 缺失/过小则原路径不变（保证回归）。
    """
    x0, y0, x1, y1 = region.bubble or region.rect
    fill = getattr(region, "bubble_fill", 1.0) or 1.0
    # 白色连通域的 fill：正椭圆 ≈ 0.785，矩形 ≈ 1.0。矩形内缩按开方算，
    # 对高瘦椭圆会留下四个角，字就压到弧线上了（4.png 的相切气泡最明显），
    # 所以椭圆按内接矩形取 0.70（0.70²+0.70² < 1），越接近矩形越放宽。
    ramp = min(1.0, max(0.0, (fill - 0.785) / 0.215))
    f = 0.70 + 0.25 * ramp
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) / 2.0 * f, (y1 - y0) / 2.0 * f
    px = max(3, int(hw * 0.12))
    py = max(3, int(hh * 0.12))
    bx0, by0, bx1, by1 = cx - hw + px, cy - hh + py, cx + hw - px, cy + hh - py

    # 形状优先：mask 的实际外接比"按填充率估的椭圆内接"更贴气泡，也更大
    # （椭圆中部宽于内接矩形）。仍在同一 bubble/rect 范围内取，绝不越出原框。
    if shape_mask is not None:
        mh, mw = shape_mask.shape[:2]
        sx0, sy0 = max(0, int(x0)), max(0, int(y0))
        sx1, sy1 = min(mw, int(x1)), min(mh, int(y1))
        if sx1 > sx0 and sy1 > sy0:
            sub = shape_mask[sy0:sy1, sx0:sx1] > 0
            ys, xs = np.where(sub)
            if len(xs) and (int(xs.max()) - int(xs.min())) >= 8 \
                    and (int(ys.max()) - int(ys.min())) >= 8:
                mbx0 = sx0 + int(xs.min()) + px
                mby0 = sy0 + int(ys.min()) + py
                mbx1 = sx0 + int(xs.max()) + 1 - px
                mby1 = sy0 + int(ys.max()) + 1 - py
                if mbx1 > mbx0 and mby1 > mby0:
                    # 2026-11-16（B 方案）：mask 只给「形状」，文字块还要留在
                    # **宽的那一段**里。直接用 mask 外接框会让块顶到椭圆弧顶，
                    # 而字号按"每一行都要塞进它那一带"来算 → 最窄的弧顶带
                    # 决定整泡字号（18 区0 实测 21px 起不来）。
                    # MTT 正好相反：字号只看原文/译文长度，形状只在
                    # `layout_lines_aligncenter` 里判行端点（`rendering/` 264-410、
                    # `text_render_eng.py:158`）—— 形状不参与字号。
                    # 系数取 mask **自身在 bbox 内的紧凑度**：矩形泡 ≈1.00 → 不动；
                    # 椭圆 ≈0.785 → 收 0.86（块落在椭圆宽度 ≥90% 的中段）。
                    # 不能用 bubble_fill（白色连通域）算：17 号矩形泡的 fill 只有
                    # 0.82，会被误收，字号从 20 掉到 12（实测）。
                    area = (mbx1 - mbx0) * (mby1 - mby0)
                    mfill = float(sub.sum()) / max(1, area)
                    mramp = min(1.0, max(0.0, (mfill - 0.785) / 0.215))
                    fm = 0.86 + 0.14 * mramp
                    ccx, ccy = (mbx0 + mbx1) / 2.0, (mby0 + mby1) / 2.0
                    ehw, ehh = (mbx1 - mbx0) / 2.0 * fm, (mby1 - mby0) / 2.0 * fm
                    nb = (ccx - ehw, ccy - ehh, ccx + ehw, ccy + ehh)
                    if nb[2] - nb[0] >= 8 and nb[3] - nb[1] >= 8:
                        bx0, by0, bx1, by1 = nb

    rx0, ry0, rx1, ry1 = region.rect
    dx = max(6, int((rx1 - rx0) * 0.18))
    dy = max(6, int((ry1 - ry0) * 0.18))
    ix0, iy0 = max(bx0, rx0 - dx), max(by0, ry0 - dy)
    ix1, iy1 = min(bx1, rx1 + dx), min(by1, ry1 + dy)
    if ix1 - ix0 < 8 or iy1 - iy0 < 8:      # 交集太小说明判断不可靠，退回气泡框
        box = (bx0, by0, bx1, by1)
    else:
        box = (ix0, iy0, ix1, iy1)

    return _carve(box, holes)


def _is_cjk(text: str, frac: float = 0.6) -> bool:
    chars = [c for c in text if c.strip()]
    if not chars:
        return False
    cjk = sum(1 for c in chars if "\u3400" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff")
    return cjk / len(chars) >= frac


def _patch_ok(gray: np.ndarray, cx: float, cy: float, hw: float, hh: float, dark_ink: bool) -> bool:
    """字格中心这一小块是不是"能落字"的背景。

    气泡的形状不总是椭圆：相切的两个气泡在颈部会突然收窄，矩形内缩框必然探出去。
    与其去拟合形状，不如直接看原图——黑字要压在浅色上，白字要压在深色上。
    """
    x0 = int(max(0, cx - hw * 0.5))
    x1 = int(min(gray.shape[1], cx + hw * 0.5 + 1))
    y0 = int(max(0, cy - hh * 0.5))
    y1 = int(min(gray.shape[0], cy + hh * 0.5 + 1))
    if x1 <= x0 or y1 <= y0:
        return False
    med = float(np.median(gray[y0:y1, x0:x1]))
    return med >= 150.0 if dark_ink else med <= 120.0



def _mask_balloon_like(mask, box) -> bool:
    """这个 mask 能不能当"气泡形状"用。

    `bubble_mask` 的语义并不统一：多数页是**整泡掩码**（外接框内填充率
    0.79–1.0，椭圆到矩形），但部分页 Koharu 给的是**字形/逐行掩码**——
    字形之间、行与行之间都是空的，填充率只有 0.31–0.49（17 号区4 0.47、
    18 号区2 0.49、24 号区18 0.31）。后者拿去求"逐行可用段"只会算出一根
    窄条（17 区4：27px vs 框宽 124px），字号按框宽选出来就必然溢出。
    实测 81 区分布：≥0.74 有 77 个，<0.5 只有 3 个 → 0.55 卡在中间。
    """
    if mask is None or box is None:
        return False
    x0, y0, x1, y1 = [int(v) for v in box]
    sub = mask[max(0, y0):y1, max(0, x0):x1] > 0
    if sub.size == 0:
        return False
    return float(sub.mean()) >= 0.55


def _shape_mask_for(region):
    """渲染用形状掩码：不可信（字形掩码）就当没有，回退整框，行为=旧版。"""
    m = getattr(region, "bubble_mask", None)
    return m if _mask_balloon_like(m, region.bubble or region.rect) else None


def _fill_small_gaps(ok: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """把布尔序列里长度 ≤ max_gap 的 False 小洞填成 True（两侧都得是 True）。

    为什么需要：`bubble_mask` 并非总是"填充的整泡"，在部分页它是**字形掩码**
    —— 字形之间有缝，一行带内逐列取"覆盖 ≥50%"，合格列会被这些缝切成很多小段，
    `_shape_span` 只留最长的一段，可用段就从 124px 坍缩到 27px（17 号区4 实测），
    居中随之被夹成左对齐、文字冲出气泡。填掉 1–2px 的缝不影响"椭圆四角/气泡颈部
    确实没白"这类真收窄（那里的空白远大于 2px）。
    """
    idx = np.where(ok)[0]
    if len(idx) < 2:
        return ok
    out = ok.copy()
    prev = int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if 2 <= cur - prev <= max_gap + 1:
            out[prev + 1:cur] = True
        prev = cur
    return out


def _shape_span(mask, y0, y1, x0, x1, vertical=False, fallback=None):
    """行/列带内 mask 的最长连续可用段 [a, b)（横排给 x，竖排给 y）。

    简化自 MMT `rendering/text_render_eng.py::layout_lines_aligncenter`：
    它用 `cv2.moments(mask)` 求气泡形心、逐行试探 mask 空白来定每行位置。
    这里返回「该带内多数像素属于气泡」的最长连续段**区间**，让每一行/列
    只在形状内分散并 clamp；椭圆/爆炸泡上下端与四角收窄，按整个外接矩形
    的高度/宽度摊字距会把字推出气泡。
    0.5 = 多数可用，与 `inpaint._region_mask` 的 `cover >= 0.5` 同款判据，
    不是新调的阈值。mask 缺失或该带无可用段时返回 fallback（调用方传整框
    区间），行为与旧版一致。**字号不参与这里**：收紧的是位置和字距，不是字大小。
    """
    if mask is None:
        return fallback
    mh, mw = mask.shape[:2]
    ay0, ay1 = max(0, int(y0)), min(mh, int(y1))
    ax0, ax1 = max(0, int(x0)), min(mw, int(x1))
    if ay1 <= ay0 or ax1 <= ax0:
        return fallback
    sub = mask[ay0:ay1, ax0:ax1] > 0
    if not sub.any():
        return fallback
    ok = sub.mean(axis=1 if vertical else 0) >= 0.5
    # 填掉 1–2px 的字形缝（见 _fill_small_gaps 注释），否则字形掩码上会坍缩成窄条
    ok = _fill_small_gaps(ok, 2)
    idx = np.where(ok)[0]
    if not len(idx):
        return fallback
    splits = np.where(np.diff(idx) > 1)[0]
    starts, ends = np.r_[0, splits + 1], np.r_[splits, len(idx) - 1]
    best = int(np.argmax(idx[ends] - idx[starts]))
    a, b = int(idx[starts[best]]), int(idx[ends[best]]) + 1
    base = ay0 if vertical else ax0
    lo, hi = float(base + a), float(base + b)
    # 向气泡内部各收 2px；段太窄时跳过，避免把可用区间收成负值。
    if hi - lo >= 2 * _SHAPE_INSET + 8:
        lo += _SHAPE_INSET
        hi -= _SHAPE_INSET
    return (lo, hi)


# 描边策略（2026-11-16）：判定只看**擦除后的底图**，颜色只看字色。
# MTT 是"描边色=该区平均底色"（`textblock.py:326` 每区一个平均色），透明泡后面是
# 画面，平均出来是脏中间色 → 局部对不上的灰糊边。这里改成：
#   背后有画面（erase_mode=lama）或字与底对比不足 → 描边；颜色取**与字色相反**的黑/白，
#   不去猜底色。平坦白泡/灰框既不满足条件 → 不描。
# 阈值见 thresholds.py（曾经用"底图 std ≥ 25"判纹理，被纸纹/JPEG 噪声误判过，已删）。


def _stroke_side(region, gray, box, ink) -> int:
    """要不要描边、往哪边描：1=白边、-1=黑边、0=不描。

    默认判据（2026-11-16 19:02 用户定的默认），两段：
      ① 看**擦除路由**：`erase_mode == "lama"` = 背后是网点/画面/半透明底 → 描；
         `flat` = 文字压在实底（气泡 / 纯色框）→ 不描。这比“量底图 std”可靠：
         LaMa 会把文字区抹平，块内 std 只有 17–22，按块内 std≥25 判会漏掉 24 号一半的透明泡。
      ② 即使在 flat 上，字色与底图灰度差 < 70（浅灰字压浅灰底）也补一圈反字色边。

    `HY_STROKE_SRC=halo` 可切成“只看原文有没有描边”（`region.halo`，
    signals.assign 用原图量的环峰极性）；该模式下 halo=0 的区仍走上面两段。

    ⚠️ 不要再按“底图 std ≥ 12 判纹理”：纯白气泡的纸纹与 JPEG 噪声（std 13–18）
    会被当成画面，给纯色泡加白描边（24 号实测误判 13 个区）。
    """
    # `HY_STROKE_SRC=halo` 时优先用原文描边极性；halo=0 的区继续走下面的默认判据。
    if os.environ.get("HY_STROKE_SRC") == "halo":
        side = int(getattr(region, "halo", 0) or 0)
        if side != 0:
            return side
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    roi = gray[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if roi.size == 0:
        return 0
    ink_gray = 0.299 * ink[0] + 0.587 * ink[1] + 0.114 * ink[2]
    need = 1 if ink_gray < 128 else -1
    # ① 擦除路由就是"背后干不干净"的现成结论：
    #    flat = 文字压在实底（气泡/纯色框）→ 不需要描边；
    #    lama = 背后是网点/画面/半透明底（或根本没有气泡承载体）→ 需要描边。
    #    比"量底图 std"可靠：LaMa 会把文字区抹平成低方差，透明泡的块内 std 只有 17–22
    #    （整泡 26–59），原来按块内 std≥25 判会漏掉 24 号一半的透明泡。
    if getattr(region, "erase_mode", "") == "lama":
        return need
    # ② 实底上仍可能看不清（浅灰字压浅灰底），这时补一圈反字色
    if abs(ink_gray - float(roi.mean())) < _STROKE_CONTRAST:
        return need
    return 0


def _stroke_px(size: int, side: int, measured: int = 0, orig_fs: float = 0.0) -> int:
    """描边宽度（px）。原文有描边时按**实测厚度**等比还原，否则用 7%。

    实测（24 号「小青…」环灰 254,252→223）原文只有 2px；固定 7% 在 40px 字号下
    会画成 3px，明显比原文粗 —— 用户就是因此觉得"纯色泡多了白边"。
    """
    if not side:
        return 0
    if os.environ.get("HY_STROKE_SRC") == "halo" and measured > 0 and orig_fs > 0:
        # 上限 3px：实测偶有 5px（18 号灰框），等比放大后过粗，观感反而脏
        return max(1, min(3, int(round(measured * size / orig_fs))))
    return max(1, min(3, int(round(size * _STROKE_RATIO))))


def _stroke_ink(side: int) -> tuple[int, int, int]:
    return (255, 255, 255) if side > 0 else (0, 0, 0)



def _strip_blank(gray, box, outer, level: float = 255.0, tol: float = 18.0) -> bool:
    """outer 比 box 多出来的四条"边框带"是否够干净（可写字的空白）。

    扩张框只能往**和本区底色一致**的平面里长：漫画的气泡壁、网点、人物都会
    偏离底色或高方差。用 `level`（本区底色的灰度）而不是固定"纯白 255"——
    半透明灰框（18 号，底色约 200）按 255 判会永远长不动（实测该区字号被压到 14px）。
    """
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    X0, Y0, X1, Y1 = [int(round(v)) for v in outer]
    h, w = gray.shape[:2]
    strips = []
    if Y0 < y0:
        strips.append(gray[max(0, Y0):max(0, y0), max(0, X0):min(w, X1)])
    if Y1 > y1:
        strips.append(gray[min(h, y1):min(h, Y1), max(0, X0):min(w, X1)])
    if X0 < x0:
        strips.append(gray[max(0, Y0):min(h, Y1), max(0, X0):max(0, x0)])
    if X1 > x1:
        strips.append(gray[max(0, Y0):min(h, Y1), min(w, x1):min(w, X1)])
    for st in strips:
        if st.size == 0:
            continue
        if abs(float(st.mean()) - level) > tol or float(st.std()) > 12:
            return False
    return True


def _grow_candidates(gray, box, others, page_w: int, page_h: int,
                     level: float = 255.0,
                     gap: int = 4, fracs=(0.10, 0.20, 0.32)) -> list[tuple]:
    """把排版框按比例向外长，返回**可用的**候选框（从小到大）。

    MTT 第二层的简化版（`rendering/__init__.py::resize_regions_to_font_size`：
    单轴扩张 + 最终 scale 封顶 + 允许越出检测框）。我们比它多两道闸：
    ① 不许压别的文字区（含 gap）；② 新增的边带必须是浅色空白（`_strip_blank`）。
    """
    bx0, by0, bx1, by1 = [int(round(v)) for v in box]
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    out = []
    for frac in fracs:
        nx0 = max(0, bx0 - int(bw * frac))
        nx1 = min(page_w, bx1 + int(bw * frac))
        ny0 = max(0, by0 - int(bh * frac))
        ny1 = min(page_h, by1 + int(bh * frac))
        for ox0, oy0, ox1, oy1 in others:
            if oy1 > by0 and oy0 < by1:          # 左右邻居
                if ox1 <= bx0:
                    nx0 = max(nx0, ox1 + gap)
                if ox0 >= bx1:
                    nx1 = min(nx1, ox0 - gap)
            if ox1 > bx0 and ox0 < bx1:          # 上下邻居
                if oy1 <= by0:
                    ny0 = max(ny0, oy1 + gap)
                if oy0 >= by1:
                    ny1 = min(ny1, oy0 - gap)
        cand = (nx0, ny0, nx1, ny1)
        if nx1 - nx0 <= bw and ny1 - ny0 <= bh:
            continue
        if (nx1 - nx0) <= 0 or (ny1 - ny0) <= 0:
            continue
        if _strip_blank(gray, (bx0, by0, bx1, by1), cand, level):
            if cand not in out:
                out.append(cand)
    return out


@dataclass
class _RenderCtx:
    """一次渲染共享的上下文。

    拆 `render_page` 之前它们是 79 个局部变量；这里只放**页面级共享**的，
    逐区独有的东西仍留在 `_render_region` 里。
    """

    page: Page
    cfg: Config
    draw: Any
    gray: np.ndarray
    pil: Any
    font_path: str
    median: int
    no_dist: bool
    page_w: int
    page_h: int


def _nested_holes(big: list) -> dict[int, list]:
    """嵌套气泡：内层气泡的框要当成外层排版区的“洞”，否则两段译文叠在一起。"""
    holes_map: dict[int, list] = {}
    for r in big:
        rb = r.bubble or r.rect
        ra = max(1, (rb[2] - rb[0]) * (rb[3] - rb[1]))
        holes = []
        for o in big:
            if o is r:
                continue
            ob = o.bubble or o.rect
            oa = max(1, (ob[2] - ob[0]) * (ob[3] - ob[1]))
            if oa >= ra * 0.85:
                continue
            inside = ob[0] >= rb[0] - 2 and ob[1] >= rb[1] - 2 and ob[2] <= rb[2] + 2 and ob[3] <= rb[3] + 2
            if inside:
                holes.append(ob)
        if holes:
            holes_map[id(r)] = holes
    return holes_map


def _plan_sizes(page: Page, cfg: Config, draw, gray: np.ndarray) -> tuple[list, int]:
    """第一遍：逐区定框、定竖排方向、量字号；返回 items 与全页字号中位数。"""
    big = [r for r in page.regions if (r.target_text or '').strip()]
    holes_map = _nested_holes(big)
    # 第一遍：只算字号，拿到本页的"正常字号"中位数
    items = []
    for region in page.regions:
        text = (region.target_text or "").strip()
        if not text:
            continue
        sm = _shape_mask_for(region)
        bx0, by0, bx1, by1 = _safe_box(
            region, holes_map.get(id(region)), sm)
        bw, bh = max(4, bx1 - bx0), max(4, by1 - by0)
        vertical = region.direction == "v"
        if cfg.direction == "horizontal":
            vertical = False
        elif cfg.direction == "vertical":
            vertical = True
        # 竖排只对 CJK 成立：拉丁字母竖着一列下来是 "a/m/g/e" 这种读不出来的串
        # （实测 4.png 的「王サマイメージ」→ am ge S ia）。中日文混排里拉丁片段
        # 本来也该横排，所以整段非 CJK 时直接改横排。
        # 非 CJK 时转横排，但如果**框本身就是竖的**（高 ≥ 1.4×宽）就别转：
        # 混排译文（人名/缩写夹在中文里）塞进窄竖框，横排只会被压成 12px 小字。
        if vertical and not _is_cjk(text, 0.5) and bh < 1.4 * bw:
            vertical = False
        if vertical:
            # ！！/！？ 合成一格之后再算字号：占位符只算一个字，列数与高度才对得上
            text = _pair_punct(text)

        # 描边需求只看"擦除后的底图 + 字色"，与字号无关，所以可以提前定
        ink_i = _ink_color(page.image, region, cfg)
        stroke = _stroke_side(region, gray, (bx0, by0, bx1, by1), ink_i) != 0
        size = fit_font_size(draw, text, bw, bh, vertical, cfg,
                             shape_mask=sm, box=(bx0, by0, bx1, by1), region=region,
                             stroke=stroke)
        # ① orig_fs 已采集但不做硬封顶：原文小字配大气泡时（19 号原文 36px、
        # 气泡能容 63px），硬取 min(fit, orig_fs) 会把译文压回 36、留大片空白，
        # 实测观感倒退。原始字号怎么用（层级 / 软锚 / 扩张后的基准）待定。
        items.append((region, text, (bx0, by0, bx1, by1), bw, bh, vertical, size))

    sizes = sorted(i[6] for i in items)
    median = sizes[len(sizes) // 2] if sizes else int(cfg.font_size_readable)
    return items, median


def _grow_small(items: list, page: Page, cfg: Config, draw, gray: np.ndarray,
                page_w: int, page_h: int, median: int) -> list:
    """第二层（MTT）：字号被框压得太小的，把框往空白处长一档再重算。

    只在“明显偏小”时才试（占全部区的一成左右），避免每页多跑几十次二分。
    """
    # 第二层（MTT）：字号被框压得太小的，试着把框往空白处长一档再重算。
    # 只在"明显偏小"时才试（占全部区的一成左右），避免每页多跑几十次二分。
    if not os.environ.get("HY_NO_GROW"):
        small = max(int(cfg.font_size_readable) + 1, int(median * 0.72))
        others = []
        for r in page.regions:
            if (r.target_text or "").strip():
                others.append(tuple(float(v) for v in r.rect))
        for k, (region, text, box, bw, bh, vertical, size) in enumerate(items):
            if size > small:
                continue
            sm = _shape_mask_for(region)
            own = tuple(float(v) for v in region.rect)
            rest = [o for o in others if o != own]
            best = (size, box, bw, bh)
            # 原实现这里用的是 pass-1 循环遗留的 ink_i（永远是**最后一个区**的字色），
            # 属于作用域泄漏。改为当前区自己的字色：_stroke_side 只用 ink_gray 决定
            # 描边极性（±1），取反不影响 stroke 布尔值，所以拆函数时顺手修掉、行为不变。
            ink_i = _ink_color(page.image, region, cfg)
            bg = getattr(region, "bg_color", None)
            level = (float(0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2])
                     if bg else 255.0)          # BGR → 灰度
            for cand in _grow_candidates(gray, box, rest, page_w, page_h, level):
                cw, chh = cand[2] - cand[0], cand[3] - cand[1]
                s2 = fit_font_size(draw, text, cw, chh, vertical, cfg,
                                   shape_mask=sm, box=cand, region=region,
                                   stroke=_stroke_side(region, gray, cand, ink_i) != 0)
                if s2 > best[0]:
                    best = (s2, cand, cw, chh)
            if best[0] > size:
                items[k] = (region, text, best[1], best[2], best[3], vertical, best[0])
                # 扩张后的框要立刻参与占位：否则相邻两个小区各扩各的会撞上
                others.append(tuple(float(v) for v in best[1]))

    return items


def _render_field_rows(ctx: _RenderCtx, region) -> None:
    """L2：字段行区逐行画回**原行位置**（不做整块重排）。

    数据来自 pipeline 的 `sig["field_rows"] = [(行框, 行译文)]`（与按行拆分
    翻译同源，行序 = 原行序）。逐行规则：
    - 字号 = 行高×0.9 起步；译文放不下则缩（下限 0.55×行高），横向可用宽度
      放大到**整个块宽**——擦除已抹掉整块，行与行是不同 y 带，水平溢出不相撞；
    - 对齐方式按原行框自动判定：左缘齐 → 左对齐、右缘齐 → 右对齐（t3 第二卡
      本来就是右对齐）、都散 → 逐行居中；
    - 字色/描边沿用区域级配置（lama 描边、halo_px 等比），与气泡路径同款。
    """
    page, cfg, gray = ctx.page, ctx.cfg, ctx.gray
    draw = ctx.draw
    rows = region.sig.get("field_rows") or []
    ink = _ink_color(page.image, region, cfg)
    side = _stroke_side(region, gray, region.rect, ink)
    l0 = [x0 for (x0, _y0, _x1, _y1), _t in rows]
    r1 = [x1 for (_x0, _y0, x1, _y1), _t in rows]
    ws = [x1 - x0 for (x0, _y0, x1, _y1), _t in rows]
    mw = float(np.mean(ws)) or 1.0
    align = "left" if (float(np.std(l0)) / mw) <= (float(np.std(r1)) / mw) else "right"
    blk_x0, blk_x1 = min(l0), max(r1)
    for (x0, y0, x1, y1), txt in rows:
        h = max(8, y1 - y0)
        size = max(8, int(h * 0.9))
        fnt = _font(ctx.font_path, size)
        avail = max(x1 - x0, blk_x1 - blk_x0) - 4
        floor = max(8, int(h * 0.55))
        while size > floor and _text_width(draw, txt, fnt) > avail:
            size = max(floor, int(size * 0.9))
            fnt = _font(ctx.font_path, size)
        tw = _text_width(draw, txt, fnt)
        if align == "left":
            tx = x0
        elif align == "right":
            tx = x1 - tw
        else:
            tx = x0 + ((x1 - x0) - tw) / 2.0
        tx = max(blk_x0 - 2, min(tx, blk_x1 + 2 - tw))
        ty = y0 + (h - size * cfg.line_spacing) / 2.0
        stroke_w = _stroke_px(size, side,
                              int(getattr(region, "halo_px", 0) or 0),
                              float(getattr(region, "orig_fs", 0) or 0))
        text_kw = ({"stroke_width": stroke_w, "stroke_fill": _stroke_ink(side)}
                   if stroke_w else {})
        draw.text((tx, ty), txt, font=fnt, fill=ink, **text_kw)
        region.font_size = size


def _render_region(ctx: _RenderCtx, item: tuple) -> None:
    """排一个区并画上去（原 `render_page` 主循环体，逐行搬过来）。"""
    region, text, box, bw, bh, vertical, size = item
    # L2：字段行区（L1 触发才有 sig.field_rows）逐行画回原行位置。
    # 三道护栏：有译文、行框全是横排、行数≥2——任一不满足走下面的整块重排。
    rows = (getattr(region, "sig", None) or {}).get("field_rows")
    if (rows and (text or "").strip() and not vertical and len(rows) >= 2
            and all((x1 - x0) > (y1 - y0) for (x0, y0, x1, y1), _t in rows)):
        _render_field_rows(ctx, region)
        return
    # 页面级共享量取到局部，保持与原函数体逐行一致
    page, cfg, gray, pil = ctx.page, ctx.cfg, ctx.gray, ctx.pil
    draw, page_h = ctx.draw, ctx.page_h
    font_path, median, no_dist = ctx.font_path, ctx.median, ctx.no_dist
    bx0, by0, bx1, by1 = box
    shape_mask = _shape_mask_for(region)
    # —— 旋转（C）：原文框是斜的（检测器给了定向四点），就转到局部坐标系排，
    # 画在临时图层上、再整体旋回来贴回原图。`HY_ROTATE=1` 才启用。
    region_rot = float(getattr(region, "angle", 0.0) or 0.0)
    layer = pil_target = None
    rot_center = None
    # 默认开启（2026-11-16）：只在 |angle| ≥ 8° 且检测器给了定向四点时才走这条路，
    # 全量 36 页里仅 3 个区命中（16 区1 −17.1°、07 区10 −17.1°、24 区8 −25.9°）。
    # `HY_NO_ROTATE=1` 可关闭。
    if abs(region_rot) >= 8.0 and not os.environ.get("HY_NO_ROTATE"):
        pts = np.vstack([np.asarray(l.quad, np.float32)
                         for l in (region.lines or [region])])
        (ccx, ccy), (ow, oh), _ = cv2.minAreaRect(pts)
        pad = 4
        ow, oh = max(8, int(round(ow))), max(8, int(round(oh)))
        layer = Image.new("RGBA", (ow + 2 * pad, oh + 2 * pad), (0, 0, 0, 0))
        pil_target = layer
        draw = ImageDraw.Draw(layer)
        rot_center = (float(ccx), float(ccy))
        bx0, by0, bx1, by1 = pad, pad, pad + ow, pad + oh
        bw, bh = ow, oh
        box = (bx0, by0, bx1, by1)
        shape_mask = None            # 旋转区不做形状换行，用矩形即可
        size = fit_font_size(draw, text, bw, bh, vertical, cfg,
                             shape_mask=None, box=box, region=region,
                             stroke=_stroke_side(region, gray, region.rect,
                                                 _ink_color(page.image, region, cfg)) != 0)
    # 可读性下限：小气泡宁可轻微出框，也不能压成看不清的小字。
    # 但不能突兀——上限锁在"本页中位字号"的 1.15 倍，避免旁边都是小字时
    # 突然冒出一个巨大的字。
    floor = int(cfg.font_size_readable)
    if min(region.width, region.height) >= 30:
        floor = min(floor, max(8, int(median * 1.15)))
    else:
        floor = min(floor, max(8, int(median * 0.9)))   # 很小的气泡优先不溢出
    floor = min(floor, max(8, int(max(region.width, region.height) * 0.9)))
    if size < floor:
        size = floor
    ink = _ink_color(page.image, region, cfg)
    dark_ink = sum(ink) < 384

    def plan(sz: int):
        """算一遍版式，返回 (size, cells, ops)。

        cells 是每个字格的最终几何（中心+大小，_patch_ok 用）；
        ops 是绘制指令：(line, x, y, text) 整行自然排（末行/非 CJK/超限行）
        或 (char, x, y, ch) 逐字分散排（方案 2 分散对齐）。
        """
        fnt = _font(font_path, sz)
        ops_ = []
        cells_ = []
        # 块锚点：对齐原文文字块中心（用户原话「文字和原始图像对齐」），
        # 在安全框的富余量内滑动，不推出气泡。
        ry0, ry1 = region.rect[1], region.rect[3]
        rx0, rx1 = region.rect[0], region.rect[2]
        if vertical:
            cols_, step_ = _columns_vertical(text, sz, bh, cfg.line_spacing)
            # 留白：只压缩「列间 x 距离」让整块变窄；列内 y 字距 step_ 不变。
            # 若压到小于字号会叠字，此时退回原列距（宁可少留白也不挤字）。
            pad = _BLOCK_PAD_RATIO * sz
            avail_w = max(sz, (bx1 - bx0) - 2 * pad)
            col_gap = min(step_, avail_w / max(1, len(cols_)))
            if col_gap < sz:
                col_gap = step_
            total_w = (len(cols_) - 1) * col_gap + step_
            sx = bx1 - (bw - total_w) / 2 - step_ / 2
            shift_x = 0.0 if no_dist else (rx0 + rx1) / 2 - (bx0 + bw / 2)
            slack_x = max(0.0, (bw - total_w) / 2)
            sx += max(-slack_x, min(slack_x, shift_x))
            block_h_ = max(len(c) for c in cols_) * step_
            top_ = by0 + (bh - block_h_) / 2
            shift_y = 0.0 if no_dist else (ry0 + ry1) / 2 - (by0 + bh / 2)
            slack_y = max(0.0, (bh - block_h_) / 2)
            top_ += max(-slack_y, min(slack_y, shift_y))
            top_ = max(2.0, min(top_, page_h - block_h_ - 2.0))
            # 整块形状约束：逐列只约束了 y，列的 x 位置仍按矩形框均匀排布。
            # 水滴形/椭圆右侧与下部收窄时，最右列和末行会贴到弧线上
            # （用户 18:54 指出的 35 号蓝泡）。这里把整块外接矩形 clamp
            # 进 mask 的 x/y 可用段；字号、列距、逐列 y 约束全都不变。
            if shape_mask is not None:
                half = step_ / 2.0
                blk_l = sx - (len(cols_) - 1) * col_gap - half
                blk_r = sx + half
                total_w = blk_r - blk_l
                xa, xb = _shape_span(shape_mask, top_, top_ + block_h_,
                                     bx0, bx1, vertical=False,
                                     fallback=(bx0, bx1))
                target_l = (max(xa, min(blk_l, xb - total_w))
                            if xb - xa >= total_w
                            else (xa + xb - total_w) / 2.0)
                shift = target_l - blk_l
                sx += shift
                blk_l += shift
                blk_r += shift
                ya, yb = _shape_span(shape_mask, by0, by1, blk_l, blk_r,
                                     vertical=True, fallback=(by0, by1))
                top_ = (max(ya, min(top_, yb - block_h_))
                        if yb - ya >= block_h_
                        else (ya + yb - block_h_) / 2.0)
            # ② 块级一次控制（参数层）：字号、字距 step_、列距 col_gap、
            #   块锚点全部统一，不再逐列算 gap。位置仍按该列 mask 段
            #   clamp —— 框固定时这是必要的安全网：全列同起点会让边缘列
            #   的字落到气泡外，_patch_ok 把字号一路压到 12px（实测）。
            #   位置微调不产生「间距不同」。等扩张能力就位后可去掉。
            for ci, col in enumerate(cols_):
                cx = sx - ci * col_gap
                col_h = len(col) * step_
                sa, sb = _shape_span(shape_mask, by0, by1,
                                     cx - step_ / 2, cx + step_ / 2,
                                     vertical=True, fallback=(by0, by1))
                top_col = (max(sa, min(top_, sb - col_h))
                           if sb - col_h >= sa
                           else sa + ((sb - sa) - col_h) / 2.0)
                for k, ch in enumerate(col):
                    cy = top_col + step_ / 2 + k * step_
                    if ch.strip():
                        ops_.append(("char", cx, cy, ch))
                        cells_.append((cx, cy, step_, step_))
            return sz, fnt, cells_, ops_
        lines_ = ((_wrap_shaped(draw, text, fnt, (bx0, by0, bx1, by1), shape_mask,
                                sz * cfg.line_spacing, region=region)
                   if (getattr(region, "_wrap_shaped", False) and shape_mask is not None)
                   else None)
                  or _wrap_horizontal(draw, text, fnt, bw))
        lh_ = sz * cfg.line_spacing
        block_h_ = len(lines_) * lh_
        ty_ = by0 + (bh - block_h_) / 2
        shift_y = (ry0 + ry1) / 2 - (by0 + bh / 2)
        slack_y = max(0.0, (bh - block_h_) / 2)
        ty_ += max(-slack_y, min(slack_y, shift_y))
        ty_ = max(2.0, min(ty_, page_h - block_h_ - 2.0))
        # ② 块级一次控制（参数层）：字距 = 字形自然步进（全块统一），
        #   不再逐行摊富余。每行仍按该行 mask 段居中，这是椭圆四角
        #   不写字的必要护栏，属于位置而非间距。
        for li, ln in enumerate(lines_):
            tw_ = _text_width(draw, ln, fnt)
            sa, sb = _shape_span(shape_mask, ty_, ty_ + lh_, bx0, bx1,
                                 vertical=False, fallback=(bx0, bx1))
            if cfg.alignment == "left":
                tx_ = sa
            elif cfg.alignment == "right":
                tx_ = sb - tw_
            else:
                tx_ = sa + ((sb - sa) - tw_) / 2.0
            tx_ = max(sa, min(tx_, sb - tw_))
            ops_.append(("line", tx_, ty_, ln))
            acc = 0.0
            for ch in ln:
                adv = _text_width(draw, ch, fnt)
                if ch.strip():
                    cells_.append((tx_ + acc + adv / 2, ty_ + lh_ / 2,
                                   max(adv, 2.0), lh_))
                acc += adv
            ty_ += lh_
        return sz, fnt, cells_, ops_

    # 先把字号压到"每个字格都落在气泡的浅色底上"，再画。
    # 气泡颈部和椭圆弧线是矩形内缩框覆盖不到的，靠原图亮度实测兜住；
    # 缩到 floor 就停——小气泡允许轻微出框，可读性优先。
    # 描边的判定与字号无关，先算出来（收缩循环要按它决定是否放弃缩字）
    side = _stroke_side(region, gray, (bx0, by0, bx1, by1), ink)
    size_now, font, cells, extra = plan(size)
    # 缩字仍然对所有区生效：曾经试过"有描边的区不缩"，那是为了救 24 号一个
    # 合并后的云朵泡，结果把"不缩字"的风险摊到了所有 lama 区（全局放宽、未验证）。
    # 用户 2026-11-16 19:24 决定回退，保留局部规则而不是全局特例。
    # 收缩循环**默认关闭**（2026-11-16 实测：触发 11% 的区，且全部是第一轮就 100% 坏格，
    # 缩到下限也救不了可读性 —— 纯损失）。`HY_SHRINK=1` 可开回来做 A/B。
    _shrink_on = (os.environ.get("HY_SHRINK") == "1"
                  and not os.environ.get("HY_NO_SHRINK"))
    while size_now > max(8, floor) and _shrink_on:
        bad = sum(
            1
            for cx, cy, cw, chh in cells
            if not _patch_ok(gray, cx, cy, cw, chh, dark_ink)
        )
        if bad == 0:
            break
        size_now = max(floor, size_now - max(1, size_now // 10))
        size_now, font, cells, extra = plan(size_now)
    if size_now < size:
        page.meta.setdefault("shrink", []).append((int(size), int(size_now),
                                                   int(floor), len(text)))

    region.font_size = size_now
    # 描边：按 erase_mode 判（lama 才描），颜色取与字色相反的黑/白
    stroke_w = _stroke_px(size_now, side,
                          int(getattr(region, "halo_px", 0) or 0),
                          float(getattr(region, "orig_fs", 0) or 0))
    text_kw = ({"stroke_width": stroke_w, "stroke_fill": _stroke_ink(side)}
               if stroke_w else {})
    for op in extra:
        if op[0] == "line":
            _, tx, ty, ln = op
            draw.text((tx, ty), ln, font=font, fill=ink, **text_kw)
        else:
            _, cx, cy, ch = op
            if vertical and ch in _PAIR_REV:
                _draw_pair(draw, cx, cy, _PAIR_REV[ch], font, ink, text_kw,
                           size_now * cfg.line_spacing)
                continue
            center_ink = False
            if vertical:
                # 竖排：换成竖排专用字形，少数旋转 90°
                src = ch
                ch, rot = _vform(ch)
                # 只有"被替换过的符号"才动位置：句读保留字形自带的右上，
                # 其余（！？…—～：；）墨迹居中。
                center_ink = (ch != src) and (ch not in _V_KEEP_POS)
            else:
                rot = 0
            if rot:
                _paste_rotated(pil_target or pil, cx, cy, ch, font, ink, stroke_w,
                               text_kw.get("stroke_fill") if stroke_w else None, rot)
            elif center_ink:
                _draw_centered_ink(draw, cx, cy, ch, font, ink, text_kw)
            else:
                draw.text((cx, cy), ch, font=font, anchor="mm", fill=ink, **text_kw)

    if layer is not None:
        # PIL 的 rotate 逆时针为正；图坐标 y 向下，所以按 -region_rot 转回来
        out_layer = layer.rotate(-region_rot, resample=Image.BICUBIC, expand=True)
        pil.paste(out_layer, (int(rot_center[0] - out_layer.width / 2),
                              int(rot_center[1] - out_layer.height / 2)), out_layer)
        draw = ImageDraw.Draw(pil)


def render_page(page: Page, cfg: Config) -> Page:
    """页面渲染总编排：定尺寸 → 试扩张 → 逐区排版绘制 → 回写图像。"""
    font_path = resolve_font(cfg)
    _FONT_PATH[:] = [font_path]

    gray = cv2.cvtColor(page.image, cv2.COLOR_BGR2GRAY)
    pil = Image.fromarray(cv2.cvtColor(page.image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    page_h, page_w = page.image.shape[:2]
    # 方案 2 分散对齐的对照开关：ZS_NO_DISTRIBUTE=1 时回到旧排版（默认关）
    no_dist = bool(os.environ.get('ZS_NO_DISTRIBUTE'))

    items, median = _plan_sizes(page, cfg, draw, gray)
    items = _grow_small(items, page, cfg, draw, gray, page_w, page_h, median)

    ctx = _RenderCtx(page=page, cfg=cfg, draw=draw, gray=gray, pil=pil,
                     font_path=font_path, median=median, no_dist=no_dist,
                     page_w=page_w, page_h=page_h)
    for item in items:
        _render_region(ctx, item)

    page.image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return page
