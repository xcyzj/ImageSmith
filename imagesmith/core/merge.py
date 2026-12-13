"""文本行合并 → 气泡组。

PP-OCRv6 的检测框是"行"级别的，一个气泡里的 3 行日文会得到 3 个框。
翻译必须整段送去（否则语序全乱），排版也必须整块算（否则每行单独缩字号）。
"""
from __future__ import annotations

import re

import cv2
import difflib

import numpy as np

from .._util import env_flag, env_str
from ..config import Config
from ..thresholds import (ALIGN_TOL, ALIGN_WIDTH_CAP, ART_LINE_RATIO,
                          DEDUPE_CONTAIN as _DEDUPE_CONTAIN,
                          ROT_MAX as _ROT_MAX, ROT_MIN as _ROT_MIN,
                          ROT_SPREAD as _ROT_SPREAD,
                          SAME_BUBBLE_IOU as _SAME_BUBBLE_IOU,
                          SPARSE_MAX as _SPARSE_MAX, TEXT_SIM_MIN,
                          WHITE_BG_THRESHOLD)
from .ir import Region


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def envelope(regions: list[Region]) -> np.ndarray:
    xs0 = min(r.rect[0] for r in regions)
    ys0 = min(r.rect[1] for r in regions)
    xs1 = max(r.rect[2] for r in regions)
    ys1 = max(r.rect[3] for r in regions)
    return np.array([[xs0, ys0], [xs1, ys0], [xs1, ys1], [xs0, ys1]], np.float32)


def mostly_vertical(regions: list[Region]) -> bool:
    return sum(1 for r in regions if r.direction == "v") * 2 >= len(regions)


def in_balloon(rect, boxes, ratio: float = 1.5) -> bool:
    """文字框是否落在某个"气球"里。

    气泡检测器同时会给出贴着文字的紧框（text_bubble 的 bbox）和真正包住文字的
    气球框，两者的框都可能包含文字中心，区别在**面积**：气球框至少比文字框大
    1.5 倍（实测 6 页：1.81 / 1.83 / 2.87 …），紧框只大 4–8%。
    所以"存在一个包含文字中心且面积 ≥ ratio×文字面积 的框"就是"在气球里"。
    """
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ra = max(1, (x1 - x0) * (y1 - y0))
    for b in boxes:
        if not (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]):
            continue
        if (b[2] - b[0]) * (b[3] - b[1]) >= ratio * ra:
            return True
    return False


def assign_bubbles(lines, boxes, img=None):
    """把每行文字分配给检测到的气泡框。

    规则：先看文字框中心点落在哪些气泡里，取**面积最小**的那个（嵌套气泡时
    小气泡优先，这正是"大气泡套小气泡"不再互相压字的原因）；中心都不在框内时，
    退回"重叠面积 / 文字框面积"最大的那个，要求覆盖 ≥40%。

    返回与 label_bubbles 同构的 [(bbox, fill, label)]。
    """
    h, w = (img.shape[:2] if img is not None else (10 ** 6, 10 ** 6))
    areas = [max(1, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img is not None else None

    # 模型的框偶尔会把两个**相切**的气泡并成一个（4.png 的「无论时代…」+「搭档？」）。
    # 再叠一层白色连通域做身份：同一片白 = 同一段话。
    lab_img = None
    if gray is not None:
        white = (gray >= 205).astype(np.uint8)
        _, lab_img, _stats, _ = cv2.connectedComponentsWithStats(white, 8)
    fills: list[float] = []
    for b in boxes:
        if gray is None:
            fills.append(0.85)
            continue
        roi = gray[max(0, b[1]) : b[3], max(0, b[0]) : b[2]]
        fills.append(float((roi >= 205).mean()) if roi.size else 0.85)

    out = []
    for r in lines:
        x0, y0, x1, y1 = r.rect
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ra = max(1, (x1 - x0) * (y1 - y0))
        best, best_area = -1, None
        for i, b in enumerate(boxes):
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                if best_area is None or areas[i] < best_area:
                    best, best_area = i, areas[i]
        if best < 0:
            best_iou, cover = -1.0, 0.0
            for i, b in enumerate(boxes):
                ix = max(0, min(x1, b[2]) - max(x0, b[0]))
                iy = max(0, min(y1, b[3]) - max(y0, b[1]))
                inter = ix * iy
                if inter / ra >= 0.4 and inter / ra > cover:
                    best_iou, cover, best = inter / ra, inter / ra, i
        if best < 0:
            out.append((None, 1.0, -1))
        else:
            cc = 0
            if lab_img is not None:
                cc = int(lab_img[int(cy), int(cx)])
            out.append((boxes[best], fills[best], best * 100003 + cc))
    return out


def _color_conflict(a: Region, b: Region) -> bool:
    """两行采样到的字色差异过大 → 不许并成一段（红标题列 + 黑正文列各自成区）。

    字色是 OCR 阶段按概率图采样的（onnx_ocr._sample_colors）；没采到（None）
    的行不参与判断。阈值 60 = 通道级明显不同色（红 vs 黑差 255，黑 vs 深灰差 ~30）。
    """
    fa, fb = a.fg_color, b.fg_color
    if fa is None or fb is None:
        return False

    def _spread(c):
        return max(c) - min(c)

    # 低饱和（灰）样本没有色相信息：细笔画/浅底上的采样常偏灰（11 号蓝泡
    # 「Eh...」采到 (103,103,103)，与同泡黑字差 103 全是采样噪声），不构成
    # "颜色冲突"。护栏真正防的是红标题 vs 黑正文那种饱和色差。
    if _spread(fa) < 30 or _spread(fb) < 30:
        return False
    return max(abs(x - y) for x, y in zip(fa, fb)) > 60


def _group_fg(lines_: list[Region]) -> tuple[int, int, int] | None:
    """组内**面积最大的那一行**的采样色（同行内文字像素最多、样本最可信）。

    旧版取"阅读顺序第一行"，被短行劫持过：04 号「IT'S / INEVITABLE.」三行里，
    第一行「IT'S」的框大部分是白描边、采成 (255,255,255)，于是整段按白字渲染；
    而面积最大的「INEVITABLE.」采到的是黑 (0,0,0)，才是真正的字色。
    MTT 的做法是对所有行取**均值**（`textline_merge/__init__.py:154`），
    我们用"最大行"更稳：避免白描边/反锯齿把小样本拉偏。
    """
    best = None
    best_area = -1.0
    for l in lines_:
        if l.fg_color is None:
            continue
        a = max(1.0, (l.rect[2] - l.rect[0]) * (l.rect[3] - l.rect[1]))
        if a > best_area:
            best_area, best = a, l.fg_color
    return best


def _sparse_ratio(lines_: list[Region]) -> float:
    """包围盒面积 / 行面积合计。文字密集的多行气泡 ≈1.5–2.5；
    跨页传递链（小间隙一环扣一环把半页串起来）≈8+。"""
    x0, y0, x1, y1 = _bbox(lines_)
    ba = max(1, (x1 - x0) * (y1 - y0))
    sa = sum((r.rect[2] - r.rect[0]) * (r.rect[3] - r.rect[1]) for r in lines_)
    return ba / max(1.0, sa)


def _extreme_aspect(r: Region) -> bool:
    """长宽比 >3 的极端条带（边缘竖排作者名、单列竖字）。"""
    w, h = r.width, r.height
    return max(w, h) > 3.0 * max(1, min(w, h))


def _big_line(r) -> bool:
    """这一行是不是"大字行"（行高 ÷ 本页行高中位数 ≥ ART_LINE_RATIO）。

    `line_ratio` 由 pipeline 在 OCR 之后写进行级 `sig`。没写过（=0）视为正文行，
    这样老调用方（测试、离线脚本）不受影响。
    """
    return float((getattr(r, "sig", None) or {}).get("line_ratio") or 0.0) >= ART_LINE_RATIO


def _merge_by_label(lines: list[Region], labels: list[int], uf: UnionFind) -> None:
    """(1) 同一气泡内的行：整组并成一个连通分量。

    同一个连通域 = 同一片白 = 同一个气泡，整组无条件合并；逐对做几何判断会把
    两列排版的同一个气泡切成两段，而不同气泡本来就不会落在同一个连通域里。
    两个例外：字色冲突的行（白底字幕框里的红标题列 + 黑正文列）、拟声词行
    不与台词行并区（否则整区判 sfx，透明泡台词不擦不译）。
    """
    by_label: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab >= 0:
            by_label.setdefault(lab, []).append(i)
    for idxs in by_label.values():
        vertical = sum(1 for i in idxs if lines[i].direction == "v") * 2 >= len(idxs)
        idxs.sort(key=(lambda i: -lines[i].rect[0]) if vertical
                  else (lambda i: lines[i].rect[1]))
        anchor = idxs[0]
        for k in idxs[1:]:
            if _color_conflict(lines[anchor], lines[k]):
                continue
            if _kata_short(lines[anchor]) != _kata_short(lines[k]):
                continue
            uf.union(anchor, k)


def _merge_by_geometry(lines: list[Region], labels: list[int], cfg: Config,
                       tight: bool, uf: UnionFind) -> None:
    """(2) 没找到气泡的行：只按很小的几何距离归并（不知道归属时宁可不合）。"""
    rest = [i for i in range(len(lines)) if labels[i] < 0]
    for x in range(len(rest)):
        for y in range(x + 1, len(rest)):
            i, j = rest[x], rest[y]
            a, b = lines[i].rect, lines[j].rect
            dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            short = min(min(a[2] - a[0], a[3] - a[1]), min(b[2] - b[0], b[3] - b[1]))
            gap = short * float(cfg.merge_gap_ratio)
            if dx > gap or dy > gap:
                continue
            ra, rb = lines[i], lines[j]
            # 极端条带只跟同方向行合：竖排作者名条不许被横排小字的传递链拖走
            if (_extreme_aspect(ra) or _extreme_aspect(rb)) and ra.direction != rb.direction:
                continue
            if _kata_short(ra) != _kata_short(rb):
                continue
            # 大字行不与正文行合并（仅无气泡页），否则拟声字和台词串成一块
            if tight and _big_line(ra) != _big_line(rb):
                continue
            # 对齐闸门（MTT 同款）：并排贴住的两块不许并成一段
            if not _aligned(ra, rb, tight):
                continue
            # 稀疏比护栏：拦住"小间隙一环扣一环把半页串起来"的传递链
            if _sparse_ratio([ra, rb]) <= _SPARSE_MAX:
                uf.union(i, j)


def merge_lines(
    lines: list[Region],
    cfg: Config,
    labels: list[int] | None = None,
    bubbles: list[tuple[int, int, int, int] | None] | None = None,
    fills: list[float] | None = None,
) -> list[Region]:
    """把行合成"一段话"。

    labels 是每行所属气泡的连通域 id（-1 = 没找到气泡）。合并规则：
    - **同 label** → 无条件合并（同一个气泡里的断行必须整段翻译）；
    - **不同 label** → 绝不合并（两个相切的气泡不是一段话）；
    - 有一方没 label → 退回几何间距判断。
    """
    if not lines:
        return []
    n = len(lines)
    labels = labels or [-1] * n
    bubbles = bubbles or [None] * n
    fills = fills or [1.0] * n

    uf = UnionFind(n)
    # 整页没有任何气泡证据（气泡检测器 0 框，pipeline 因此把 labels 全传 -1）时，
    # 几何是唯一依据，对齐容差要收紧；有气泡框的页由 label 提供结构证据，保持宽松。
    tight = not any(lab >= 0 for lab in labels)

    _merge_by_label(lines, labels, uf)
    _merge_by_geometry(lines, labels, cfg, tight, uf)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    merged: list[list[int]] = list(groups.values())

    # ③ 第二阶段：`HY_LEAN_MERGE=1` 跳过 uf2/uf3 两遍历史补漏合并。
    # ⚠️ 实测不安全（22:30 三档 A/B，`HY/验证/verify_mst_lean.py`）：跳过会让
    # 03/04 等无 Koharu 实例页 region 数上涨（03: 4→7、04: 5→7、01: 9→10），
    # 译文分段变碎、整页差异 6~10 万 px，35 号也从 0 差异变成 68647 px。
    # 这些页全靠几何护栏兜底。**默认必须关闭**，仅保留作实验开关。
    import os
    lean = env_flag("LEAN_MERGE")
    keys = _merge_overlap_groups(lines, merged, labels, bubbles, cfg, tight, lean)

    # (3) 气泡框高度重合的组一定是同一个气泡里的两段（label 判歪、或 OCR 框跨了边缘）
    buckets = _merge_same_bubble(lines, keys, bubbles, tight, lean)
    return _build_regions(lines, buckets, bubbles, fills, labels)


def _merge_overlap_groups(lines: list[Region], merged: list[list[int]],
                          labels: list[int], bubbles: list, cfg: Config,
                          tight: bool, lean: bool) -> list[list[int]]:
    """(3a) 包围盒重叠过多、且气泡身份不冲突的两组再合并（同一气泡被切成两块）。

    lean=True 时跳过（HY_LEAN_MERGE=1，实测不安全：无 Koharu 实例页 region 数
    上涨、整页差异 6~10 万 px，仅保留作实验开关）。
    """
    uf2 = UnionFind(len(merged))
    for gi in range(len(merged)):
        if lean:
            break
        ax0, ay0, ax1, ay1 = _bbox([lines[k] for k in merged[gi]])
        la = {labels[k] for k in merged[gi] if labels[k] >= 0}
        ba = _union_bubble([bubbles[k] for k in merged[gi]])
        for gj in range(gi + 1, len(merged)):
            bx0, by0, bx1, by1 = _bbox([lines[k] for k in merged[gj]])
            lb = {labels[k] for k in merged[gj] if labels[k] >= 0}
            bb = _union_bubble([bubbles[k] for k in merged[gj]])
            if (la or lb) and not (la & lb):
                # 不同连通域：只有"气泡框几乎重合、大小也相当"才算同一个气泡被切开；
                # 嵌套气泡（一大一小）在版面上常常重叠，不能合。
                if not (ba and bb and _same_bubble(ba, bb)):
                    continue
            if _color_conflict(lines[merged[gi][0]], lines[merged[gj][0]]):
                continue
            if tight and (any(_big_line(lines[k]) for k in merged[gi])
                          != any(_big_line(lines[k]) for k in merged[gj])):
                continue
            if not _aligned_groups([lines[k] for k in merged[gi]],
                                   [lines[k] for k in merged[gj]], tight):
                continue
            flags = {_kata_short(lines[k]) for k in merged[gi] + merged[gj]}
            if len(flags) > 1:
                continue
            if _sparse_ratio([lines[k] for k in merged[gi] + merged[gj]]) > _SPARSE_MAX:
                continue
            ix = max(0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0, min(ay1, by1) - max(ay0, by0))
            small = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
            if small > 0 and ix * iy > float(cfg.merge_overlap_ratio) * small:
                uf2.union(gi, gj)
    groups: dict[int, list[int]] = {}
    for gi, g in enumerate(merged):
        groups.setdefault(uf2.find(gi), []).extend(g)
    return list(groups.values())


def _merge_same_bubble(lines: list[Region], keys: list[list[int]],
                       bubbles: list, tight: bool, lean: bool) -> list[list[int]]:
    """(3b) 气泡框高度重合的组一定是同一个气泡里的两段（label 判歪、OCR 跨边缘）。

    这一遍专门兜住"同一处画出两段译文"的叠字。lean=True 时跳过。
    """
    uf3 = UnionFind(len(keys))
    for a in range(len(keys)):
        if lean:
            break
        ba = _union_bubble([bubbles[k] for k in keys[a]])
        if not ba:
            continue
        for b in range(a + 1, len(keys)):
            bb = _union_bubble([bubbles[k] for k in keys[b]])
            if not bb:
                continue
            if _iou(ba, bb) < _SAME_BUBBLE_IOU:
                # 同一气泡被切成两段时，两个气泡框经常是同一片白的不同裁剪，
                # IoU 只有 0.26 左右，用"文字框落在对方气泡框里"补一刀。
                ax0, ay0, ax1, ay1 = _bbox([lines[k] for k in keys[a]])
                bx0, by0, bx1, by1 = _bbox([lines[k] for k in keys[b]])
                ca = _inside_frac((ax0, ay0, ax1, ay1), bb)
                cb = _inside_frac((bx0, by0, bx1, by1), ba)
                if not (ca >= 0.90 or cb >= 0.90):
                    continue
            aa = (ba[2] - ba[0]) * (ba[3] - ba[1])
            ab = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if aa and ab and max(aa, ab) / min(aa, ab) > 2.2:
                continue      # 一大一小套在一起 = 两个气泡，不能合
            ax0, ay0, ax1, ay1 = _bbox([lines[k] for k in keys[a]])
            bx0, by0, bx1, by1 = _bbox([lines[k] for k in keys[b]])
            inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
            small = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
            if small and inter / small > 0.75:
                continue      # 一个完全套在另一个里面 = 嵌套气泡，各自排版
            da = {lines[k].direction for k in keys[a]}
            db = {lines[k].direction for k in keys[b]}
            if da and db and not (da & db):
                continue
            if _color_conflict(lines[keys[a][0]], lines[keys[b][0]]):
                continue
            if not _aligned_groups([lines[k] for k in keys[a]],
                                   [lines[k] for k in keys[b]], tight):
                continue
            flags = {_kata_short(lines[k]) for k in keys[a] + keys[b]}
            if len(flags) > 1:
                continue
            if _sparse_ratio([lines[k] for k in keys[a] + keys[b]]) > _SPARSE_MAX:
                continue
            # 气泡框 IoU ≥ 0.4 = 同一个泡被字笔画切成两块，必须合（否则小块组
            # 会在 _sanitize 里被气泡框去重丢掉）；真嵌套泡已被 2.2 倍面积门挡住。
            if _iou(ba, bb) >= 0.40:
                uf3.union(a, b)
                continue
            if small and inter / small > 0.75:
                continue
            uf3.union(a, b)
    buckets: dict[int, list[int]] = {}
    for gi, g in enumerate(keys):
        buckets.setdefault(uf3.find(gi), []).extend(g)
    return list(buckets.values())


def _build_regions(lines: list[Region], buckets: list[list[int]],
                   bubbles: list, fills: list, labels: list[int]) -> list[Region]:
    """把最终分组合成 Region：文字、朝向、字色、气泡范围。"""
    out: list[Region] = []
    for idx in buckets:
        g = [lines[k] for k in idx]
        vertical = mostly_vertical(g)
        ordered = _dedupe_lines(sort_group(g, vertical))
        text = ("" if vertical else " ").join(r.source_text for r in ordered if r.source_text)
        if not text:
            continue
        reg = Region(
            quad=envelope(ordered),
            angle=_group_angle(ordered),
            direction="v" if vertical else "h",
            source_text=text,
            prob=float(np.mean([r.prob for r in ordered])),
            lines=ordered,
        )
        # 字色随行：取组内第一个采到色的行，否则 render 只能黑/白二选一
        fg = _group_fg(ordered)
        if fg is not None:
            reg.fg_color = fg
            bgs = [l.bg_color for l in ordered if l.bg_color is not None]
            if bgs:
                reg.bg_color = bgs[0]
        # 气泡范围 = 组内各行的气泡框并集；填充率取平均
        bs = [bubbles[k] for k in idx if bubbles[k]]
        if bs:
            reg.bubble = (
                min(b[0] for b in bs),
                min(b[1] for b in bs),
                max(b[2] for b in bs),
                max(b[3] for b in bs),
            )
            reg.bubble_fill = float(np.mean([fills[k] for k in idx]))
        lab_ids = [labels[k] for k in idx if labels[k] >= 0]
        reg.bubble_label = lab_ids[0] if lab_ids else -1
        out.append(reg)
    out.sort(key=lambda r: (r.rect[1], r.rect[0]))
    return out


def _rect_gap(a, b) -> float:
    """两 rect 的间隙（重叠=0）；MMT `Polygon.distance` 的轴对齐近似。"""
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def _same_balloon(a: Region, b: Region) -> bool:
    """两个区是否在**同一个气泡**里（③ 修复：跨泡误合闸门）。

    MTT `textline_merge` 只有几何判据，没有气泡概念，所以它天然会把相邻两泡
    并成一段；我们的 `assign_bubbles` 给了每个区 `bubble`（气球外框）与
    `bubble_label`（白色连通域 id），这才是「同框」的硬证据。
    门槛 0.30 与 `merge_lines` 里 uf3 判定「同一气泡」的口径一致：
    - 同泡被字笔画切成两块时，两个气泡框是同一片白的两次裁剪，IoU 常 ≥0.4；
    - 相邻两泡（07 号 P1/P9 只隔 8px）IoU 实测 0.01，必须拦住。
    任一方没有气泡证据（detector 漏检/透明泡）→ 放行，保持旧行为，
    避免误伤本来就靠几何兜底的页。
    """
    ba, bb = a.bubble, b.bubble
    if ba is None or bb is None:
        return True
    la = int(getattr(a, "bubble_label", -1) or -1)
    lb = int(getattr(b, "bubble_label", -1) or -1)
    if la >= 0 and lb >= 0 and la == lb and _iou(ba, bb) >= 0.10:
        # 同一白色连通域（被字切成两半的泡）也算同泡；但仍要一点位置重合，
        # 防止「隔着白缝连通」的两个泡共享同一 label。
        return True
    # 2026-11-16：同实例 + **矩形互相重叠** → 必然是同一段文字。
    # 两个不同气泡的正文区不会互相压住（它们有各自的泡壁），而同一泡被字笔画
    # 切成两块时，两个框常常横向重叠一点（24 号「フォレスティエ……」/「いいよね……」
    # 在同一个云朵泡里，两个检测框 x 重叠 5px、y 几乎全同，IoU 却只有 0.05）。
    # 07 号那三个被同一实例罩住的独立泡，框之间有空隙 → 不受影响。
    # 同一个气泡框内含**并排**的两块文字时，那不是"同泡"，是两个贴住的泡
    # （12 号顶部「IT REALLY…」/「…LOOKS GOOD ON YOU…」共用一个检测框）。
    if not _aligned_groups(a.lines or [a], b.lines or [b]):
        return False
    ia = int(getattr(a, "bubble_inst", -1) or -1)
    ib = int(getattr(b, "bubble_inst", -1) or -1)
    if ia >= 0 and ia == ib:
        ax0, ay0, ax1, ay1 = a.rect
        bx0, by0, bx1, by1 = b.rect
        if min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0):
            return True
    return _iou(ba, bb) >= _SAME_BUBBLE_IOU


def _bubble_clusters(idxs: list[int], regions: list[Region],
                     vertical: bool) -> list[list[int]]:
    """把一组 region 下标按「同一气泡」聚成簇，簇之间按阅读顺序排列。

    返回 [[原下标…], …]：簇内 = 同一个泡（可以放心合并成一段），
    簇间 = 不同泡（绝不合并，但文本拼接时保持「先泡、后行」的顺序）。
    """
    parent = list(range(len(idxs)))

    def find(t: int) -> int:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for x in range(len(idxs)):
        for y in range(x + 1, len(idxs)):
            if _same_balloon(regions[idxs[x]], regions[idxs[y]]):
                rx, ry = find(x), find(y)
                if rx != ry:
                    parent[rx] = ry
    buckets: dict[int, list[int]] = {}
    for t in range(len(idxs)):
        buckets.setdefault(find(t), []).append(idxs[t])
    # 簇间顺序：横排先上后下、再左后右；竖排先上后下、再**右**后左（日式竖排）
    def key(part: list[int]):
        rs = [regions[i] for i in part]
        y0 = min(float(r.rect[1]) for r in rs)
        x0 = min(float(r.rect[0]) for r in rs)
        x1 = max(float(r.rect[2]) for r in rs)
        return (y0, -x1 if vertical else x0)

    return sorted(buckets.values(), key=key)


def _mst_union_edges(idxs: list[int], regions: list[Region],
                     short: float) -> list[tuple[int, int]]:
    """③ 第二阶段：MMT `textline_merge/__init__.py::split_text_region` 的轴对齐简化版。

    先按合格边建 Kruskal 最小生成树（MST 天然无环，不会像 uf 两两合并那样形成
    「A-B 近、B-C 近、A-C 远」的传递链），再按 MMT 的距离离群判据检查最大边：
      - `max_d <= mean + 2σ` 或 `max_d <= 1.5×字号`，且 `σ < max(0.3×字号+5, 5)`
        → 全组合并；
      - 否则切断最大边，对两个连通分量递归（σ=2、γ=0.5 均取自 MMT 源码）。
    「字号」这里用组内行高中位数 `short`。
    """
    n = len(idxs)
    if n < 2:
        return []
    cand = []
    for x in range(n):
        for y in range(x + 1, n):
            i, j = idxs[x], idxs[y]
            a, b = regions[i], regions[j]
            if a.direction != b.direction or _color_conflict(a, b):
                continue
            if _sparse_ratio([a, b]) > _SPARSE_MAX:
                continue
            d = _rect_gap(a.rect, b.rect)
            if d <= short * 1.5:                 # MMT case 2: (1+gamma)*font_size
                cand.append((d, x, y))
    if not cand:
        return []
    parent = list(range(n))

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    mst = []
    for d, x, y in sorted(cand):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
            mst.append((d, x, y))
    if not mst:
        return []
    ds = np.array([e[0] for e in mst], dtype=float)
    mean, std = float(ds.mean()), float(ds.std())
    std_thr = max(0.3 * short + 5.0, 5.0)
    max_d = float(ds.max())
    if (max_d <= mean + 2 * std or max_d <= short * 1.5) and std < std_thr:
        return [(idxs[x], idxs[y]) for _, x, y in mst]

    # 最大边离群：切断它，对两个连通分量递归
    p2 = list(range(n))

    def f2(t):
        while p2[t] != t:
            p2[t] = p2[p2[t]]
            t = p2[t]
        return t

    for _, x, y in mst[:-1]:
        rx, ry = f2(x), f2(y)
        if rx != ry:
            p2[rx] = ry
    comps: dict[int, list[int]] = {}
    for t in range(n):
        comps.setdefault(f2(t), []).append(t)
    out: list[tuple[int, int]] = []
    for comp in comps.values():
        if len(comp) < 2:
            continue
        sub = [idxs[t] for t in comp]
        spans = [min(l.width, l.height)
                 for k in sub for l in (regions[k].lines or [regions[k]])]
        s2 = float(np.median(spans)) if spans else short
        out.extend(_mst_union_edges(sub, regions, s2))
    return out


def merge_by_instance(regions: list[Region], cfg: Config) -> list[Region]:
    """③ 第一阶段：同一 Koharu 实例的多个 region 按几何确认后合并。

    背景：`assign_bubbles` 用 detector bbox + 白色连通域打 label，相切泡会连成
    一片、透明泡找不到白区，于是 `merge_lines` 后面挂了一串 uf2/uf3 护栏补漏。
    `signals.assign` 在擦除前给每个 region 挂了 `bubble_inst`（Koharu 实例 id，
    同泡共享同一 mask 对象）—— 这是比白色连通域可靠得多的「同框」身份。

    顺序上 `signals.assign` 在 merge_lines **之后**，所以这里做擦除/翻译前的
    二次分组：**实例定大边界（不同实例绝不合并）→ 气泡定真边界 → 几何确认是不是同一段**。
    无实例（-1，无轮廓透底泡等 Koharu 漏检）完全不参与，保留原分组。

    ⚠️ 实例 ≠ 气泡：Koharu 常把一个实例覆盖到相邻两三个气泡上（07 号实测
    P2/P8/P10 三泡同实例），只靠几何会把它们并成一段、文本按 y 交叉成乱句。
    所以实例内先 `_bubble_clusters` 按气泡切簇，MST 只在簇内跑；文本按
    「先泡、后行」拼接。`HY_NO_BUBBLE_GATE=1` 可关掉这两层（回退 v11）。

    合并条件（保守）：同 direction、字色不冲突、拟声词标记一致、
    包围盒间隙 ≤ 组内行高中位数 × merge_gap_ratio、稀疏比不超 _SPARSE_MAX。
    字段继承：erase_mode 取保守（任一 lama 则 lama），sig/orig_fs 取组内代表值。
    """
    import os

    if env_flag("NO_INSTANCE_MERGE"):
        return regions
    n = len(regions)
    uf = UnionFind(n)
    by_inst: dict[int, list[int]] = {}
    for i, r in enumerate(regions):
        inst = int(getattr(r, "bubble_inst", -1) or -1)
        if inst >= 0:
            by_inst.setdefault(inst, []).append(i)

    any_merge = False
    gate_on = not env_flag("NO_BUBBLE_GATE")
    for inst, idxs in by_inst.items():
        if len(idxs) < 2:
            continue
        spans = [min(l.width, l.height)
                 for i in idxs for l in (regions[i].lines or [regions[i]])]
        short = float(np.median(spans)) if spans else 20.0
        # ③ 第二阶段：MST 离群切分替代 uf 两两合并，防「近-近-远」传递链。
        # `_kata_short` 在实例内豁免（实例 id 已证明同框，19 号紧邻竖列曾被误伤）。
        # ③ 修复（11-16）：实例只说明「Koharu 把这两块当一片」，不代表同一个气泡
        # ——相邻泡常被同一个实例罩住（07 号 P2/P8/P10 三泡合一）。所以先把
        # 实例内按气泡身份切簇，MST 只在簇内跑，跨簇永不合并。
        clusters = (_bubble_clusters(idxs, regions, regions[idxs[0]].direction == "v")
                    if gate_on else [idxs])
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            for i, j in _mst_union_edges(cluster, regions, short):
                uf.union(i, j)
                any_merge = True
    if not any_merge:
        return regions

    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(uf.find(i), []).append(i)

    out: list[Region] = []
    for idxs in buckets.values():
        g = [regions[i] for i in idxs]
        if len(g) == 1:
            out.append(g[0])
            continue
        vertical = mostly_vertical([l for r in g for l in (r.lines or [r])])
        # ③ 修复：拼文本时按「先泡、后行」两级排序。原来把整组行丢进 sort_group，
        # 多泡合并时按全局 y 排序会让两个泡的行交叉（07 号
        # 「BEEP! BEEP! DETECTED THE ENTIRE SMOKE AT ACADEMY A NON-…」）。
        lines: list[Region] = []
        for part in (_bubble_clusters(idxs, regions, vertical) if gate_on else [idxs]):
            part_lines: list[Region] = []
            for i in part:
                part_lines.extend(regions[i].lines or [regions[i]])
            lines.extend(sort_group(part_lines, vertical))
        ordered = _dedupe_lines(lines)
        text = ("" if vertical else " ").join(
            r.source_text for r in ordered if r.source_text)
        if not text:
            out.extend(g)
            continue
        reg = Region(
            quad=envelope(ordered),
            angle=_group_angle(ordered),
            direction="v" if vertical else "h",
            source_text=text,
            prob=float(np.mean([r.prob for r in ordered])),
            lines=ordered,
        )
        fg = _group_fg(ordered)
        if fg is not None:
            reg.fg_color = fg
        bgs = [l.bg_color for l in ordered if l.bg_color is not None]
        if bgs:
            reg.bg_color = bgs[0]
        bs = [r.bubble for r in g if r.bubble]
        if bs:
            reg.bubble = (min(b[0] for b in bs), min(b[1] for b in bs),
                          max(b[2] for b in bs), max(b[3] for b in bs))
            reg.bubble_fill = float(np.mean([r.bubble_fill for r in g if r.bubble]))
        reg.bubble_label = next((r.bubble_label for r in g if r.bubble_label >= 0), -1)
        reg.in_bubble = any(r.in_bubble for r in g)
        reg.bubble_inst = int(getattr(g[0], "bubble_inst", -1) or -1)
        reg.bubble_mask = next(
            (r.bubble_mask for r in g if r.bubble_mask is not None), None)
        # 信号继承：默认 lama 是安全方向，任一子区判 lama 就整体 lama。
        reg.erase_mode = ("lama" if any(r.erase_mode == "lama" for r in g)
                          else (g[0].erase_mode or ""))
        reg.sig = dict(g[0].sig or {})
        ofs = [float(getattr(r, "orig_fs", 0) or 0) for r in g]
        ofs = [v for v in ofs if v > 0]
        reg.orig_fs = float(np.median(ofs)) if ofs else 0.0
        reg.has_outline = any(getattr(r, "has_outline", False) for r in g)
        reg.halo = next((getattr(r, "halo", 0) for r in g if getattr(r, "halo", 0)), 0)
        reg.halo_px = max((getattr(r, "halo_px", 0) for r in g), default=0)
        out.append(reg)
    out.sort(key=lambda r: (r.rect[1], r.rect[0]))
    return out


def _edge_white(gray: np.ndarray, box, side: str, thick: int, thresh: int = 200) -> bool:
    x0, y0, x1, y1 = box
    h, w = gray.shape[:2]
    if side in ("t", "b"):
        y = y0 - thick if side == "t" else y1
        ya, yb = max(0, y), min(h, y + thick)
        if yb <= ya:
            return False
        strip = gray[ya:yb, max(0, x0) : min(w, x1)]
    else:
        x = x0 - thick if side == "l" else x1
        xa, xb = max(0, x), min(w, x + thick)
        if xb <= xa:
            return False
        strip = gray[max(0, y0) : min(h, y1), xa:xb]
    if strip.size == 0:
        return False
    # 要求整条都是白的（不是"九成白"）：气泡轮廓是细黑线，只占几个像素，
    # 按占比判会直接跨过描边钻进隔壁气泡里。
    return float(strip.min()) >= thresh


def grow_box(gray: np.ndarray, box, max_ratio: float = 2.6, thresh: int = 200):
    """把气泡框沿着白色区域向外长到轮廓线为止。

    逐行裁出来的气泡框经常只剩文字那一竖条（2.png 中间气泡实测宽度只有真实的一半），
    字就被挤成很窄的一列。这里朝四个方向试探性地长，碰到黑描边/画面就停。
    """
    x0, y0, x1, y1 = box
    h, w = gray.shape[:2]
    base = max(1, (x1 - x0) * (y1 - y0))
    thick = max(2, int(min(x1 - x0, y1 - y0) * 0.05))
    for _ in range(80):
        if (x1 - x0) * (y1 - y0) > base * max_ratio:
            break
        moved = False
        if y0 - thick >= 0 and _edge_white(gray, (x0, y0, x1, y1), "t", thick, thresh):
            y0 -= thick
            moved = True
        if y1 + thick <= h and _edge_white(gray, (x0, y0, x1, y1), "b", thick, thresh):
            y1 += thick
            moved = True
        if x0 - thick >= 0 and _edge_white(gray, (x0, y0, x1, y1), "l", thick, thresh):
            x0 -= thick
            moved = True
        if x1 + thick <= w and _edge_white(gray, (x0, y0, x1, y1), "r", thick, thresh):
            x1 += thick
            moved = True
        if not moved:
            break
    return (int(x0), int(y0), int(x1), int(y1))


def _inside_frac(box, host) -> float:
    """box 有多少面积落在 host 里（0..1）。"""
    ix = max(0, min(box[2], host[2]) - max(box[0], host[0]))
    iy = max(0, min(box[3], host[3]) - max(box[1], host[1]))
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    return (ix * iy) / float(area)


def _typeset_together(a: Region, b: Region, gap_ratio: float = 1.6) -> bool:
    """两行是不是"同一段话"——用排版关系判断，不依赖气泡形状。

    同一段话的行：高度相近、在同一条轴上对齐（横排看 x 区间重叠，竖排看 y 区间重叠），
    且间距不超过一个字高。两条不满足就宁可分开翻译：分成两段最多是断句难看，
    拼成一段会直接叠字。
    """
    ra, rb = a.rect, b.rect
    wa, ha = max(1, ra[2] - ra[0]), max(1, ra[3] - ra[1])
    wb, hb = max(1, rb[2] - rb[0]), max(1, rb[3] - rb[1])
    if _nested_box(ra, rb, 0.85):
        return False
    vertical = a.direction == "v" or b.direction == "v"
    if vertical:
        if max(wa, wb) > 3.0 * min(wa, wb):
            return False
        oy = min(ra[3], rb[3]) - max(ra[1], rb[1])
        if oy < 0.3 * min(ha, hb):
            return False
        gap = max(0, max(ra[0], rb[0]) - min(ra[2], rb[2]))
        return gap <= gap_ratio * max(wa, wb)
    if max(ha, hb) > 3.0 * min(ha, hb):
        return False
    ox = min(ra[2], rb[2]) - max(ra[0], rb[0])
    if ox < 0.3 * min(wa, wb):
        return False
    gap = max(0, max(ra[1], rb[1]) - min(ra[3], rb[3]))
    return gap <= gap_ratio * max(ha, hb)



def _nested_box(a, b, thresh: float = 0.7) -> bool:
    """一个框是否大部分落在另一个框里 —— 两个气泡叠在一起时它们共用同一片白色连通域，
    label 相同，但它们是两个独立气泡，不能合并成一段话。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return False
    sa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    sb = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(sa, sb) > thresh


def _same_bubble(a, b, iou_thresh: float = 0.65) -> bool:
    if _iou(a, b) < iou_thresh:
        return False
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if area_a <= 0 or area_b <= 0:
        return False
    ratio = area_a / area_b
    return 0.7 <= ratio <= 1.45


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _line_angle(q) -> float:
    """四边形长边方向角，归一到 -45..45（竖排的长边是竖直的，等价于 90°-x）。"""
    q = np.asarray(q, np.float32)
    best, bl = 0.0, 0.0
    for k in range(4):
        v = q[(k + 1) % 4] - q[k]
        n = float(np.hypot(v[0], v[1]))
        if n > bl:
            bl, best = n, float(np.degrees(np.arctan2(v[1], v[0])))
    while best > 90:
        best -= 180
    while best <= -90:
        best += 180
    if best > 45:
        best -= 90
    elif best <= -45:
        best += 90
    return best


def _group_angle(lines_) -> float:
    """整组的倾斜角；各行不一致（>5°）就返回 0，宁可不转。

    只在 [8°, 45°] 区间启用：实测单字的框角度抖动可达 ±5°（24 号「お」10.1°），
    所以只用"行数 ≥2 或文本 ≥4 字"的组，噪声才足够小。
    """
    if not lines_:
        return 0.0
    # 单字/超短文本的角度是噪声（24 号「お」实测 10.1°），不参与旋转
    if (len(lines_) < 2
            and len("".join((getattr(l, "source_text", "") or "") for l in lines_)) < 4):
        return 0.0
    # 只用**细长框**估角度：正方框（12 号「IT」41×43）的长边方向是随机噪声，
    # 混进来会把一致性检查顶掉。
    cands = []
    for l in lines_:
        q = getattr(l, "quad", None)
        if q is None:
            continue
        q = np.asarray(q, np.float32)
        edges = sorted(float(np.hypot(*(q[(k + 1) % 4] - q[k]))) for k in range(4))
        if edges[3] <= 1.5 * max(1.0, edges[1]):     # 长边/短边 < 1.5 → 太方正，弃用
            continue
        cands.append((edges[3], _line_angle(q)))
    if not cands:
        return 0.0
    # 用中位数而不是"最长边那行"：同一组的行角度有 ±3° 抖动（16 号四行
    # -12.3/-16.7/-17.6/-19.2），以最长边为基准会把整组否掉。
    ref = float(np.median([a for _, a in cands]))
    if any(abs(a - ref) > _ROT_SPREAD for _, a in cands):
        return 0.0
    return ref if _ROT_MIN <= abs(ref) <= _ROT_MAX else 0.0


def _aligned_spans(a: list[tuple], b: list[tuple], char: float, axis: str,
                   tight: bool = False) -> bool:
    """两组矩形在 `axis` 上是否“对齐”：中心、或两侧边缘相差 < 容差。

    `_aligned`（比两行）和 `_aligned_groups`（比两组）共用这一条判据 ——
    容差写两遍的话，改一处漏一处就会重演 12 号“两个气泡被并成一段”。

    `tight=True` 时容差再受“较窄那组跨度”封顶：min(ALIGN_TOL×char,
    ALIGN_WIDTH_CAP×min(span))。`char` 是行高/字高，受检测分辨率影响能差 30%，
    单靠它会把“并排但错开半列”的两块判成对齐（30 号左下：43.5 容差放过
    31px 错位，而 MTT 日志里这页是分两块）。

    **只在整页没有任何气泡证据时启用**（见 `merge_lines` 的 `tight`）：有气泡框
    的页由 label 提供结构证据，几何可以松；完全没有证据时几何必须收紧。
    反例是 19/24/29/35 的封面艺术字标题（`ぷりこねっ! ★☆よ りだいよ`，字号
    130px、错位 281px）——收紧会把标题拆成单行，拆完不再满足 `is_sfx` 的
    条件，反而被当正文翻成大字盖住画面。
    """
    lo, hi = (0, 2) if axis == "h" else (1, 3)
    a0 = min(r[lo] for r in a)
    a1 = max(r[hi] for r in a)
    b0 = min(r[lo] for r in b)
    b1 = max(r[hi] for r in b)
    tol = ALIGN_TOL * char
    if tight:
        tol = min(tol, ALIGN_WIDTH_CAP * min(a1 - a0, b1 - b0))
    return (abs((a0 + a1) / 2.0 - (b0 + b1) / 2.0) < tol
            or abs(a0 - b0) < tol or abs(a1 - b1) < tol)


def _aligned_groups(ga: list, gb: list, tight: bool = False) -> bool:
    """两组是否排在同一列/行上（字号取**组内行高中位数**）。

    不能拿组 bbox 的高度当字号：多行组的 bbox 高会把容差撑大（12 号两组
    bbox 高 79/114 → 1.5×char 达 118，正好放过 109 的错位）。
    """
    la, lb = ga[0], gb[0]
    if la.direction != lb.direction:
        return True
    axis = la.direction
    # h 比行高（rect[3]-rect[1]），v 比列宽（rect[2]-rect[0]）
    dim = 3 if axis == "h" else 2
    char = float(np.median([max(1.0, l.rect[dim] - l.rect[dim - 2]) for l in ga + gb]))
    return _aligned_spans([l.rect for l in ga], [l.rect for l in gb], char, axis, tight)


def _aligned(a, b, tight: bool = False) -> bool:
    """同向两行是否"排在同一列/行上"——MTT `quadrilateral_can_merge_region` 的对齐条件
    （`generic.py:674-685`，axis-aligned 分支）：中心、或左右（上下）边缘对齐才合并。

    我们原来两两合并只看"间隙够小"，斜着贴在一起的两块也会并（12 号顶部
    「IT REALLY…」与「…LOOKS GOOD ON YOU…」是**两个气泡**，x 只交叠 4px、
    y 相接，结果被并成一段，译文只剩「确实如此」）。
    """
    if a.direction != b.direction:
        return True          # 方向不同由别的闸门负责
    if a.direction == "h":
        char = max(1.0, min(a.height, b.height))
    else:
        char = max(1.0, min(a.width, b.width))
    return _aligned_spans([a.rect], [b.rect], char, a.direction, tight)


def _contain(a, b) -> float:
    """交面积 / 较小框面积（包含度）。一个框被另一个包住时接近 1。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def _dedupe_lines(lines_):
    """去掉「同一行被检测了两次」的重复行（黑底白字最常发生）。

    判据：两行矩形 IoU > 0.35 **且** 一行文本是另一行的前缀（或反之）→ 保留更完整的。

    12 号实测：黑底白字「KNOCKS ME OFF MY FEET!!!」被检成六段，其中三对是重复
    （`KNC ⊂ KNOCKS`、`ME O ⊂ ME OFF MY`、`FEE ⊂ FEET!!!`，IoU 0.41–0.43），
    拼起来变成 `KNC KNOCKS ME OFF MY ME O FEE FEET!!!`。
    前缀关系是强判据：同一气泡里上下两行正常文本不会互为前缀，所以不会误删。

    MTT 没有这一步：它的 `split_text_region` 只在「距离 > 1.5×字号」处切，
    重复行距离≈0，属于它认为"最该合并"的情形，同样切不掉。
    """
    keep: list = []
    for ln in lines_:
        merged = False
        for i, k in enumerate(keep):
            # 用「交面积 / 较小框面积」而不是 IoU：短框被长框**包住**时 IoU 只有 0.3
            # 左右（区7「the」⊂「the cult」），会被漏掉；包含度 0.6 才能抓住。
            if _contain(k.rect, ln.rect) <= _DEDUPE_CONTAIN:
                continue
            a = (k.source_text or "").strip()
            b = (ln.source_text or "").strip()
            if not a or not b:
                continue
            # 文本相似度而不是"前缀"：同一行两次检测常有个别字读错
            # （12 号「KNC」vs「KNOCKS」，第 3 个字符就不同，前缀判据漏掉）。
            # 80% 以上的相似度已能确认是同一行；真正上下相邻的两行文本差异大，
            # 不会被误删。
            if _similar(a, b):
                if len(b) > len(a):
                    keep[i] = ln          # 保留覆盖更全的那行
                merged = True
                break
        if not merged:
            keep.append(ln)
    return keep


def _similar(a: str, b: str) -> bool:
    """两段文本是不是"同一行的两次识别"（允许个别字读错）。"""
    if a.startswith(b) or b.startswith(a):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= TEXT_SIM_MIN


def _union_bubble(bs) -> tuple[int, int, int, int] | None:
    bs = [b for b in bs if b]
    if not bs:
        return None
    return (
        min(b[0] for b in bs),
        min(b[1] for b in bs),
        max(b[2] for b in bs),
        max(b[3] for b in bs),
    )


def _bbox(g: list[Region]) -> tuple[int, int, int, int]:
    return (
        min(r.rect[0] for r in g),
        min(r.rect[1] for r in g),
        max(r.rect[2] for r in g),
        max(r.rect[3] for r in g),
    )


def sort_group(g: list[Region], vertical: bool) -> list[Region]:
    """竖排：列从右到左、列内从上到下；横排：行从上到下、行内从左到右。"""
    if vertical:
        return sorted(g, key=lambda r: (-(r.rect[0] + r.rect[2]) / 2, r.rect[1]))
    return sorted(g, key=lambda r: ((r.rect[1] + r.rect[3]) / 2, r.rect[0]))


_NOISE = re.compile(r"[^\w\u3040-\u30ff\u3400-\u9fff]")
_KATA = re.compile(r"[\u30a0-\u30ff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_KANJI = re.compile(r"[\u3400-\u9fff]")
# 与 pipeline.py 的同名常量保持一致：压图的拉丁短文本（如 03 号「EH」）
# 照常翻译，is_sfx 的拟声词保留只针对日文假名类。
_LATIN_WORD = re.compile(r"[A-Za-z]")


def _kata_short(line: Region) -> bool:
    """行级"片假名短句"（拟声词特征）：≤8 字、无汉字、几乎全片假名。
    是 is_sfx 规则 2 的行级版——用在合并阶段，拦住"拟声词行和台词行
    并成一个区"（24 号：ザワ 列和 ミリ先生！列并区 → 整区判 sfx →
    透明泡台词被跳过）。不含 in_bubble 信号（合并阶段还没算）。"""
    t = (line.source_text or "").strip()
    core = _NOISE.sub("", t)
    if not core or len(core) > 8:
        return False
    if _KANJI.search(core):
        return False
    return _KANA.search(core) is not None and len(_KATA.findall(core)) >= max(2, len(core) - 1)


def is_sfx(region: Region) -> bool:
    """拟声词/音效字（ドン、ッ、キャッ…）判定。

    真实的气泡对话再短也有标点或平假名，所以两条判据都要求**短**（≤8 字）：
    1. 不在气球里（压在画面上）——主信号；
    2. 在气球里但几乎全是片假名。
    「あのさ」这种纯平假名短句是台词，不能误判。
    """
    t = (region.source_text or "").strip()
    # 判长度时先去掉标点和空格："*BO-ING*" 是 5 个字母不是 9 个字符
    core = _NOISE.sub("", t)
    if not core or len(core) > 8:
        return False
    # 主信号：文字不在气球框里（直接压在画面上）。用检测器的气球框判断，
    # 而不是"有没有白色连通域"——后者对地板留白也会给一个紧贴文字的框。
    # 拉丁字母例外（MMT 行为对齐）：拉丁短文本压图照常翻译（MMT 的翻译
    # prompt 明确要求把 SFX 翻成目标语拟声词，03 号深泡「EH」实测），
    # 拟声词保留只针对日文假名类。
    if not region.in_bubble and not _LATIN_WORD.search(core):
        return True
    kata = len(_KATA.findall(core))
    if _KANJI.search(core) or _KANA.search(core) is None:
        return False
    return kata >= max(2, len(core) - 1)


def _white_instances(gray: np.ndarray, white_thresh: int = 205):
    """白色连通域清单（id, x, y, w, h, area），面积太小的直接丢掉。

    曾经试过"距离变换 + 分水岭"把粘连气泡切成实例：实测 226ms（i3 上约 1s），
    而且对**大幅重叠**的嵌套气泡切不开（两者之间没有明显的颈部），
    所以气泡归属改由排版关系判断（见 _typeset_together），这里只做最便宜的分组。
    """
    white = (gray >= white_thresh).astype(np.uint8)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    return white, lab, [tuple(int(v) for v in s) for s in stats[1:]]


def label_bubbles(
    img: np.ndarray, lines: list[Region], white_thresh: int = 205
) -> list[tuple[tuple[int, int, int, int] | None, float, int]]:
    """给每个文本行找它所属的气泡：返回 (bbox, 填充率, 连通域 label)。

    气泡 label 是"这一行属于哪个气泡"的唯一身份。合并阶段用它把相邻但
    **不同**气泡的行分开——否则两个相切的椭圆会被并成一段译文横跨两泡。

    bbox 会被裁剪到"文字框适度外扩"的范围：气泡的白色连通域常常顺着网点
    缝隙连到版面留白，不裁剪就会拿到一个巨大矩形，字号被放大、字画到气泡外。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, inst, comps = _white_instances(gray, white_thresh)
    stats = [(i, c[0], c[1], c[2], c[3], c[4]) for i, c in enumerate(comps, start=1)]

    out: list[tuple[tuple[int, int, int, int] | None, float, int]] = []
    for region in lines:
        x0, y0, x1, y1 = region.rect
        area = max(1, (x1 - x0) * (y1 - y0))
        rw, rh = max(1, x1 - x0), max(1, y1 - y0)
        # 允许气泡往外长多少：横向半行宽、纵向半行高，另加固定余量
        ex, ey = int(rw * 0.45) + 16, int(rh * 0.5) + 16
        ax0, ay0, ax1, ay1 = x0 - ex, y0 - ey, x1 + ex, y1 + ey
        # 先用"文字框中心点所在的连通域"定归属：气泡内部是同一片白，
        # 同一气泡里的每一行都会落在同一个连通域上，比逐行挑最大重叠稳得多。
        cxp, cyp = int((x0 + x1) / 2), int((y0 + y1) / 2)
        seed = int(inst[min(h - 1, max(0, cyp)), min(w - 1, max(0, cxp))])
        if seed > 0:
            sx, sy, sw, sh, sa = comps[seed - 1]
            covers = (min(sx + sw, x1) - max(sx, x0)) > 0 and (min(sy + sh, y1) - max(sy, y0)) > 0
            if covers and sa >= 500 and sw < w * 0.95 and sh < h * 0.95:
                cx0, cy0 = max(sx, ax0), max(sy, ay0)
                cx1, cy1 = min(sx + sw, ax1), min(sy + sh, ay1)
                if cx1 - cx0 >= rw and cy1 - cy0 >= rh:
                    out.append(((int(cx0), int(cy0), int(cx1), int(cy1)), float(sa) / (sw * sh), seed))
                    continue

        best = None
        best_score = None
        for i, bx, by, bw, bh, a in stats:
            if a < 500 or bw > w * 0.95 or bh > h * 0.95:
                continue
            ix = max(0, min(bx + bw, x1) - max(bx, x0))
            iy = max(0, min(by + bh, y1) - max(by, y0))
            if ix * iy < 0.5 * area:
                continue
            # 裁剪到适度外扩范围：气泡白色连通域常顺着网点缝隙连到版面留白，
            # 不裁剪就会拿到巨大矩形，字号被放大、字画到气泡外。
            cx0, cy0 = max(bx, ax0), max(by, ay0)
            cx1, cy1 = min(bx + bw, ax1), min(by + bh, ay1)
            cw, ch = cx1 - cx0, cy1 - cy0
            if cw < rw or ch < rh:          # 裁得比文字框还小，说明这个连通域不是气泡
                continue
            clipped = cw * ch
            # 连通域远大于裁剪结果 = 我们身处一大片白区（版面留白），要惩罚
            outside = 1.0 - min(1.0, clipped / float(max(1, bw * bh)))
            score = clipped * (1.0 + 2.0 * outside)
            if best_score is None or score < best_score:
                best_score = score
                best = ((int(cx0), int(cy0), int(cx1), int(cy1)), float(a) / (bw * bh), int(i))
        out.append(best if best else (None, 1.0, -1))
    return out