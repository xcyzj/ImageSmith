"""相切气泡的"一句话"拼接。

问题：日漫里一句话经常被作者拆进两个上下相切的气泡（figure-8）。逐气泡翻译会得到
两段各自通顺、合起来别扭的句子；逐气泡排版又会把本该连贯的句子读成两句。

做法（只动翻译，不动排版）：
1. 找出"沿阅读方向相邻、横向高度重叠"的气泡对，判为同一句；
2. 把它们的原文拼起来送翻译（保住整句上下文）；
3. 按原文长度比例把译文切回各自的块，切口优先落在标点上。

排版仍然逐气泡进行——这是"文字永远在自己气泡里"的结构性保证，不能为了连贯去跨框画字。
"""
from __future__ import annotations

import re

from .ir import Region

_SPLIT_PUNCT = "，,。.、；;！!？?…—~～:："

# 拼接只在"两个气泡确实是一个句子"时发生，宁可不拼也不要拼错
_MAX_GAP_RATIO = 0.45       # 沿阅读方向的间隙 / 较短气泡的边长
_MIN_OVERLAP = 0.45         # 横向重叠 / 较窄气泡的宽度
_MAX_AREA_RATIO = 3.0


def _rect(r: Region):
    """并句判据用的矩形：**只信气泡检测器给的气泡框**，其余一律用文字框。

    气泡框比文字框大，用它判"两块是否相邻"更贴近真实气泡边界——17 号那两句
    分开的气泡台词（`By the way, I think an ice cream shop…` / `I DON'T THINK
    IT WOULD WORK OUT WELL…`）就是靠气泡框才判成一句、翻出来才连贯。

    但气泡框也可能来自 `label_bubbles` 的白色连通域（整格一片白），那不是气泡，
    只是"这片是白的"：30 号没有气泡框（检测器 0 框），白底框把 `458..595` 与
    `580..714` 糊成重叠 15px，于是旁白块和右边台词被当一句话翻、再按比例切回，
    切口只能猜。所以 `bubble_trusted` 由 pipeline 按"检测器有没有真的给出框"标记，
    与 merge 那边 `labels = ... if boxes else -1` 同一条原则。
    """
    if r.sig.get("bubble_trusted") and r.bubble:
        return r.bubble
    return r.rect


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _same_sentence(a: Region, b: Region) -> bool:
    """a 在 b 的"前一个阅读位置"（竖排=上，横排=左），且两者像同一句。"""
    if a.direction != b.direction:
        return False
    ab, bb = _rect(a), _rect(b)
    aw, ah = ab[2] - ab[0], ab[3] - ab[1]
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    if min(aw, ah, bw, bh) <= 0:
        return False
    if max(_area(ab), _area(bb)) / max(1.0, min(_area(ab), _area(bb))) > _MAX_AREA_RATIO:
        return False

    if a.direction == "v":
        gap = bb[1] - ab[3]                 # 正数 = 中间有空隙，负数 = 重叠
        if gap > _MAX_GAP_RATIO * min(ah, bh):
            return False
        if gap < -0.35 * min(ah, bh):       # 重叠太多，更像是嵌套而不是上下句
            return False
        ox = min(ab[2], bb[2]) - max(ab[0], bb[0])
        return ox >= _MIN_OVERLAP * min(aw, bw)

    gap = bb[0] - ab[2]                     # 横排：a 的左、b 的右
    if gap > _MAX_GAP_RATIO * min(aw, bw):
        return False
    if gap < -0.35 * min(aw, bw):
        return False
    oy = min(ab[3], bb[3]) - max(ab[1], bb[1])
    return oy >= _MIN_OVERLAP * min(ah, bh)


def stitch_groups(regions: list[Region]) -> list[list[Region]]:
    """把区域分成"要一起翻译"的组；顺序即阅读顺序。"""
    groups: list[list[Region]] = []
    used: set[int] = set()

    ordered = sorted(regions, key=lambda r: (_rect(r)[1], -_rect(r)[0]))
    for r in ordered:
        if id(r) in used:
            continue
        chain = [r]
        used.add(id(r))
        while True:
            tail = chain[-1]
            nxt = None
            for cand in ordered:
                if id(cand) in used:
                    continue
                if _same_sentence(tail, cand):
                    nxt = cand
                    break
            if nxt is None:
                break
            chain.append(nxt)
            used.add(id(nxt))
        groups.append(chain)
    return groups


def _chars(s: str) -> int:
    return len(re.sub(r"\s", "", s or ""))


def split_translation(joined: str, parts: list[str]) -> list[str]:
    """按原文长度比例把整句译文切回各气泡，切口优先落在标点后。"""
    if len(parts) == 1:
        return [joined]
    joined = (joined or "").strip()
    if not joined:
        return ["" for _ in parts]

    weights = [max(1, _chars(p)) for p in parts]
    total = float(sum(weights))
    out: list[str] = []
    start = 0
    for i, w in enumerate(weights[:-1]):
        remaining_parts = len(weights) - i - 1
        want = start + int(round(len(joined) * w / total))
        lo = max(start + 1, want - max(2, len(joined) // 8))
        hi = min(len(joined) - remaining_parts, want + max(2, len(joined) // 8))
        cut = None
        # 退化防御：真译可能比气泡组还短（百度实测），want/lo 会越过串尾，
        # 回扫循环 joined[pos-1] 直接 IndexError（2026-11-14 36 图真译基线实测）。
        want = min(want, len(joined))
        lo = min(lo, len(joined))
        for pos in range(want, hi):
            if joined[pos - 1] in _SPLIT_PUNCT:
                cut = pos
                break
        if cut is None:
            for pos in range(want, lo - 1, -1):
                if joined[pos - 1] in _SPLIT_PUNCT:
                    cut = pos
                    break
        if cut is None:
            cut = min(max(want, lo), hi) if hi >= lo else want
        cut = max(start + 1, min(cut, len(joined) - remaining_parts))
        out.append(joined[start:cut])
        start = min(cut, len(joined))
    out.append(joined[start:])
    return [s.strip() for s in out]
