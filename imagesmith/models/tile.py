"""长图（卷轴页）分块：把"整页级固定输入"的模型切成普通页尺寸的块。

为什么需要
----------
det（最长边 2048）、bubble（1024×1024）、CTD（1024×1024）、Koharu（1024×1024）
都是整页固定输入。1204×17392 的条漫进去，纵向被压 17 倍，**不是崩，是静默失效**：

| 模型 | 整页失效表现（真实条漫实测） |
|---|---|
| det | 整页检出 7 行，分块 217 行（漏 90% 的台词） |
| bubble | 顶部气泡外框漏检（只给紧框） |
| CTD | 文字区覆盖率 **0.000**（分块 0.05–0.11）→ lama 掩码归属失败 → 擦不净 |
| Koharu | 顶部画格糊成 **一个 199 万像素实例**（两个旁白共用）→ m_std 56.5 → 全走 lama、无平涂 |

设计取舍
--------
- 触发只看长宽比 ≥ `SCROLL_ASPECT`(3.0) 且超高：36 页实测最大 1.56，因此对现有基线零影响。
- 块高 `min(h, max(limit, w))`：块内最长边不超过 limit，等价于"这是一张普通页"，
  det 在块内**不缩放**（manga-image-translator 为凑 batch 正方形化，块内还要缩 0.71×，我们不用）。
- 重叠 `SCROLL_OVERLAP`(8%)：要大于两个行高，保证每行文字至少完整出现在一块里。
- **不丢任何框**：跨块的框交给整页坐标系的 merge 自愈（`merge_lines` 只看 rect，
  不知道块的存在；`_dedupe_lines` 去掉跨块重复）。实测"丢贴边界的框"会直接丢行
  （切在气泡中间时 3 行 → 1 行），所以这里一个都不丢。
- 图类输出（CTD/Koharu 的掩码）取**按位或 / maximum**：只放大不缩小，
  保证"字像素"不漏；重叠区求平均会压低概率，对掩码不利。
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from ..thresholds import SCROLL_ASPECT, SCROLL_OVERLAP


def should_tile(h: int, w: int, limit: int) -> bool:
    """这张图要不要走分块：超高 + 极端长宽比。"""
    return h > limit and h / max(w, 1) >= SCROLL_ASPECT


def spans(h: int, w: int, limit: int) -> list[tuple[int, int]]:
    """纵向切块区间 [(y0, y1), ...]，块高 ≤ max(limit, w)，相邻重叠 SCROLL_OVERLAP。"""
    tile = min(h, max(int(limit), int(w)))
    if tile <= 0 or tile >= h:
        return [(0, h)]
    step = max(1, int(round(tile * (1.0 - SCROLL_OVERLAP))))
    starts = sorted(set(list(range(0, max(1, h - tile), step)) + [max(0, h - tile)]))
    return [(y, min(h, y + tile)) for y in starts]


def map_spans(img: np.ndarray, limit: int) -> list[tuple[int, int]] | None:
    """给图类模型用：需要分块就返回区间，否则 None（调用方走原路径）。"""
    h, w = img.shape[:2]
    return spans(h, w, limit) if should_tile(h, w, limit) else None


def collect_quads(img: np.ndarray, limit: int,
                  fn: Callable[[np.ndarray], Iterable[np.ndarray]]
                  ) -> list[np.ndarray] | None:
    """坐标类模型（det / bubble）：逐块调 fn(crop) 收集框，y 平移到整页。

    fn 返回可迭代的 quad/box（numpy 数组或元组，前两个坐标是 x0,y0 或 4 点）。
    返回 None 表示不需要分块（调用方走原路径）。**不丢弃任何框。**
    """
    sp = map_spans(img, limit)
    if sp is None:
        return None
    out: list[np.ndarray] = []
    for y0, y1 in sp:
        for q in fn(img[y0:y1]):
            q = np.asarray(q, dtype=np.float32).copy()
            if q.ndim == 2:          # (4,2) 四点
                q[:, 1] += y0
            else:                    # (x0,y0,x1,y1)
                q[1] += y0
                q[3] += y0
            out.append(q)
    return out


def merge_maps(img: np.ndarray, limit: int,
               fn: Callable[[np.ndarray], np.ndarray | None]
               ) -> np.ndarray | None:
    """图类模型（CTD / Koharu）：逐块跑 fn，结果按位或/maximum 拼回整页。

    Returns: 整页数组；不需要分块时返回 None（调用方走原路径）。
    fn 返回与 crop 同尺寸的 2D 数组（bool 或 float）。
    """
    sp = map_spans(img, limit)
    if sp is None:
        return None
    h, w = img.shape[:2]
    acc = None
    for y0, y1 in sp:
        part = fn(img[y0:y1])
        if part is None:
            continue
        part = np.asarray(part)
        if acc is None:
            acc = np.zeros((h, w), dtype=part.dtype)
        sl = acc[y0:y1]
        if part.dtype == bool:
            sl |= part[: sl.shape[0]]
        else:
            np.maximum(sl, part[: sl.shape[0]], out=sl)
    return acc
