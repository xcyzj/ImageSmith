"""统一中间表示（IR）。

内核只认识这三个对象，不认识任何协议。所有适配器的工作就是
把外部请求翻译成 Job，把 Page 翻译回外部协议要的形状。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np

Direction = Literal["h", "v"]


@dataclass
class Region:
    """一个要被翻译并重绘的文字区域（通常是若干文本行合并后的一个气泡）。"""

    quad: np.ndarray                      # (4,2) float32，原图坐标系
    direction: Direction = "h"
    source_text: str = ""
    target_text: str = ""
    prob: float = 1.0
    font_size: int = 0                    # 由排版阶段推定
    # 原文字/背景的采样色（BGR）。None = 没采样到（渲染时回退黑/白二选一）。
    fg_color: Optional[tuple[int, int, int]] = None
    bg_color: Optional[tuple[int, int, int]] = None
    mask: Optional[np.ndarray] = None     # uint8，与页同尺寸的擦除掩码
    bubble: Optional[tuple[int, int, int, int]] = None     # 气泡矩形（排版用，比文字框大）
    bubble_fill: float = 1.0              # 气泡连通域占其外接框的比例（椭圆≈0.785，矩形≈1）
    kind: str = "text"                    # text / sfx（拟声词、音效字）
    bubble_label: int = -1                # 所属气泡的连通域 id（-1 = 没找到）
    in_bubble: bool = True                # 文字是否真的在气球框内（气泡检测器判定，见 merge.in_balloon）
    # Koharu 实例掩码：普通页/长页统一为 signals.MaskView 轻量视图（支持 .shape、
    # 常规二维切片、to_full()/np.asarray 取整页 bool 数组；None = 无掩码）。
    # 擦除阶段把 CTD 归属掩码裁回气泡内，见 inpaint._region_mask。
    bubble_mask: Optional[Any] = None
    lines: list["Region"] = field(default_factory=list)   # 合并前的原始行
    # ③ 两路合并：擦除方式在擦除开始前用原图一次性预计算（signals.assign），
    # "flat" / "lama" / ""（空 = 不进擦除流程的区）。_fill 只照着执行，不再猜底色。
    erase_mode: str = ""
    # 信号缓存（signals.assign 填充，供 is_art_text 豁免与调试 dump）：
    # has_mask=Koharu mask 可用、m_std=掩码内底纹灰度 std、
    # det_cls=detector 原始类别（0/1=有气泡承载体，2=压图字，-1=无框）、
    # textured=参考项目式压图字判据、interior_clean=均匀实底护栏。
    sig: dict = field(default_factory=dict)
    # 原图窗口采集（signals.assign，擦除前）：render_page 拿到的是
    # 擦净图，看不到原文，这些是「按原文风格排版」的唯一依据。
    orig_fs: float = 0.0        # 原文字号：lines[].quad 短边中位数（manga-image-translator generic.py:413 同款）
    has_outline: bool = False   # 原文有描边（= halo != 0，兼容旧字段）
    halo: int = 0               # 原图描边极性：1=亮描边(白)、-1=暗描边(黑)、0=无
    halo_px: int = 0            # 原图描边测得厚度（px，原图尺度）
    angle: float = 0.0          # 原文倾斜角（度，-45..45；0 = 轴对齐）



    bubble_inst: int = -1       # Koharu 实例编号；同泡 region 共享同一个整数

    @property
    def rect(self) -> tuple[int, int, int, int]:
        xs, ys = self.quad[:, 0], self.quad[:, 1]
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    @property
    def width(self) -> int:
        x0, _, x1, _ = self.rect
        return max(1, x1 - x0)

    @property
    def height(self) -> int:
        _, y0, _, y1 = self.rect
        return max(1, y1 - y0)


@dataclass
class Page:
    """一页图 + 其上的区域。图像用 BGR uint8。"""

    image: np.ndarray
    regions: list[Region] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


@dataclass
class Job:
    """一次翻译请求（协议无关）。"""

    pages: list[Page] = field(default_factory=list)
    config: Any = None                    # config.Config
    meta: dict[str, Any] = field(default_factory=dict)
