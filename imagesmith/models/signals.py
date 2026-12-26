"""③ 两路合并：region 级擦除信号预计算 + erase_mode 决策。

落地原则：
- **决策与执行分离**：在擦除开始前用**原图**一次性给每个 region 算 erase_mode，
  `_fill` 只照着执行。旧的 ring_*/flat_ok/_cover_score 判据在填色那一刻猜底色，
  且用的是被前序区域擦过的图（逐区域串行污染），全部退役（函数保留可回滚）。
- **方向反转**：默认走 LaMa，只有「有 mask + m_std<15 + 内部确凿均匀实底」才平涂。
  平涂从默认变成被证明后的优化，错一次也不会毁图。这使 recall 天花板
  （Koharu 对无轮廓透底气泡结构性失明，5 区无候选）从质量风险降级为性能风险。
- 信号源全部复用已有资产，不新增权重：
  - Koharu（41MB，Liiesl/bubble-segment-onnx，实例 mask）——推理与挑选逻辑
    移植自早期参考实现（含 letterbox、
    proto 系数解码、类别内 NMS、几何覆盖挑选），阈值口径 = ①② 定标的
    conf 0.001 主链路 + 「无 mask 且 det_cls∈{0,1}」时 1e-4 定向救援。
  - det_cls：detector 原始三类（bubble.py::detect_raw，0/1=有气泡承载体，
    2=压图字）。
  - 字形排除：CTD 的生产替代 = det_prob 膨胀（设计草案第五节，省 92MB + 0.7s/页）。
  - textured：参考项目 TeeChinYean/Manga_Translate 的两段式判据
    （core/renderer.py:1165-1216：先测外环白/中调占比，环脏才回头看
    排除字形后的框内亮/中调/暗占比）。
- m_std 阈值 15 = 定标结论（42 区 precision 100%，最优窗口 14.7<thr≤16.1）。
  掩码内排除字像素的生产替代（det_prob 膨胀 vs 校准时的 CTD）已在 54 行
  权威真值上复核。

未决问题：
- 艺术字擦除范围（有气泡证据的 arttext 走 LaMa，无证据的保持不擦——
  界限 = 气泡证据本身，见 pipeline.is_art_text 豁免）；
- 21#7 字幕组水印擦不擦（当前：不擦不译，维持 keep_original）；
- 平涂取色源（当前：掩码内近 bg 色中位，回退直方图众数 paper）。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..core.ir import Region
from .ortenv import session_options
from .tile import merge_maps, should_tile, spans

log = logging.getLogger("imagesmith.signals")

# 定标常量全部集中在 imagesmith/thresholds.py（改值前先看那里的定标依据）
from ..thresholds import (GLYPH_DILATE, GLYPH_DILATE_ITERS, GLYPH_PROB,
                          GRAY_BRIGHT, GRAY_DARK,
                          HALO_INK as _HALO_INK, HALO_PEAK as _HALO_PEAK,
                          INTERIOR_DARK_MAX, INTERIOR_MID_MAX,
                          INTERIOR_WHITE_MIN, KOH_MAIN_CONF, KOH_RESCUE_CONF,
                          M_STD_THRESHOLD, RING_MID_MAX, RING_PAD,
                          RING_WHITE_MIN)

def _koharu_path() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        cand = base / "assets" / ".koharu" / "koharu.onnx"
        if cand.is_file():
            return cand
    return here.parent.parent.parent / "assets" / ".koharu" / "koharu.onnx"


_session: ort.InferenceSession | None = None


def _koharu_session() -> ort.InferenceSession | None:
    global _session
    if _session is None:
        path = _koharu_path()
        if not path.is_file():
            log.warning("koharu model missing: %s（③ 信号降级为 det_cls/textured 兜底）", path)
            return None
        _session = ort.InferenceSession(str(path), session_options(threads=4, arena=False), providers=["CPUExecutionProvider"])
        log.info("koharu loaded: %s", path)
    return _session


# ---------------------------------------------------------------- CTD（m_std 的字排除源）
# 同一个 ctd.onnx（96MB，SHA256 与 manga-image-translator 的 comictextdetector.pt.onnx 完全一致）
# 有两条 CPU 推理路径：
#   - opencv：cv2.dnn.readNetFromONNX，manga-image-translator CPU 用的就是它；
#   - ort：ONNX Runtime CPU EP，原实现。
# 速度差异来自运行时内核选择，不是模型或预处理。默认 auto 依次回退；
# 显式 ctd_backend=ort/opencv 可一行回滚。
_CTD_ENGINES: dict[str, object | None] = {}
_CTD_TILE = 4096


def _ctd_path() -> Path | None:
    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        cand = base / "assets" / ".ctd" / "ctd.onnx"
        if cand.is_file():
            return cand
    return None


def _ctd_prepare(img: np.ndarray, size: int = 1024):
    """历史预处理：BGR + INTER_AREA + 居中 114 边。

    曾短暂改成 manga-image-translator 的 RGB + INTER_LINEAR + 右下补零：同图 mask
    与 manga-image-translator 的 IoU 从 0.78–0.81 提到 1.0，但速度不变，且没有做整页视觉
    A/B，按“未验证的改动不留在默认路径”回滚。需要 manga-image-translator 对齐时再单独验。
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA)
    inp = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(size, size))
    return inp, (dy, dy + nh, dx, dx + nw), (h, w)


def _ctd_finish(seg: np.ndarray, box, hw) -> np.ndarray:
    y0, y1, x0, x1 = box
    h, w = hw
    return cv2.resize(seg[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)


def _ctd_output(outs) -> np.ndarray:
    """从 CTD 的多输出里挑 1 通道 seg；OpenCV 的输出顺序与 ORT 不同。"""
    for o in outs:
        a = np.asarray(o)
        if a.ndim == 4 and a.shape[1] == 1:
            return a[0, 0]
        if a.ndim == 3 and a.shape[0] == 1 and a.shape[1] == a.shape[2]:
            return a[0]
    raise ValueError(f"ctd: no seg output in {[np.asarray(o).shape for o in outs]}")


class _CtdOrt:
    def __init__(self, path: Path):
        self.sess = ort.InferenceSession(
            str(path), session_options(threads=4, arena=False),
            providers=["CPUExecutionProvider"])

    def seg(self, img: np.ndarray) -> np.ndarray:
        inp, box, hw = _ctd_prepare(img)
        out = self.sess.run(None, {"images": inp})
        return _ctd_finish(out[1][0, 0], box, hw)


class _CtdOpenCV:
    def __init__(self, path: Path):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def seg(self, img: np.ndarray) -> np.ndarray:
        inp, box, hw = _ctd_prepare(img)
        self.net.setInput(inp)
        outs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        return _ctd_finish(_ctd_output(outs), box, hw)


class _CtdOV:
    """OpenVINO 引擎：NAS i3 上 0.88s（ORT 17.9s / OpenCV 6.5s）。

    走 backend.OVSession（接口对齐 ORT 的 run），输出与 ORT 逐像素一致。
    """

    def __init__(self, path: Path):
        from .backend import OVSession

        self.sess = OVSession(path)

    def seg(self, img: np.ndarray) -> np.ndarray:
        inp, box, hw = _ctd_prepare(img)
        return _ctd_finish(_ctd_output(self.sess.run(None, {"images": inp})), box, hw)


def _ctd_engine(backend: str = "auto"):
    """按 backend 选 CTD 引擎；auto 依次试 OV → OpenCV → ORT。

    同一份 ctd.onnx、同一个 1024 输入，OV 比 OpenCV/ORT 快一个量级，
    且输出与 ORT 逐像素一致（IoU 1.0），所以默认放在最前面。
    引擎在进程内缓存（模型 96MB，不能每页重载）；显式指定失败也会往后回退，
    避免一个实验开关把整页信号打没。
    """
    key = (backend or "auto").strip().lower()
    if key not in ("auto", "ov", "opencv", "ort"):
        key = "auto"
    if key in _CTD_ENGINES:
        return _CTD_ENGINES[key]
    path = _ctd_path()
    if path is None:
        log.warning("ctd model missing（m_std 字排除回退 det_prob，彩色字页 m_std 会偏高）")
        _CTD_ENGINES[key] = None
        return None
    order = ("ov", "opencv", "ort") if key == "auto" else (key,)
    for name in order:
        try:
            if name == "ov":
                eng = _CtdOV(path)
            elif name == "opencv":
                eng = _CtdOpenCV(path)
            else:
                eng = _CtdOrt(path)
            _CTD_ENGINES[key] = eng
            log.info("ctd loaded: %s (backend=%s)", path, name)
            return eng
        except Exception as exc:
            log.warning("ctd backend %s failed: %s; trying fallback", name, exc)
    log.error("ctd: no usable backend for %s", path)
    _CTD_ENGINES[key] = None
    return None


def ctd_page_seg(img: np.ndarray, backend: str = "auto") -> np.ndarray | None:
    """整页 CTD 笔画掩码（bool）或 None（模型缺失）。pipeline 每页调一次，
    供 signals.assign（m_std 剔字）与 Eraser.erase（掩码补全）共用。

    卷轴页同样要分块：CTD 输入固定 1024×1024，1204×17392 整页进去横向会被
    clamp 到 64（`max(64, ...)`）、纵向压 17 倍，文字区覆盖率几乎为 0——
    它失效的直接后果是 lama 掩码的"逐行归属 + 锚定生长"失去依据，擦净率下降。
    """
    eng = _ctd_engine(backend)
    if eng is None:
        return None
    merged = merge_maps(img, _CTD_TILE, lambda crop: eng.seg(crop) > 0.5)
    if merged is None:
        return eng.seg(img) > 0.5
    return merged


# ---------------------------------------------------------------- Koharu 推理
# 推理与挑选逻辑移植自早期参考实现，关键差异：
# 掩码**惰性解码**。conf=1e-4 时原始候选约 300 个，全量解码 proto 掩码
# （300 次 256→1024 resize）要 2s 以上；实际被用到的不到 30 个。
# 拆成 detect（只出框）→ NMS（只看框）→ 按几何预筛后惰性解码，单候选数学
# 与参考实现完全一致，m_std 口径不变。
def _koh_letterbox(img_rgb: np.ndarray, size: int = 1024):
    h, w = img_rgb.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(
        img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, r, dx, dy, nw, nh


# Koharu 分块高度：块高取 2× 模型输入（1024）→ letterbox 后纵向只压 2 倍，
# 与"把整页切成普通页"时的上下文一致。用 1024 做块高会让块接近正方形（1204×1204），
# 模型会把带字气泡判成空气泡（cid=0），而 `_pick_bubble` 只收 cid∈{1,2} → 选区全丢 mask。
_KOH_TILE = 2048


def _koh_detect(sess, bgr: np.ndarray, conf: float):
    """跑一次 Koharu（长图自动分块），返回 (candidates, meta)。

    分块时候选是 6 元组 `(cid, score, box_整页, coeff, tile_meta, y_off)`；
    不分块时仍是 4 元组（旧契约）。meta 的 H/W 永远是整页尺寸。

    为什么必须分块：Koharu 输入固定 1024×1024，1204×17392 整页进去只剩 71×1024，
    顶部画格被糊成**一个 199 万像素实例**（两个旁白共用）→ `m_std` 56.5 →
    全部走 lama；同一区域单独成段（1204×2048）时 mask 精确、`m_std` 1.5 → flat。
    """
    h, w = bgr.shape[:2]
    if not should_tile(h, w, 1024):
        return _koh_detect_once(sess, bgr, conf)
    items = []
    for y0, y1 in spans(h, w, _KOH_TILE):
        sub_items, tmeta = _koh_detect_once(sess, bgr[y0:y1], conf)
        for cid, score, box, coeff in sub_items:
            items.append((cid, score, (box[0], box[1] + y0, box[2], box[3] + y0),
                          coeff, tmeta, y0))
    return items, (None, 0.0, 0, 0, w, h, h, w)


def _koh_detect_once(sess, bgr: np.ndarray, conf: float):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    canvas, r, dx, dy, nw, nh = _koh_letterbox(rgb)
    inp = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None]
    o0, o1 = sess.run(None, {"images": inp})
    det, proto = o0[0], o1[0]
    det = det[det[:, 4] >= conf]
    out = []
    for row in det:
        x1, y1, x2, y2 = row[:4]
        score, cid = float(row[4]), int(row[5])
        bx1, by1 = int(round((x1 - dx) / r)), int(round((y1 - dy) / r))
        bx2, by2 = int(round((x2 - dx) / r)), int(round((y2 - dy) / r))
        box = (max(0, bx1), max(0, by1), min(w, bx2), min(h, by2))
        out.append((cid, score, box, row[6:6 + 32]))
    return out, (proto, r, dx, dy, nw, nh, h, w)


def _koh_decode_mask(cand, meta) -> tuple[np.ndarray, int]:
    """解码单个候选的实例掩码，返回 `(mask, y_off)`。

    分块时 mask 是**块尺寸**、y_off 是块在整页的起点；不分块时 mask 就是整页尺寸、
    y_off=0（旧契约）。坐标门控用的 box 已是整页坐标，减 y_off 回到块内。
    """
    if len(cand) == 6:
        _cid, _score, box, coeff, tmeta, y_off = cand
    else:
        _cid, _score, box, coeff = cand
        tmeta, y_off = meta, 0
    proto, r, dx, dy, nw, nh, h, w = tmeta
    m = 1.0 / (1.0 + np.exp(-(coeff @ proto.reshape(32, -1))))
    m = cv2.resize(m.reshape(256, 256), (1024, 1024), interpolation=cv2.INTER_LINEAR)
    m = m[dy:dy + nh, dx:dx + nw]
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    gate = np.zeros((h, w), np.uint8)
    bx1, by1, bx2, by2 = box[0], box[1] - y_off, box[2], box[3] - y_off
    gate[max(0, by1):min(h, by2), max(0, bx1):min(w, bx2)] = 1
    m = m * gate
    return m > 0.5, y_off


def _nms_boxes(items, iou_thr: float = 0.5):
    """类别内 NMS——只看框，不解码掩码（Koharu 原始输出不做 NMS）。"""
    keep = []
    for cls in (1, 2, 3):
        idx = sorted([i for i, it in enumerate(items) if it[0] == cls],
                     key=lambda i: -items[i][1])
        picked = []
        for i in idx:
            a = items[i][2]
            aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            ok = True
            for j in picked:
                b = items[j][2]
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                bb = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                if inter / (aa + bb - inter) > iou_thr:
                    ok = False
                    break
            if ok:
                picked.append(i)
        keep.extend(picked)
    return [items[i] for i in keep]


def _pick_bubble(items, meta, rect: tuple[int, int, int, int], min_conf: float,
                 cache: dict, timing: dict[str, float] | None = None):
    """按几何覆盖挑覆盖该 region 最好的气泡 mask（不按 conf 排序，定标口径）。

    框级预筛：mask 被门在框内，所以 mask.sum ≥ 0.35×rect_area 的必要条件是
    box 面积 ≥ 0.35×rect_area——不满足的候选直接跳过，掩码解码只发生在
    通过预筛的少数候选上（这就是惰性解码省时间的地方）。
    timing 非 None 时把掩码解码耗时累加进 timing["koharu_mask"]（子项计时用）。
    """
    x0, y0, x1, y1 = [max(0, int(v)) for v in rect]
    H, W = meta[6], meta[7]
    x1, y1 = min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    rect_area = (x1 - x0) * (y1 - y0)
    best = None
    for i, cand in enumerate(items):
        y_off = cand[5] if len(cand) == 6 else 0
        blk_h = cand[4][6] if len(cand) == 6 else H
        cid, conf, box, _coeff = cand[:4]
        if cid not in (1, 2) or conf < min_conf:
            continue
        ba = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        if ba < 0.35 * rect_area:
            continue
        ix = max(0, min(x1, box[2]) - max(x0, box[0]))
        iy = max(0, min(y1, box[3]) - max(y0, box[1]))
        if ix * iy <= 0:
            continue
        # 分块时 rect 必须完整落在该块内（跨块 region 落到别的候选/兜底 lama）
        if y0 < y_off or y1 > y_off + blk_h:
            continue
        cached = cache.get(i)
        if cached is None:
            t_dec = time.perf_counter()
            cached = cache[i] = _koh_decode_mask(cand, meta)
            if timing is not None:
                timing["koharu_mask"] = timing.get("koharu_mask", 0.0) + (
                    time.perf_counter() - t_dec)
        mask, moff = cached
        sub = mask[y0 - moff:y1 - moff, x0:x1]
        cov = float(sub.mean())
        if cov < 0.30:
            continue
        total = int(mask.sum())
        if total < 0.35 * rect_area:
            continue
        score = cov * min(1.0, total / max(1, rect_area))
        if best is None or score > best[0]:
            best = (score, cid, conf, mask, moff)
    return best


class MaskView:
    """掩码的轻量视图：只保存非零包围盒裁块 + 整页偏移，兼容整页掩码读法。

    分块长页与普通页统一用这个表示：
    - 普通页 Koharu 掩码原本是整页 bool 数组（每区 ~1.7–4MB）；这里裁到非零
      bbox 再存，保留内存按气泡实际面积算；
    - 长页分块掩码原本每区 `np.zeros((H,W),bool)` 贴回整页（1204×17392 每区
      ~20MB）；这里直接裁块 + 偏移，不再分配整页。
    接口与 ndarray 对齐到消费方实际用法：`.shape` 返回整页尺寸，
    `mask[y0:y1, x0:x1]` 返回块外为 0 的 bool 窗口，`to_full()` 按需物化整页。
    外部调试要用整页数组时可 `np.asarray(mask)` / `to_full()`；直接传给
    `cv2.*`（如 imencode）前也要先 `np.asarray(mask)`。
    """
    __slots__ = ("blk", "x_off", "y_off", "h", "w")

    def __init__(self, blk: np.ndarray, x_off: int, y_off: int, h: int, w: int):
        self.blk = np.ascontiguousarray(blk)
        self.x_off = int(x_off)
        self.y_off = int(y_off)
        self.h = int(h)
        self.w = int(w)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.h, self.w)

    def to_full(self) -> np.ndarray:
        full = np.zeros((self.h, self.w), bool)
        bh, bw = self.blk.shape[:2]
        y0, x0 = self.y_off, self.x_off
        y1, x1 = min(self.h, y0 + bh), min(self.w, x0 + bw)
        if y1 > y0 and x1 > x0:
            full[y0:y1, x0:x1] = self.blk[:y1 - y0, :x1 - x0]
        return full

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = self.to_full()
        return out if dtype is None else out.astype(dtype, copy=False)

    def __getitem__(self, key) -> np.ndarray:
        # 常规二维切片走窗口快路径；其余索引（步长、省略号、布尔/整数数组等）
        # 回退到整页物化，语义与 ndarray 一致。
        if isinstance(key, tuple) and len(key) == 2:
            ky, kx = key
            if (isinstance(ky, slice) and isinstance(kx, slice)
                    and ky.step in (None, 1) and kx.step in (None, 1)):
                y0, y1, _ = ky.indices(self.h)
                x0, x1, _ = kx.indices(self.w)
                out = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), bool)
                bh, bw = self.blk.shape[:2]
                by0, by1 = max(y0, self.y_off), min(y1, self.y_off + bh)
                bx0, bx1 = max(x0, self.x_off), min(x1, self.x_off + bw)
                if by1 > by0 and bx1 > bx0:
                    out[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = \
                        self.blk[by0 - self.y_off:by1 - self.y_off,
                                 bx0 - self.x_off:bx1 - self.x_off]
                return out
        return self.to_full()[key]


def _mask_view(mask: np.ndarray, x_off: int, y_off: int, h: int, w: int) -> MaskView:
    """把一块掩码裁到非零包围盒再包成 MaskView；空掩码退回原块。"""
    mb = mask if mask.dtype == bool else (mask > 0)
    u8 = mb.view(np.uint8) if mb.flags.c_contiguous else mb.astype(np.uint8)
    mx, my, mw, mh = cv2.boundingRect(u8)
    if mw <= 0 or mh <= 0:
        return MaskView(mask, x_off, y_off, h, w)
    crop = mask[my:my + mh, mx:mx + mw]
    return MaskView(crop, x_off + mx, y_off + my, h, w)


# ---------------------------------------------------------------- 信号计算
def _glyph_mask(prob: np.ndarray) -> np.ndarray:
    """det 概率图 → 字像素掩码（膨胀覆盖 AA 边缘与描边外沿）。"""
    g = (prob > GLYPH_PROB).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, GLYPH_DILATE)
    for _ in range(GLYPH_DILATE_ITERS):
        g = cv2.dilate(g, k)
    return g > 0


def _inner_stats(img: np.ndarray, gray: np.ndarray, mask: np.ndarray,
                 excl: np.ndarray, erode: int = 7,
                 ) -> tuple[float, float, int, int, float]:
    """mask 内缩 erode px、排除字像素后的"底"样本及其统计。

    字像素掩码 excl = CTD seg ∪ det 概率图核（并集互补盲区：CTD 管日文彩色字，
    det_prob 管韩文——CTD 对韩文完全失明）。
    ⚠️ 曾试验"颜色距离 >90 一并排除"（bg_ref 参照），破质量红线：
    半透明气泡的透出纹理是"压低对比度"的，与底色差距 <90，被当近底像素
    剔掉后 4 个透明区误判 flat。已回退。要拿回彩色字实底区的 flat，
    已验证的路只有接 CTD（+0.7s/页）做字排除。
    """
    # 窗口化：先裁到 mask 包围盒（外扩 2×erode 保证腐蚀边界不受裁剪影响），
    # 原来整页 erode + 整页布尔运算，15 号 338ms → 138ms。
    # 整页 `mask > 0` 转换与 sum 各一次也去掉：bool 掩码直接 view 成 uint8 找
    # 包围盒，n_total 只在包围盒内 count_nonzero（与整页计数逐位一致）。
    if isinstance(mask, MaskView):
        blk = mask.blk
        mb = blk if blk.dtype == bool else (blk > 0)
        if mb.size == 0 or not mb.any():
            return 0.0, -1.0, 0, 0, 0.0
        mh, mw = mb.shape[:2]
        mx, my = mask.x_off, mask.y_off
        pad = 2 * erode
        y0, y1 = max(0, my - pad), min(mask.h, my + mh + pad)
        x0, x1 = max(0, mx - pad), min(mask.w, mx + mw + pad)
        sub = mask[y0:y1, x0:x1].astype(np.uint8)
        core = cv2.erode(sub, np.ones((erode, erode), np.uint8)) > 0
        inner = core & ~excl[y0:y1, x0:x1]
        n_inner = int(inner.sum())
        n_total = int(np.count_nonzero(mb))
    else:
        mb = mask if mask.dtype == bool else (mask > 0)
        mb_u8 = mb.view(np.uint8) if mb.flags.c_contiguous else mb.astype(np.uint8)
        mx, my, mw, mh = cv2.boundingRect(mb_u8)
        if mw <= 0 or mh <= 0:
            return 0.0, -1.0, 0, 0, 0.0
        pad = 2 * erode
        y0, y1 = max(0, my - pad), min(mask.shape[0], my + mh + pad)
        x0, x1 = max(0, mx - pad), min(mask.shape[1], mx + mw + pad)
        sub = mb[y0:y1, x0:x1].astype(np.uint8)
        core = cv2.erode(sub, np.ones((erode, erode), np.uint8)) > 0
        inner = core & ~excl[y0:y1, x0:x1]
        n_inner = int(inner.sum())
        n_total = int(np.count_nonzero(mb[my:my + mh, mx:mx + mw]))
    if n_inner < 40:
        return 0.0, -1.0, n_inner, n_total, 0.0
    vals = gray[y0:y1, x0:x1][inner]
    return (float((vals >= GRAY_BRIGHT).mean()), float(vals.std()), n_inner, n_total,
            float((vals <= GRAY_DARK).mean()))


def _interior_clean(n_inner: int, n_total: int, bright: float, dark: float) -> bool:
    """优先级 5 的护栏（18#3 教训：白描边太粗把 m_std 压到 2.2，透底被误判实底）。

    1. 排除字形后的"底"像素必须够多（≥ mask 面积 15%）——描边吃掉大半内部时
       m_std 不可信；
    2. 底的亮/暗占比过参考项目实底门槛（亮≥0.85、暗≤0.05）——透出纹理/渐变过不了。
    """
    if n_inner < max(200, int(0.15 * max(1, n_total))):
        return False
    return bright >= INTERIOR_WHITE_MIN and dark <= INTERIOR_DARK_MAX


def _textured(gray: np.ndarray, glyph: np.ndarray, rects: list[tuple[int, int, int, int]],
              H: int, W: int) -> bool:
    """参考项目两段式：先测文字框外 8px 环（白/中调占比），环脏才回头看
    排除字形后的框内亮/中调/暗占比。任一关不过 = 有纹理（压图字）。"""
    x0 = max(0, min(r[0] for r in rects) - RING_PAD)
    y0 = max(0, min(r[1] for r in rects) - RING_PAD)
    x1 = min(W, max(r[2] for r in rects) + RING_PAD)
    y1 = min(H, max(r[3] for r in rects) + RING_PAD)
    if x1 <= x0 or y1 <= y0:
        return True
    # 只在 (x0,y0)-(x1,y1) 窗口内分配数组：整页版每区要两张 H×W 的 uint8 加两次
    # 整页布尔运算，15 号 313ms / 17 区，窗口版 6ms，逐区结果完全一致。
    h, w = y1 - y0, x1 - x0
    zone = np.zeros((h, w), np.uint8)
    for r in rects:
        rx0, ry0 = max(0, r[0]) - x0, max(0, r[1]) - y0
        rx1, ry1 = min(W, r[2]) - x0, min(H, r[3]) - y0
        if rx1 > rx0 and ry1 > ry0:
            cv2.rectangle(zone, (rx0, ry0), (rx1 - 1, ry1 - 1), 255, -1)
    ring = np.zeros((h, w), np.uint8)
    cv2.rectangle(ring, (0, 0), (w - 1, h - 1), 255, -1)
    cv2.rectangle(ring, (RING_PAD, RING_PAD),
                  (w - 1 - RING_PAD, h - 1 - RING_PAD), 0, -1)
    sub_gray = gray[y0:y1, x0:x1]
    sub_glyph = glyph[y0:y1, x0:x1].astype(bool)
    ring = (ring > 0) & ~sub_glyph
    if int(ring.sum()) >= 40:
        vals = sub_gray[ring]
        white = float((vals >= GRAY_BRIGHT).mean())
        mid = float(((vals > 60) & (vals < 200)).mean())
        if white >= RING_WHITE_MIN and mid <= RING_MID_MAX:
            return False                      # 环干净 = 坐在纯白纸上
    # 环脏：回头看点内（排除字形后的剩余像素）
    inner = (zone > 0) & ~sub_glyph
    if int(inner.sum()) < 40:
        return True
    vals = sub_gray[inner]
    bright = float((vals >= GRAY_BRIGHT).mean())
    mid = float(((vals > 60) & (vals < 200)).mean())
    dark = float((vals <= GRAY_DARK).mean())
    return not (bright >= INTERIOR_WHITE_MIN and mid <= INTERIOR_MID_MAX
                and dark <= INTERIOR_DARK_MAX)



def _det_cls_for(rect: tuple[int, int, int, int],
                 det_boxes: list[tuple[int, int, int, int]], det_labels: np.ndarray) -> int:
    """region 归属的 detector 类别：取与文字框重叠面积最大的框的 label。"""
    rx0, ry0, rx1, ry1 = rect
    ra = max(1, (rx1 - rx0) * (ry1 - ry0))
    best_cls, best_score = -1, 0.0
    for b, lab in zip(det_boxes, det_labels):
        ix = max(0, min(rx1, b[2]) - max(rx0, b[0]))
        iy = max(0, min(ry1, b[3]) - max(ry0, b[1]))
        inter = ix * iy
        if inter <= 0:
            continue
        ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        # 覆盖率 = 交 / 文字框面积（detector 框常比文字框大很多）
        score = inter / ra
        if score > best_score:
            best_score, best_cls = score, int(lab)
    return best_cls


# ------------------------------------------------- 原图窗口：排版所需的原文信息
def _quad_short_side(quad) -> float:
    """manga-image-translator `utils/generic.py:413` 同款：旋转四边形较短边 ≈ 原文字号。"""
    q = np.asarray(quad, np.float32).reshape(-1, 2)
    if len(q) < 4:
        return 0.0
    return float(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])))


def _orig_font_size(r: Region) -> float:
    """用合并前的原始行框估原文字号；合并后 Region.quad 是 AABB，会偏大。

    取中位数抗单行 OCR 框抖出；滤掉 4px 以下和 200px 以上的异常值。
    """
    vals = [_quad_short_side(getattr(l, "quad", None)) for l in (r.lines or [r])]
    vals = [v for v in vals if 4.0 <= v <= 200.0]
    return float(np.median(vals)) if vals else 0.0


def _halo_side(gray: np.ndarray, ctd_seg, rect, bubble=None) -> tuple[int, int]:
    """原文描边的极性：1=亮描边（白边）、-1=暗描边（黑边）、0=无。

    做法：从笔画往外取 8 环灰度，看是否存在一圈**同时**比墨迹亮、也比远处背景亮的
    环（或同时更暗）。两个条件缺一不可：
      - 只比墨迹亮 → 白泡里的白纸也会通过（旧判据就栽在这，纯白泡被判成有白描边）；
      - 只有环峰-背景 ≥ 30 且 环峰-墨迹 ≥ 40 才算真描边。
    无描边样本峰−底接近 0，有描边 +32~+74，中间空档干净。
    """
    if ctd_seg is None:
        return 0, 0
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in rect]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0, 0
    core = (ctd_seg[y0:y1, x0:x1] > 0).astype(np.uint8)
    if int(core.sum()) < 30:
        return 0, 0
    g = gray[y0:y1, x0:x1]
    ink = float(g[core > 0].mean())
    # 只统计**仍在气泡内**的环像素：小字块往外 6–8 圈会跳出气泡落在画面上，
    # 那里的"变暗"是气泡边而不是描边（24 号「哈伊!」「小青…」两个纯白泡就栽在这）。
    allowed = np.ones_like(core, dtype=bool)
    if bubble is not None:
        bx0, by0, bx1, by1 = [int(v) for v in bubble]
        ix0, iy0 = max(0, bx0 - x0 + 2), max(0, by0 - y0 + 2)
        ix1, iy1 = min(core.shape[1], bx1 - x0 - 2), min(core.shape[0], by1 - y0 - 2)
        allowed[:] = False
        if ix1 > ix0 and iy1 > iy0:
            allowed[iy0:iy1, ix0:ix1] = True
    prev = core
    means: list[float] = []
    for d in range(1, 9):
        cur = cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=d)
        ring = (cur > 0) & (prev == 0) & allowed
        prev = cur
        if int(ring.sum()) < 8:
            return 0, 0
        means.append(float(g[ring].mean()))
    near = means[:5]
    peak, trough = max(near), min(near)
    far = float(np.mean(means[6:8]))
    def _thickness(ref: float) -> int:
        """连续多少圈还维持在描边亮度（峰/谷 ±10 以内）= 描边厚度。"""
        n = 0
        for m in near:
            if abs(m - ref) <= 10:
                n += 1
            else:
                break
        return max(1, n)

    if peak - far >= _HALO_PEAK and peak - ink >= _HALO_INK:
        return 1, _thickness(peak)
    if far - trough >= _HALO_PEAK and ink - trough >= _HALO_INK:
        return -1, _thickness(trough)
    return 0, 0



# ---------------------------------------------------------------- 主入口
def assign(img: np.ndarray, prob: np.ndarray | None, regions: list[Region],
           det_boxes: list[tuple[int, int, int, int]], det_labels: np.ndarray,
           ctd_seg: np.ndarray | None = None, ctd_backend: str = "auto",
           ctd_enabled: bool = True,
           timing: dict[str, float] | None = None) -> None:
    """整页一次：给每个 region 算信号（r.sig）并预写 r.erase_mode。

    - Koharu 每页只推理一次（conf=1e-4 全量候选），主链路挑 mask 用 conf≥0.001，
      「无 mask 且 det_cls∈{0,1}」时才放宽到 1e-4 重挑（② 定向救援）。
    - erase_mode 决策表（从上到下短路，默认 LaMa）：
        target_text 非空才进本表；skip 类（拟声词/arttext）在 pipeline 里已排除。
        1. m_std ≥ 15（透底，含定向救援救回的）        → lama
        2. det_cls=2 且 textured（压图字/白描边字）     → lama
        3. 无 mask 且 textured（压在画面上的字）        → lama
        5. 有 mask、m_std<15、interior_clean（均匀实底）→ flat
        6. 兜底                                         → lama
    - Koharu 缺失/失败时信号降级：m_std=-1、has_mask=False，
      det_cls 与 textured 仍可用，决策落到 2/3/6。
    - timing 非 None 时写入子项：koharu_detect（推理+NMS）、koharu_mask（掩码惰性解码），
      以及 assign 内部自行触发 CTD 时的 ctd 时间。
    """
    sess = _koharu_session()
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    glyph = _glyph_mask(prob) if prob is not None else np.zeros((H, W), bool)
    # 字排除源 = CTD seg ∪ det 概率图核。CTD 管日文彩色字（定标口径），
    # det_prob 管韩文/DBNet 核（CTD 对韩文完全失明
    # coverage 1.1% 且字幕零覆盖——第一轮红色标记叠在暗红字上没看出来，误判）。
    # 两者并集互补盲区；CTD 缺失时退 det_prob 单路。
    if ctd_seg is None and ctd_enabled:
        t_ctd = time.perf_counter()
        ctd_seg = ctd_page_seg(img, ctd_backend)
        if timing is not None:
            timing["ctd"] = timing.get("ctd", 0.0) + (time.perf_counter() - t_ctd)
    excl = glyph.copy()
    if ctd_seg is not None:
        excl = excl | ctd_seg
    import os
    cd_excl = bool(os.environ.get("ZS_CD_EXCL"))   # 实验变体复核开关（默认关）
    items, meta = [], None
    cache: dict = {}
    if sess is not None:
        # conf=1e-4 一次拿全量候选（只出框不解码掩码）；主链路挑选时再按
        # 0.001 过滤（② 口径），掩码惰性解码（cache 按候选去重）
        t_kd = time.perf_counter()
        items, meta = _koh_detect(sess, img, KOH_RESCUE_CONF)
        items = _nms_boxes(items)
        if timing is not None:
            timing["koharu_detect"] = timing.get("koharu_detect", 0.0) + (
                time.perf_counter() - t_kd)

    inst_ids: dict[int, int] = {}
    inner_cache: dict[tuple[int, int], tuple] = {}
    view_cache: dict[tuple[int, int], MaskView] = {}
    for r in regions:
        # ① 原图窗口：擦除后这些信息就没了，必须在这一刻挂到 Region 上。
        r.orig_fs = _orig_font_size(r)
        r.halo, r.halo_px = _halo_side(gray, ctd_seg, r.rect, r.bubble)
        r.has_outline = r.halo != 0
        rects = [p.rect for p in (r.lines or [r])]
        det_cls = _det_cls_for(r.rect, det_boxes, det_labels) if det_boxes else -1
        mask = None
        if sess is not None:
            picked = _pick_bubble(items, meta, r.rect, KOH_MAIN_CONF, cache, timing)
            if picked is None and det_cls in (0, 1):
                # ② 定向救援：仅「无 mask 且 det_cls∈{0,1}」时放宽到 1e-4 重挑
                picked = _pick_bubble(items, meta, r.rect, KOH_RESCUE_CONF, cache, timing)
            if picked is not None:
                mask_blk, moff = picked[3], picked[4]
                # 分块长页与普通页统一成轻量 MaskView（裁到非零 bbox + 偏移），
                # 不再整页贴回/常驻整页 bool 数组；同块掩码被多区共用时复用视图。
                vkey = (id(mask_blk), moff)
                mask = view_cache.get(vkey)
                if mask is None:
                    mask = view_cache[vkey] = _mask_view(mask_blk, 0, moff, H, W)
                # 存引用（cache 去重过，同泡区域共享同一对象，无额外内存）：
                # 擦除阶段把 CTD 归属掩码裁回气泡内（inpaint._region_mask）。
                r.bubble_mask = mask
                # 同一 Koharu 实例 = 同一个 (块 mask, 偏移) → 同一编号。
                r.bubble_inst = inst_ids.setdefault((id(mask_blk), moff), len(inst_ids))
        has_mask = mask is not None
        m_std, n_inner, n_total = -1.0, 0, 0
        bright = dark = 0.0
        # textured 先算：内缩深度按它分档（内缩 7→15 的实验——15 号实心彩泡
        # 的掩码把边缘渐变带算进内部，m_std 被
        # 顶到 16~21 全部误走 lama；深内缩 15 剥掉边缘带 → std 回 7.5 → flat。
        # 24 号透明泡 textured=True（泡内有透出纹理）保持 7px，不误判 flat）
        textured = _textured(gray, glyph, rects, H, W)
        import os as _os
        erode = 15 if not textured else 7
        if _os.environ.get("ZS_INNER_ERODE"):          # A/B 强制档
            erode = int(_os.environ["ZS_INNER_ERODE"])
        if mask is not None:
            rexcl = excl
            if cd_excl and r.bg_color is not None:
                # 复现已否决的 color-distance 变体（仅供复核 4 个 transparent→flat 区域）
                diff = np.abs(img.astype(np.int16) - np.array(r.bg_color, np.int16)).sum(axis=2)
                mbool = mask.to_full() if isinstance(mask, MaskView) else mask
                rexcl = excl | ((diff > 90) & (mbool > 0))
            # 返回 (bright, m_std, n_inner, n_total, dark)：统计在窗口内完成，
            # 不再把整页 inner 掩码交给调用方二次索引。同一气泡 mask 被多个区
            # 共享且 erode 相同时复用结果（cd_excl 实验分支除外）。
            if cd_excl:
                bright, m_std, n_inner, n_total, dark = _inner_stats(
                    img, gray, mask, rexcl, erode=erode)
            else:
                key = (id(mask), erode)
                got = inner_cache.get(key)
                if got is None:
                    got = _inner_stats(img, gray, mask, rexcl, erode=erode)
                    inner_cache[key] = got
                bright, m_std, n_inner, n_total, dark = got
        interior_clean = (has_mask and 0.0 <= m_std < M_STD_THRESHOLD
                          and _interior_clean(n_inner, n_total, bright, dark))
        r.sig = {"has_mask": has_mask, "m_std": round(m_std, 1), "det_cls": det_cls,
                 "textured": textured, "interior_clean": interior_clean,
                 "n_inner": n_inner, "n_total": n_total,
                 "bright": round(bright, 3), "dark": round(dark, 3)}
        # 决策表（从上到下短路，默认 LaMa）。skip 类（拟声词/arttext）不进本表，
        # 由 pipeline 的 keep_original 覆写为 "skip"。
        if m_std >= M_STD_THRESHOLD:
            r.erase_mode = "lama"
        elif det_cls == 2 and textured:
            r.erase_mode = "lama"
        elif (not has_mask) and textured:
            r.erase_mode = "lama"
        elif has_mask and interior_clean:
            r.erase_mode = "flat"
        else:
            r.erase_mode = "lama"
