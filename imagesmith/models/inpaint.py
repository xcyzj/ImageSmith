"""擦字：分级处理，只擦 ROI，不擦整页。

三档策略（对齐设计文档 §10）：
1. 纯纸色气泡  → 直接用环形取样的中位色平涂（最快、无痕）
2. 网点/灰阶底 → 模型擦除（AOT / LaMa，按可用性选择）
3. 压图拟声词  → 模型擦除 + 纹理回填（首期只做模型擦除）

已知陷阱：
- AOT 的 reflect pad 在 ROI 短边 < 约 200px 时会报 "pre-pad exceeds maximum"
  → 先把短边放大到 >=200 再缩回
- LaMa 不能整图 fp16/int8 全量量化，只能 weight-only（BN running_var ~ 48 万 > 65504）
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np
from dataclasses import replace

from ..config import Config
from ..core.ir import Region
from . import registry

log = logging.getLogger("imagesmith.inpaint")


def default_inpaint_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        cand = base / "assets" / ".inpaint_models"
        if cand.is_dir():
            return cand
    return Path("models")


def _grow_anchored(lab: np.ndarray, seed: np.ndarray, iters: int, thresh: float) -> np.ndarray:
    """锚定区域生长：前景只向「与已有前景中位色相近」的像素生长。

    manga-image-translator 用 DenseCRF（unary 锚定输入掩码 + 双边核，位移有界）实现同目的；
    pydensecrf 在 Windows 上装不上，这里用有界生长做低保真替代：
    每轮只外扩 1px、颜色门（描边/光晕与字同色→吸进；画面纹理色异→挡住）、
    轮数有界——物理上跑不远。参考色每轮小幅跟随（0.7/0.3），防止初始中位色
    偏一边时整个梯度区吸不进来。
    """
    fg = (seed > 0).astype(np.uint8)
    if not fg.any():
        return fg
    med = np.median(lab[fg > 0], axis=0)
    for _ in range(max(1, iters)):
        dil = cv2.dilate(fg, np.ones((3, 3), np.uint8))
        cand = (dil > 0) & (fg == 0)
        if not cand.any():
            break
        diff = np.abs(lab - med[None, None, :]).sum(axis=2)
        accept = cand & (diff < thresh)
        if not accept.any():
            break
        fg[accept] = 1
        med = 0.7 * med + 0.3 * np.median(lab[fg > 0], axis=0)
    return fg



class Eraser:
    def __init__(self, kind: str, model_dir: Path | None = None, threads: int = 0, arena: bool = False):
        self.kind = registry.resolve_inpainter(kind)
        self.model_dir = Path(model_dir) if model_dir else default_inpaint_dir()
        self.threads = threads
        self.arena = arena
        self._session = None
        self._names: list[str] = []
        self._mask_idx = 1
        self._fixed_hw = None

    # ------------------------------------------------------------------
    def _get_session(self):
        return self._load_model()

    def _load_model(self):
        """加载擦字模型：优先 LGLaMa（int8 QDQ），缺了/加载失败退回旧 LaMa。
        LGLaMa 必须通过 backend 的 convert=True 路径（OV convert_model）加载；
        旧 lama_manga.onnx 保留作回退。文件损坏/被占用时逐个候选尝试。"""
        if self._session is not None:
            return self._session
        # LGLaMa：与 lama_manga 同源的 AnimeMangaInpainting 权重做了 int8 QDQ
        # （85MB），OV 下局部推理约快 20%；旧 LaMa 作为非量化回退。
        prefer = [("lg_lama_qdq.onnx", True), ("lama_manga.onnx", False)] \
            if self.kind in ("auto", "lama") else []
        from .backend import make_session

        for name, convert in prefer:
            path = self.model_dir / name
            if not path.is_file():
                continue
            try:
                self._session = make_session(path, threads=self.threads, arena=self.arena,
                                             convert=convert)
            except Exception as exc:  # noqa: BLE001 - 坏模型只降级，不炸页面
                log.warning("inpaint model %s unavailable (%s); trying next", name, exc)
                self._session = None
                continue
            self._names = [i.name for i in self._session.get_inputs()]
            # 输入按名字认：带 mask 的张量给掩码，另一个给图。认不出就按原顺序。
            self._mask_idx = next((i for i, n in enumerate(self._names) if "mask" in n.lower()), 1)
            self._img_idx = 1 - self._mask_idx
            # 固定空间尺寸的导出模型（如 512×512）要整块补边，记下目标尺寸；
            # 动态尺寸记 None。
            shp = self._session.get_inputs()[self._img_idx].shape
            self._fixed_hw = (shp[2], shp[3]) if len(shp) == 4 and all(
                isinstance(d, int) and d > 0 for d in shp[2:4]) else None
            log.info("inpaint model: %s (inputs %s)", path.name, self._names)
            return self._session
        return None

    # ------------------------------------------------------------------
    def erase(self, img: np.ndarray, regions: list[Region], cfg: Config,
              prob: np.ndarray | None = None,
              ctd_seg: np.ndarray | None = None,
              masks: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """masks: 可选 {id(region): (mask, stats)} —— 调用方已算好掩码时传进来，
        避免重复计算（overlap 模式需要先按掩码判断"能否提前擦"）。"""
        out = img.copy()
        full_mask = np.zeros(img.shape[:2], np.uint8)
        sigma = float(getattr(cfg, "erase_feather", 0.5) or 0.0)
        h_img, w_img = img.shape[:2]
        for region in regions:
            pre = masks.get(id(region)) if masks else None
            if pre is not None:
                mask, stats = pre
            else:
                mask, stats = self._region_mask(img, region, cfg, prob, ctd_seg)
            if mask is None:
                continue
            filled, fy0, fy1, fx0, fx1 = self._fill(out, region, mask, cfg, stats, prob)
            # 掩码包围盒：full_mask 合并与羽化都在盒子附近做完，不扫整页。
            bx, by, bw, bh = cv2.boundingRect(mask)
            if bw <= 0 or bh <= 0:
                region.mask = mask
                continue
            # 羽化宽度 = cfg.erase_feather（像素）。0 表示硬边（仍保留 1px 反锯齿由 sigma=0.5 完成）。
            # 历史教训：原值固定 2.0 会在掩码外多出半透明带，
            # 带内 1/4~2/3 的深色墨线被冲淡 → 气泡描边发虚、四角模糊。
            # 窗口外 alpha 恒为 0，取 bbox 外扩核半径 + 8px（OpenCV 浮点高斯会按
            # SIMD 宽度多读边界，外扩不足会差 1ULP），结果与整页模糊逐像素一致。
            rad = max(1, int(np.ceil(4.0 * sigma)) + 8) if sigma > 0.0 else 1
            wx0 = max(0, bx - rad)
            wy0 = max(0, by - rad)
            wx1 = min(w_img, bx + bw + rad)
            wy1 = min(h_img, by + bh + rad)
            m_win = (mask[wy0:wy1, wx0:wx1] > 0).astype(np.float32)
            if sigma <= 0.0:
                a = m_win[:, :, None]
            else:
                a = cv2.GaussianBlur(m_win, (0, 0), sigma)[:, :, None]
            dst = out[wy0:wy1, wx0:wx1]
            if filled is not None:
                # 只有 ROI 内被填充过，ROI 外 layer 与 dst 相同（等价于旧版整页 res）
                layer = dst.copy()
                iy0, iy1 = max(fy0, wy0), min(fy1, wy1)
                ix0, ix1 = max(fx0, wx0), min(fx1, wx1)
                if iy0 < iy1 and ix0 < ix1:
                    layer[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = \
                        filled[iy0 - fy0:iy1 - fy0, ix0 - fx0:ix1 - fx0]
            else:
                layer = dst
            mixed = dst.astype(np.float32) * (1 - a) + layer.astype(np.float32) * a
            out[wy0:wy1, wx0:wx1] = np.clip(mixed, 0, 255).astype(np.uint8)
            full_mask[by:by + bh, bx:bx + bw] = np.maximum(
                full_mask[by:by + bh, bx:bx + bw], mask[by:by + bh, bx:bx + bw])
            region.mask = mask
        return out, full_mask

    # ------------------------------------------------------------------
    def _region_mask(self, img: np.ndarray, region: Region, cfg: Config,
                     prob: np.ndarray | None = None,
                     ctd_seg: np.ndarray | None = None) -> tuple[np.ndarray | None, tuple[float, float, np.ndarray, float]]:
        """返回 (擦除掩码, 环形采样统计)。

        工作窗裁剪为性能重构，判定逻辑不变。
        掩码按 erase_mode 两路：

        - lama（压图字/透底）：主源 = CTD seg 连通块**逐行归属**（对齐 manga-image-translator
          complete_mask：重叠率 = 交面积/min(CC,行面积)，argmax 选行；CC 面积
          ≥ 4×region 面积的巨块只收行邻域）∪ det 概率核，再**锚定生长**吸
          描边/光晕，0.3×字号膨胀收尾。
        - flat（泡/框内实底）：文字块(6%外扩+膨胀+0.5×字号再扩) ∩ 气泡形状
          (内缩 3px) 直接整块涂底色，∪ CTD 字形兜底（捡 det 漏识别的行）。

        **工作窗裁剪**：全部计算在 region ∪ bubble 外扩 60px 的窗口坐标系里做
        （坐标整体平移），掩码贴回页级——逐 region 的
        整页 LAB/生长/CC 是擦除 44s 的主因，裁剪后成本 ∝ 工作窗面积。
        """
        h_full, w_full = img.shape[:2]
        rr = region.rect
        bb = region.bubble
        wx0 = max(0, min(rr[0], bb[0] if bb else rr[0]) - 60)
        wy0 = max(0, min(rr[1], bb[1] if bb else rr[1]) - 60)
        wx1 = min(w_full, max(rr[2], bb[2] if bb else rr[2]) + 60)
        wy1 = min(h_full, max(rr[3], bb[3] if bb else rr[3]) + 60)
        if wx1 - wx0 < 8 or wy1 - wy0 < 8:
            return None, (1.0, 255.0)

        img_w = img[wy0:wy1, wx0:wx1]
        gray = cv2.cvtColor(img_w, cv2.COLOR_BGR2GRAY)
        ctd_w = ctd_seg[wy0:wy1, wx0:wx1] if ctd_seg is not None else None
        prob_w = prob[wy0:wy1, wx0:wx1] if prob is not None else None
        bm_use = (region.bubble_mask[wy0:wy1, wx0:wx1] > 0).astype(np.uint8) * 255 \
            if region.bubble_mask is not None else None
        h, w = img_w.shape[:2]

        # region 坐标平移到窗口系（quad/lines/bubble 整体 −(wx0, wy0)）
        off = np.array([wx0, wy0], np.float32)
        region_w = replace(
            region,
            quad=region.quad - off,
            lines=[replace(l, quad=l.quad - off) for l in (region.lines or [])],
            bubble=((bb[0] - wx0, bb[1] - wy0, bb[2] - wx0, bb[3] - wy0) if bb else None),
        )
        region_w.bubble_mask = None          # 已裁成 bm_w，区域字段不再用

        parts = region_w.lines or [region_w]
        rects = [p_.rect for p_ in parts]
        rx0 = min(x0 for x0, _, _, _ in rects)
        ry0 = min(y0 for _, y0, _, _ in rects)
        rx1 = max(x1 for _, _, x1, _ in rects)
        ry1 = max(y1 for _, _, _, y1 in rects)
        line_fonts = [max(10, min(x1 - x0, y1 - y0)) for x0, y0, x1, y1 in rects]
        font = int(np.median(line_fonts))
        mode = getattr(region_w, "erase_mode", "lama")

        ex = max(3, min(int(round(0.6 * font)), 28))
        zone = np.zeros((h, w), np.uint8)
        for p_ in parts:
            x0, y0, x1, y1 = p_.rect
            cv2.rectangle(zone, (max(0, x0 - ex), max(0, y0 - ex)),
                          (min(w, x1 + ex), min(h, y1 + ex)), 255, -1)
            cv2.fillPoly(zone, [p_.quad.astype(np.int32)], 255)
        if not zone.any():
            return None, (1.0, 255.0)
        stats = _ring_stats(img_w, zone)

        g = np.zeros((h, w), np.uint8)
        if ctd_w is not None:
            g = (ctd_w > 0.5).astype(np.uint8) * 255 & zone
        if prob_w is not None:
            g |= ((prob_w > 0.4) & (zone > 0)).astype(np.uint8) * 255

        k3 = np.ones((3, 3), np.uint8)

        if mode == "flat":
            zt = np.zeros((h, w), np.uint8)
            for x0, y0, x1, y1 in rects:
                gx = max(2, int(round((x1 - x0) * 0.06)))
                gy = max(2, int(round((y1 - y0) * 0.06)))
                cv2.rectangle(zt, (max(0, x0 - gx), max(0, y0 - gy)),
                              (min(w, x1 + gx), min(h, y1 + gy)), 255, -1)
            rw, rh = rx1 - rx0, ry1 - ry0
            cap = max(3, int(round(0.18 * min(rw, rh))))
            k = max(3, min(int(cfg.mask_dilation), cap)) | 1
            rect_mask = cv2.dilate(zt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            if bm_use is not None:
                # 矩形大块填充向里缩 3px（不贴泡边/框线，08 号反馈）；
                # 字形兜底用完整气泡形状（贴边的字照样擦）
                bm_in = cv2.erode(bm_use, k3, iterations=3)
                gd = g
                if int((g > 0).sum()) >= 60:
                    gd = cv2.dilate(g, cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (max(3, int(font * 0.3)) | 1,) * 2))
                ctd_full = np.where(bm_use > 0, gd, 0).astype(np.uint8)
                mask = np.where(bm_use > 0,
                                np.maximum(np.where(bm_in > 0, rect_mask, 0), ctd_full),
                                0).astype(np.uint8)
            elif int((g > 0).sum()) >= 60:
                mask = cv2.dilate(g, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (max(3, int(font * 0.3)) | 1,) * 2))
            else:
                # CTD/prob 双沉默但 det/OCR 都读到了（大页小字）→
                # 掩码回退为文字块本身
                mask = rect_mask.copy()
            if mask is not None:
                big_ink = _big_dark_components(gray, int(getattr(cfg, "ink_protect_min_area", 800)))
                inner = np.zeros((h, w), np.uint8)
                for p_ in parts:
                    x0, y0, x1, y1 = p_.rect
                    cv2.rectangle(inner, (int(x0) - 3, int(y0) - 3), (int(x1) + 3, int(y1) + 3), 255, -1)
                allow = (inner > 0) | (gray >= 120) | (~big_ink)
                mask = np.where(allow, mask, 0).astype(np.uint8)
        else:
            seeds = np.zeros((h, w), np.uint8)
            if ctd_w is not None:
                cm = (ctd_w > 0.5).astype(np.uint8) * 255
                num, labels, cstats, _ = cv2.connectedComponentsWithStats(cm)
                rarea = max(1, (rx1 - rx0) * (ry1 - ry0))
                for lab_ in range(1, num):
                    if cstats[lab_, cv2.CC_STAT_AREA] <= 9:
                        continue
                    bx, by = cstats[lab_, cv2.CC_STAT_LEFT], cstats[lab_, cv2.CC_STAT_TOP]
                    bw_, bh_ = cstats[lab_, cv2.CC_STAT_WIDTH], cstats[lab_, cv2.CC_STAT_HEIGHT]
                    if bx + bw_ < rx0 - ex or bx > rx1 + ex or by + bh_ < ry0 - ex or by > ry1 + ex:
                        continue                  # 扩区外：无关
                    cc = (labels == lab_)
                    if cstats[lab_, cv2.CC_STAT_AREA] >= 4 * rarea:
                        # 巨块（sfx 墙/艺术字连体）：只收行邻域 ±0.5×字号
                        local = np.zeros((h, w), np.uint8)
                        for x0, y0, x1, y1 in rects:
                            m2 = max(3, int(round(0.5 * font)))
                            cv2.rectangle(local, (max(0, x0 - ex - m2), max(0, y0 - ex - m2)),
                                          (min(w, x1 + ex + m2), min(h, y1 + ex + m2)), 255, -1)
                        seeds[cc & (local > 0)] = 255
                    else:
                        seeds[cc] = 255
            if prob is not None:
                seeds |= ((prob_w > 0.4) & (zone > 0)).astype(np.uint8) * 255
            if not seeds.any():
                seeds = zone.copy()               # det/OCR 双认可的文字块
            lab_img = cv2.cvtColor(img_w, cv2.COLOR_BGR2LAB).astype(np.float32)
            grown = _grow_anchored(lab_img, seeds, iters=max(4, font // 8), thresh=90.0)
            mask = (grown * 255).astype(np.uint8)
            dsize = max(3, int(font * 0.3)) | 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dsize, dsize)))

        if mask is None or not mask.any():
            return None, stats

        if mode != "flat":
            ring = np.zeros((h, w), np.uint8)
            m3 = max(3, int(round(0.3 * font)))
            for x0, y0, x1, y1 in rects:
                cv2.rectangle(ring, (max(0, x0 - m3), max(0, y0 - m3)),
                              (min(w, x1 + m3), min(h, y1 + m3)), 255, -1)
            cur = (mask > 0).astype(np.uint8)
            for _ in range(2):
                cand = (cv2.dilate(cur, k3) > 0) & (cur == 0) & (ring > 0)
                take = cand & (gray >= 165)
                if not take.any():
                    break
                cur[take] = 1
            mask = (cur * 255).astype(np.uint8)

        if mode == "flat":
            keep = zt.copy()
            if bm_use is not None:
                keep = keep | cv2.erode(bm_use, k3, iterations=3)
        else:
            keep = zone.copy()
            m2 = max(3, int(round(0.5 * font)))
            keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m2 + 1, 2 * m2 + 1)))
            if bm_use is not None:
                keep = keep | bm_use
        mask = np.where(keep > 0, mask, 0).astype(np.uint8)
        if not mask.any():
            return None, stats

        # 贴回页级坐标系
        full = np.zeros((h_full, w_full), np.uint8)
        full[wy0:wy1, wx0:wx1] = mask
        return full, stats

    def _fill(self, img: np.ndarray, region: Region, mask: np.ndarray, cfg: Config,
              stats: tuple[float, float, np.ndarray, float] = (1.0, 255.0, np.zeros(3, np.float32), 0.0),
              prob: np.ndarray | None = None) -> np.ndarray:
        """返回 (填充后的 ROI 小图, y0, y1, x0, x1)；不再拷贝整页。

        kind="none" 或无需填充时返回 (None, 0, 0, 0, 0)，调用方按"层与当前图相同"处理。
        """
        if self.kind == "none":
            return None, 0, 0, 0, 0
        h, w = img.shape[:2]
        x0, y0, x1, y1 = region.rect
        # ROI 必须盖住掩码的全部范围：③ CTD 归属掩码可能延伸到 region.rect 之外
        # （04#5 第三行在 region 框外 41px——ROI 不盖到就永远擦不到）
        bxm, bym, bwm, bhm = cv2.boundingRect(mask)
        if bwm > 0 and bhm > 0:
            y0 = min(y0, bym)
            y1 = max(y1, bym + bhm)
            x0 = min(x0, bxm)
            x1 = max(x1, bxm + bwm)
        y0, x0 = max(0, y0), max(0, x0)
        y1, x1 = min(img.shape[0], y1), min(img.shape[1], x1)
        pad = int(cfg.inpaint_padding)
        # 掩码几乎盖满 ROI 时纸色采样区就没了（会把气泡外的头发、网点算成纸色），
        # 所以要往外扩到"掩码占比 < 60%"为止，而不是把整块 ROI 硬塞进统计。
        for _ in range(4):
            X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
            X1, Y1 = min(w, x1 + pad), min(h, y1 + pad)
            m = mask[Y0:Y1, X0:X1]
            if m.size == 0 or float((m > 0).mean()) < 0.6:
                break
            pad = int(pad * 1.6) + 4
        x0, y0, x1, y1 = X0, Y0, X1, Y1
        roi = img[y0:y1, x0:x1]

        # ③ 两路合并：擦除决策已在擦除前用原图一次性预计算（signals.assign →
        # region.erase_mode），这里只照着执行。旧的 ring_*/flat_ok/_cover_score/
        # degraded_flat 判据全部退役（函数保留可回滚）——它们在填色那一刻猜底色，
        # 方向与人工真值相反（35 号 09/13 判平涂、04/05 判 LaMa），且用的是被
        # 前序区域擦过的图。方向反转：默认 LaMa，只有确凿均匀实底才平涂。
        is_bubble = region.bubble is not None or region.bubble_fill >= 0.5
        ring_uniform = _ring_is_uniform(stats)
        # 内部采样：掩码内"与背景色距离近"的像素 = "要被填掉的背景"本身（平涂取色用）。
        # 不能用 prob<0.2 排除文字——det 对低对比彩色字无响应，粉字像素会漏进来
        # 把采样染成粉色（白盒平涂偏粉），颜色距离才靠得住。
        int_color: np.ndarray | None = None
        int_uniform = False
        bgc = region.bg_color
        if bgc is not None:
            sel = m > 0
            if int(sel.sum()) >= 40:
                ipx = roi[sel].astype(np.int16)
                dist = np.abs(ipx - np.array(bgc, np.int16)).sum(axis=1)
                near = ipx[dist <= 60]
                if len(near) >= max(40, int(0.25 * len(ipx))):
                    int_color = np.median(near, axis=0).astype(np.float32)
                    istd = float(near.astype(np.float32).std(axis=0).mean())
                    int_uniform = istd <= 14.0
        mode = (getattr(region, "erase_mode", "") or "lama").lower()
        if self.kind == "lama":
            # 强制档就真强制：显式选了模型就全走模型。
            use_model = True
        elif self.kind == "flat":
            use_model = False
        elif mode == "flat":
            use_model = False
        else:
            # "lama" 及一切未知值：兜底走模型（方向反转的核心——错往模型侧安全）
            use_model = True
        flat_color: np.ndarray | None
        if use_model:
            flat_color = None
        else:
            # 平涂取色：内部均匀色（掩码内近 bg 中位，最直接）> 环中位色（均匀彩底）
            # > 直方图众数 paper（纸色老路线）。
            if int_color is not None and int_uniform:
                flat_color = int_color
            elif ring_uniform:
                flat_color = stats[2]
            else:
                flat_color = _paper_color(roi, m)[0]

        filled_roi: np.ndarray
        if use_model:
            # ③：Telea 分支已删除（12/15 两个黄色实底气气泡上沿都有它从黑分格线
            # 拖出的黑锯齿，实底也照拖，无条件有害）。所有模型路由一律 LaMa 系
            # （生成式重建，manga-image-translator 源码同款：掩码内取生成结果）。
            model_out = self._inpaint_model(roi, m, cfg)
            filled_roi = model_out if model_out is not None else np.full_like(roi, _paper_color(roi, m)[0])
        else:
            filled_roi = np.full_like(roi, flat_color)

        return filled_roi, y0, y1, x0, x1

    def _inpaint_model(self, roi: np.ndarray, mask: np.ndarray, cfg: Config) -> np.ndarray | None:
        sess = self._get_session()
        if sess is None:
            return None
        h0, w0 = roi.shape[:2]
        fixed = getattr(self, "_fixed_hw", None)
        # 固定输入的模型（如 512×512）：大 ROI 平铺成 512×512 窗口
        # 逐块推理。整块缩到 512 会把内容压糊（中央白衬衫区出现竖向涂抹、
        # 刊头缩成 512×29 的细丝），平铺保住原生分辨率；只有掩码下的像素会被
        # 采用（_blend 按 alpha），所以拼接质量只影响掩码附近。
        if fixed and max(h0, w0) > fixed[0]:
            return self._inpaint_tiled(sess, roi, mask, fixed[0])
        return self._inpaint_whole(sess, roi, mask, cfg, fixed)

    def _inpaint_whole(self, sess, roi: np.ndarray, mask: np.ndarray, cfg: Config,
                       fixed: tuple[int, int] | None) -> np.ndarray:
        h0, w0 = roi.shape[:2]
        h, w = h0, w0
        # 动态输入的模型（AOT）：长边压到 inpaint_max_edge（激活峰值随 ROI 面积增长，
        # 512 约 270MB，不设上限 1.7GB），最后统一放大回原尺寸。
        limit = 0 if fixed else (int(cfg.inpaint_max_edge or 0) or 0)
        if limit and max(h, w) > limit:
            s = limit / float(max(h, w))
            nw, nh = max(8, int(round(w * s))), max(8, int(round(h * s)))
            roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            h, w = nh, nw
        hc, wc = h, w   # 缩放后、补边前的尺寸（推理完裁回到这个窗口）
        # 补边不用"放大短边"来凑：极端横条（刊头 1177×66）先放大再压 512 会变成
        # 512×29 的细丝，模型等于没看见内容（粉底上只抹一道灰）。replicate
        # 补边 + 推理完裁掉，两种模型都这么处理：
        # - AOT 的 reflect pad 在短边 < 约 200px 时报 "pre-pad exceeds maximum" → 补到 200
        # - 固定 512×512 的 LaMa → 四边补齐到 512（补边区掩码置 0，当上下文用）
        top = left = 0
        if fixed:
            if h < fixed[0]:
                roi = cv2.copyMakeBorder(roi, 0, fixed[0] - h, 0, 0, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, 0, fixed[0] - h, 0, 0, cv2.BORDER_CONSTANT, value=0)
                h = fixed[0]
            if w < fixed[1]:
                roi = cv2.copyMakeBorder(roi, 0, 0, 0, fixed[1] - w, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, 0, 0, 0, fixed[1] - w, cv2.BORDER_CONSTANT, value=0)
                w = fixed[1]
        elif min(h, w) < 200:
            p = 200 - min(h, w)
            if h <= w:
                top = p // 2
                roi = cv2.copyMakeBorder(roi, top, p - top, 0, 0, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, top, p - top, 0, 0, cv2.BORDER_CONSTANT, value=0)
            else:
                left = p // 2
                roi = cv2.copyMakeBorder(roi, 0, 0, left, p - left, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, 0, 0, left, p - left, cv2.BORDER_CONSTANT, value=0)
            h, w = roi.shape[:2]
        if fixed:
            im, mk = roi, mask          # 已是模型要的尺寸，不用再挤到 8 的倍数
        else:
            rh = max(8, (h // 8) * 8)
            rw = max(8, (w // 8) * 8)
            im = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
        o = self._run_model(sess, im, mk)
        if fixed:
            o = o[0:hc, 0:wc]
        else:
            o = cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA)
            o = o[top : top + hc, left : left + wc]
        if (o.shape[0], o.shape[1]) != (h0, w0):
            o = cv2.resize(o, (w0, h0), interpolation=cv2.INTER_AREA)
        return o

    def _inpaint_tiled(self, sess, roi: np.ndarray, mask: np.ndarray, F: int) -> np.ndarray:
        """固定尺寸模型的大 ROI 平铺推理：原生分辨率切 F×F 窗口（64px 重叠），
        逐块推理后按窗函数加权拼接。只有掩码附近的结果会被用到，但窗函数
        还是全块算——防止掩码正好骑在块缝上时出现接缝痕。"""
        h0, w0 = roi.shape[:2]
        step = F - 64
        acc = np.zeros((h0, w0, 3), np.float32)
        wsum = np.zeros((h0, w0, 1), np.float32)
        ys = list(range(0, max(1, h0 - F + 1), step)) or [0]
        xs = list(range(0, max(1, w0 - F + 1), step)) or [0]
        if ys[-1] + F < h0:
            ys.append(h0 - F)
        if xs[-1] + F < w0:
            xs.append(w0 - F)
        for ty in ys:
            for tx in xs:
                th, tw = min(F, h0 - ty), min(F, w0 - tx)
                tile = roi[ty : ty + th, tx : tx + tw]
                tmk = mask[ty : ty + th, tx : tx + tw]
                pt = F - th
                pl = F - tw
                if pt:
                    tile = cv2.copyMakeBorder(tile, 0, pt, 0, 0, cv2.BORDER_REPLICATE)
                    tmk = cv2.copyMakeBorder(tmk, 0, pt, 0, 0, cv2.BORDER_CONSTANT, value=0)
                if pl:
                    tile = cv2.copyMakeBorder(tile, 0, 0, 0, pl, cv2.BORDER_REPLICATE)
                    tmk = cv2.copyMakeBorder(tmk, 0, 0, 0, pl, cv2.BORDER_CONSTANT, value=0)
                o = self._run_model(sess, tile, tmk)[:th, :tw]
                # 窗函数：块内 1.0，向块边缘线性衰减到 0（重叠区两侧加权平均）
                wx = np.minimum(np.arange(tw) + 1, np.arange(tw)[::-1] + 1).astype(np.float32)
                wy = np.minimum(np.arange(th) + 1, np.arange(th)[::-1] + 1).astype(np.float32)
                wt = np.minimum(wy[:, None], wx[None, :])[:, :, None]
                wt = np.minimum(wt, F) / max(1, min(64, min(th, tw) // 2))
                wt = np.clip(wt, 0.0, 1.0)
                acc[ty : ty + th, tx : tx + tw] += o.astype(np.float32) * wt
                wsum[ty : ty + th, tx : tx + tw] += wt
        wsum = np.maximum(wsum, 1e-6)
        return np.clip(acc / wsum, 0, 255).astype(np.uint8)

    def _run_model(self, sess, im: np.ndarray, mk: np.ndarray) -> np.ndarray:
        mf = (mk > 0).astype(np.float32)[None, None]
        # 掩码区必须先清零再喂模型（对齐 manga-image-translator inpainting_lama_mpe.py:92 的
        # `img_torch *= (1 - mask_torch)`）。不清零时模型能直接看到原文像素，
        # 于是"照抄"甚至"按周围笔画补全"出文字——LaMa 会把英文原文重绘回
        # 原处、把白衬衫上的小字脑补成粉色团，根因都是这个输入泄漏。
        # 清零后模型只在上下文里生成，掩码内才是真正的重建。
        imf = np.transpose(im.astype(np.float32) / 255.0, (2, 0, 1))[None] * (1.0 - mf)
        feed = {self._names[self._img_idx]: imf, self._names[self._mask_idx]: mf}
        o = sess.run(None, feed)[0][0]
        o = np.transpose(o, (1, 2, 0))
        if o.min() < -0.2:
            o = (o + 1.0) * 127.5
        elif o.max() <= 1.5:
            o = o * 255.0
        return np.clip(o, 0, 255).astype(np.uint8)


_ERASER_CACHE: dict[str, "Eraser"] = {}
_ERASER_LOCK = threading.Lock()


def get_eraser(kind: str, model_dir: Path | None = None, threads: int = 0,
               arena: bool = False) -> "Eraser":
    """进程级擦字模型单例（按 kind / model_dir / threads 缓存）。

    为什么需要：`Eraser._session` 是**实例级**缓存，Pipeline 每次 new 一个就把
    模型权重重新读一遍。同一张图在同一进程里连跑三次耗时接近，
    差的 0.5–0.6s 就是重复加载 + 首次推理 warmup；13 张图串跑时这笔钱要付 13 次。
    常驻服务（FastAPI 后端、批量任务）更应该复用同一个 session。

    线程安全：ONNX Runtime 的 `session.run` 本身可重入，多线程共享一个 session 没有
    额外风险；并发**首次创建**用锁挡住，避免同时加载出多份权重（每份数百 MB）。
    """
    key = f"{kind}|{model_dir or ''}|{threads}|{int(bool(arena))}"
    er = _ERASER_CACHE.get(key)
    if er is None:
        with _ERASER_LOCK:
            er = _ERASER_CACHE.get(key)
            if er is None:
                er = Eraser(kind, model_dir=model_dir, threads=threads, arena=arena)
                _ERASER_CACHE[key] = er
    return er



def _cover_score(img: np.ndarray, region) -> tuple[float, float]:
    """文字底下的「承载体」评分，返回 (Δ, std_hi)。

    Δ = median(文字框内) − median(框外 25px 环)
      ≥ +20：坐在比周围亮的一块东西上（白气泡 / 半透浅底 / 灰气泡）
      ≈   0：没有承载体——白字直接压在画面上（无框对话 −1/0/0）
      ≤ −20：坐在比周围暗的块上（黑底白字）

    std_hi = 框内最亮 30% 像素的标准差。这块"底"若是纯白/纯色，std 接近 0；
    若有网点或画面纹理，会明显升高。用它排除"虽然是亮的、但是有纹理的画面"。
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in region.rect]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0, 999.0
    pd = 25
    X0, Y0 = max(0, x0 - pd), max(0, y0 - pd)
    X1, Y1 = min(w, x1 + pd), min(h, y1 + pd)
    sub = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
    inner = sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    ring = np.ones(sub.shape, bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    if not ring.any():
        return 0.0, 999.0
    delta = float(np.median(inner)) - float(np.median(sub[ring]))
    hi = inner[inner >= np.percentile(inner, 70)]
    std_hi = float(hi.std()) if hi.size else 999.0
    return delta, std_hi


def _ring_stats(img: np.ndarray, zone: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """采样掩码外一圈的"背景环"，返回 (纸色占比, 平均灰度, 中位色BGR, 色散)。

    这一圈回答两个问题：
    - 是不是"纸"（亮 + 低饱和）→ 决定平涂和矩形掩码（黑白漫画的老路线）
    - 是不是"均匀色"（色散小，不限明度饱和度）→ 粉色刊头这类均匀彩底，
      平涂同样干净，比模型抹一道灰强得多
    环太窄采不到像素时全按"不可信"处理：占比 0、色散拉满，走模型。
    """
    k = 9 | 1
    ring = cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ring = (ring > 0) & (zone == 0)
    n = int(ring.sum())
    if n < 40:
        return 0.0, 0.0, np.zeros(3, np.float32), 255.0
    px = img[ring].astype(np.int16)
    gray = px.mean(axis=1)
    spread = px.max(axis=1) - px.min(axis=1)
    paperish = (gray >= 185) & (spread <= 40)
    color = np.median(px, axis=0).astype(np.float32)
    std = float(px.astype(np.float32).std(axis=0).mean())
    return float(paperish.mean()), float(gray.mean()), color, std


def _ring_is_paper(stats: tuple[float, float, np.ndarray, float]) -> bool:
    share, gray = stats[0], stats[1]
    return share >= 0.6 and gray >= 170


def _ring_is_uniform(stats: tuple[float, float, np.ndarray, float]) -> bool:
    return stats[3] <= 12.0


def interior_stats(img: np.ndarray, prob: np.ndarray, rect: tuple[int, int, int, int],
                   ) -> tuple[float, float, int, np.ndarray]:
    """文字框内部"非文字像素"的 (纸色占比, 色散, 像素数, 中位色)。两处用途：

    - pipeline.is_art_text：缝隙是画（压图大字）还是均匀底（字幕框）
    - _fill 的内部平涂分支：掩码内非文字像素就是"要被填掉的背景"本身
    prob<0.2 的像素 = 文字笔画缝隙里的背景。像素太少返回保守值 (0,255,n,黑)。
    """
    x0, y0, x1, y1 = rect
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0, 255.0, 0, np.zeros(3, np.float32)
    bg = (prob[y0:y1, x0:x1] < 0.2)
    n = int(bg.sum())
    if n < 40:
        return 0.0, 255.0, n, np.zeros(3, np.float32)
    px = img[y0:y1, x0:x1][bg].astype(np.int16)
    gray = px.mean(axis=1)
    spread = px.max(axis=1) - px.min(axis=1)
    paperish = (gray >= 185) & (spread <= 40)
    color = np.median(px, axis=0).astype(np.float32)
    return float(paperish.mean()), float(px.astype(np.float32).std(axis=0).mean()), n, color




def _stroke_px(mask: np.ndarray) -> float:
    """掩码笔画的 p90 宽度（距离变换 ×2）。细笔画局部插值即可，粗笔画才上模型。"""
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    vals = dist[dist > 0]
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, 90)) * 2.0


def _glyph_mask(zone: np.ndarray, prob: np.ndarray, region: Region) -> np.ndarray | None:
    """擦除掩码 = det 核（行高膨胀，原口径）+ [lama 区] manga-image-translator 式 CTD CC 归属与 grabCut 精修。

    det 核部分：DBNet 概率图是收缩核（prob>0.4 只盖行高中段），按行高 0.25
    膨胀补回字形全高，逐行处理防漫到行间。

    CTD 部分（仅 erase_mode=lama 的区，平涂区不需要——扩掩码会让单色压过
    同色系边界）移植 manga-image-translator `mask_refinement/text_mask_utils.py::complete_mask`：
    1. CTD seg 的连通块**不预裁 zone**——漏框行（04#5 第三行 det 漏框）的
       字像素靠 CC 归属捞回；
    2. 行框边界线把 mask 切开（防跨行连片）；
    3. 每个 CC 按与 region 的重叠率/质心距离归属（≥1e-2 或 dist<0.5×字号，
       面积≥10，CC 小于 region 才收——大 CC 是背景）；
    4. grabCut（DenseCRF 的内置替代）沿颜色
       边界精修：CC 当初始前景、其余当背景，把描边/光晕/扩散吸进前景；
    5. 0.3×字号膨胀盖描边外沿（manga-image-translator 同款）。
    失败/过小回退矩形掩码。
    """
    h, w = zone.shape[:2]
    out = np.zeros_like(zone)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for r in (region.lines or [region]):
        x0, y0, x1, y1 = r.rect
        gx = max(2, int(round((x1 - x0) * 0.06)))
        gy = max(2, int(round((y1 - y0) * 0.06)))
        sub = np.zeros_like(zone)
        cv2.rectangle(sub, (max(0, x0 - gx), max(0, y0 - gy)), (min(w, x1 + gx), min(h, y1 + gy)), 255, -1)
        cv2.fillPoly(sub, [r.quad.astype(np.int32)], 255)
        g = ((prob > 0.4) & (sub > 0)).astype(np.uint8) * 255
        # 0.25 = 补回 DBNet 核收缩的字形全高。字号 = 行框短边（横排=行高、
        # 竖排=列宽，同 manga-image-translator 四边形短边与 _ctd_attributed 口径）——仅 lama 区
        # （压在画面上，掩码必须贴字形免得 LaMa 凭空发明）。flat 区保持旧口径
        # 行框高：平涂色=均匀底色，掩码大毫发无损，贴字反而留 AA 边成残影
        # （竖排列：核 9px → 满页字残影；实心条带反而干净）。
        base = (y1 - y0) if region.erase_mode != "lama" else min(x1 - x0, y1 - y0)
        k = max(5, int(round(0.25 * max(4, base)))) | 1
        g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out |= g & sub
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    zone_px = int((zone > 0).sum())
    if int((out > 0).sum()) < max(60, 0.05 * zone_px):
        out = None

    return out



def _ctd_attributed(img: np.ndarray, ctd_seg: np.ndarray, region: Region) -> np.ndarray | None:
    """③ manga-image-translator complete_mask 移植（lama 区专用）：CTD seg 连通块逐行归属 + grabCut 颜色精修。

    治两类 det_prob/矩形掩码盖不住的场景：
    - 漏框行（04#5 第三行 det 漏框）：CC 归属不预裁 zone，漏框行的字像素
      按重叠率/距离归属到 region；
    - 白描边/扩散（28 号鬼影、04 号 IT'S FATE）：grabCut 沿颜色边界把描边、
      光晕、扩散吸进前景（DenseCRF 的内置替代）。

    对齐 manga-image-translator 原版语义（09 竖排深底页怒气泡整泡被擦的修复）：
    - 行字号 = 行框短边（横排=行高、竖排=列宽，同 manga-image-translator 四边形短边）。原实现用
      「行高中位数受 region 封顶」，竖排页是字号的 3~4 倍（126~147 vs 40）；
    - CC 逐行归属：重叠率分母 = min(CC 面积, 行框面积)（原为 region 面积，
      region 大 → 小重叠也算高比率）；
    - 距离门 = 1.0×min(字号, CC 短边)，仅作重叠率 ≤1e-2 的 fallback。原为
      dist < text_size（竖排页松 6~8 倍，邻泡白字划给本区喂泛洪）；曾试 manga-image-translator
      的 0.5×，漏框行（距行框 18~35px）被拒→残影，1.0×
      恰好隔开救援（≤35px）与邻泡（≥58px）；
    - 膨胀 text_size = 该行已归属 CC 并集 bbox 短边 ∩ 字号（manga-image-translator 同款），
      0.3× 核从 38~43px 回到 ~13px——密集竖排不再被膨胀糊成实心
      （09#1 grabCut 其实收缩到 0.54×，仍被旧核膨胀成 7.3 万实心块）；
    - grabCut 逐行小窗口（并集 bbox 外扩 0.1×text_size，manga-image-translator 同款）替代整
      region 大窗口：09#0/#5 的泛洪（refined 4.7×/7.5× 于种子）发生在
      「窗口混入邻泡 + 深底 FGD/BGD 色模重叠 → 整窗翻 FGD」；
    - 泛洪护栏：精修结果 > 2.5×归属种子 或 > 窗口一半 → 弃精修退种子。
      好案例 ≤1.22、泛洪 ≥4.69，阈值干净分开。manga-image-translator 的 DenseCRF 有 unary
      锚定跑不远（双核最大位移 ~23px），grabCut 没锚，必须有这条。
    与 manga-image-translator 的两处有意偏差：CC 面积门仍对 region（行级门会拒掉整行的漏框行
    CC，04#5 救援依赖这条）；距离 fallback 量到最近行而非 argmax 行（零重叠
    CC 的 argmax 无意义，manga-image-translator 全零时 argmax 落在第一行反而是缺陷）。
    """
    if img is None or ctd_seg is None:
        return None
    h, w = img.shape[:2]
    cmask = ((ctd_seg > 0.5).astype(np.uint8) * 255)
    lines = region.lines or [region]
    # 行框边界线切分：一个 CC 常跨多行（降部相连），按行切开才能逐行归属
    for r in lines:
        rx0, ry0, rx1, ry1 = r.rect
        cv2.rectangle(cmask, (rx0, ry0), (rx1 - 1, ry1 - 1), 0, 1)
    num, labels, stats, cents = cv2.connectedComponentsWithStats(cmask)
    rx0, ry0, rx1, ry1 = region.rect
    rarea = max(1, (rx1 - rx0) * (ry1 - ry0))
    line_rects = [r.rect for r in lines]
    line_fonts = [max(10, min(lx1 - lx0, ly1 - ly0)) for lx0, ly0, lx1, ly1 in line_rects]
    per_line: list[list[int]] = [[] for _ in lines]
    n_assign = 0
    for lab in range(1, num):
        area1 = stats[lab, cv2.CC_STAT_AREA]
        if area1 <= 9:
            continue
        if area1 >= rarea:
            continue                       # CC 比整个 region 还大：背景
        bx, by = stats[lab, cv2.CC_STAT_LEFT], stats[lab, cv2.CC_STAT_TOP]
        bw_, bh_ = stats[lab, cv2.CC_STAT_WIDTH], stats[lab, cv2.CC_STAT_HEIGHT]
        cx, cy = cents[lab]
        best_ratio, best_li = 0.0, 0
        nearest_dist, near_li = 1e9, 0
        for li, ((lx0, ly0, lx1, ly1), font) in enumerate(zip(line_rects, line_fonts)):
            ix = max(0, min(lx1, bx + bw_) - max(lx0, bx))
            iy = max(0, min(ly1, by + bh_) - max(ly0, by))
            larea = max(1, (lx1 - lx0) * (ly1 - ly0))
            ratio = ix * iy / max(1, min(area1, larea))
            if ratio > best_ratio:
                best_ratio, best_li = ratio, li
            dx = max(lx0 - cx, 0.0, cx - lx1)
            dy = max(ly0 - cy, 0.0, cy - ly1)
            d = float(np.hypot(dx, dy))
            if d < nearest_dist:
                nearest_dist, near_li = d, li
        unit = max(min(line_fonts[near_li], bw_, bh_), 10)
        # 距离门 = 一个字号（≈行框短边）。分隔度：04 真值页
        # 漏框行/白描边 CC 距最近行框 18~35px（IT'S FATE 第三行 18/21/19、
        # TO YOUR 行 19/20/21），09 邻泡白字 CC ≥58px——1.0× 把两边分开。
        # 0.5×（manga-image-translator 原版）曾把救援拒掉→残影；manga-image-translator 敢用 0.5 是因为它的底掩码
        # 本身就是全覆盖的 CTD textmask，complete_mask 只做精修，我们的救援
        # 职责（det 漏框行进掩码）更重。
        if best_ratio <= 0.01 and nearest_dist >= unit:
            continue                       # 距离门：漏框行（紧邻已检行）
                                           # 能归属，邻泡白字/远处背景 CC 仍被拒
        target = best_li if best_ratio > 0.01 else near_li
        per_line[target].append(lab)
        n_assign += 1
    if n_assign == 0:
        return None
    ctd_out = np.zeros_like(cmask)
    for li, labs in enumerate(per_line):
        if not labs:
            continue
        assigned = np.zeros_like(cmask)
        for l in labs:
            assigned[labels == l] = 255
        a_px = int((assigned > 0).sum())
        if a_px < 20:
            continue
        xs0 = min(stats[l, cv2.CC_STAT_LEFT] for l in labs)
        ys0 = min(stats[l, cv2.CC_STAT_TOP] for l in labs)
        xs1 = max(stats[l, cv2.CC_STAT_LEFT] + stats[l, cv2.CC_STAT_WIDTH] for l in labs)
        ys1 = max(stats[l, cv2.CC_STAT_TOP] + stats[l, cv2.CC_STAT_HEIGHT] for l in labs)
        font = line_fonts[li]
        text_size = max(10, min(xs1 - xs0, ys1 - ys0, font))
        # manga-image-translator：精修窗口 = 归属 CC 并集 bbox 外扩 0.1×text_size
        ex = max(2, int(round(text_size * 0.1)))
        X0, Y0 = max(0, xs0 - ex), max(0, ys0 - ex)
        X1, Y1 = min(w, xs1 + ex), min(h, ys1 + ex)
        win_area = max(1, (X1 - X0) * (Y1 - Y0))
        gc = np.full((Y1 - Y0, X1 - X0), cv2.GC_PR_BGD, np.uint8)
        gc[assigned[Y0:Y1, X0:X1] > 0] = cv2.GC_PR_FGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        roi = np.ascontiguousarray(img[Y0:Y1, X0:X1])
        cv2.grabCut(roi, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        refined = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        # 精修只许长大不许缩小：assigned 是 CTD 文字证据，grabCut 无权删字。
        # line1 assigned=1138 refined=0（整行被判背景）→ 描边没人
        # 管、肥字残影。归并种子后 grabCut 的角色只剩「往外加光晕/描边」。
        refined |= assigned[Y0:Y1, X0:X1]
        r_px = int((refined > 0).sum())
        # 泛洪护栏：grabCut 只许「精修」不许翻盘。阈值 4.0：18 号肥体美术字的
        # 合法精修到 2.2×（描边吸涨），泛洪 ≥4.69×——好/坏区间在
        # 2.2~4.69 之间，2.5 会误杀合法精修（18 号残影事故）。配合逐行小窗
        # （泛洪上界=行窗）+ bubble_mask 裁剪，4.0 仍能拦住 09 式整泡泛洪。
        if r_px > max(4.0 * a_px, 40) or r_px > 0.5 * win_area:
            refined = assigned[Y0:Y1, X0:X1]
        dsize = max(3, int(text_size * 0.3)) | 1
        refined = cv2.dilate(refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dsize, dsize)))
        ctd_out[Y0:Y1, X0:X1] |= refined
    if int((ctd_out > 0).sum()) < 40:
        return None
    return ctd_out


def _big_dark_components(gray: np.ndarray, min_area: int) -> np.ndarray:
    """返回"属于长线画"的像素掩码（深色连通块面积 >= min_area）。

    用途：擦字时保护旁白框边框、气泡描边、粗排线，同时不放过字形露在框外的碎笔画。
    """
    dark = (gray < 120).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    if n <= 1:
        return np.zeros(gray.shape, bool)
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return big[lab]




def _paper_color(roi: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float]:
    """估计 ROI 的"纸色"：取非掩码像素灰度的直方图众数，返回代表色与该亮度的占比。

    非掩码像素太少时不退回整个 ROI（那会把气泡外的头发算成纸色，导致灰底白字）：
    宁可取"未掩码区里最亮的一档"，因为纸色永远是 ROI 里偏亮的那部分。
    """
    sel = roi[m == 0]
    if sel.size < 60:
        sel = roi.reshape(-1, 3)
        gray_all = sel.mean(axis=1)
        hi = np.percentile(gray_all, 92)
        pick = sel[gray_all >= hi]
        sel = pick if len(pick) >= 20 else sel[np.argsort(gray_all)[-max(20, len(gray_all) // 10):]]
    gray = sel.reshape(-1, 3).mean(axis=1)
    hist, edges = np.histogram(gray, bins=32, range=(0, 256))
    peak = int(np.argmax(hist))
    mode = float((edges[peak] + edges[peak + 1]) / 2)
    share = float(hist[peak] / max(1, hist.sum()))
    near = sel[np.abs(gray - mode) < 14]
    color = np.median(near, axis=0) if len(near) >= 20 else np.array([mode] * 3, np.float32)
    return color.astype(np.float32), share


def _blend(base: np.ndarray, layer: np.ndarray, alpha: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """只合成窗口区域（原实现为每次调用都分配整页 float32 并对整页乘加）。

    15 号 2358×3330 页上 16 次调用，整页版本 self time 3.455s；窗口版本只处理
    layer 覆盖的 H×W，数学语义不变（窗口外 alpha=0 → base 原样）。
    """
    bh, bw = base.shape[:2]
    layer_x = layer_y = 0
    h = min(layer.shape[0], max(0, bh - y0))
    w = min(layer.shape[1], max(0, bw - x0))
    if h <= 0 or w <= 0:
        return base
    if alpha.shape[:2] == base.shape[:2] and layer.shape[:2] == base.shape[:2]:
        # 调用方实际传的是**整页 layer + 整页 alpha**（区域外 alpha=0，
        # x0/y0 恒为 0）。按 alpha 非零包围盒收敛到真实窗口：15 号 16 次
        # 调用每次都合成 785 万像素，而真正需要改的只是几万像素。
        mask2d = np.any(alpha > 0, axis=2) if alpha.ndim == 3 else (alpha > 0)
        ys, xs = np.nonzero(mask2d)
        if len(ys) == 0:
            return base
        layer_y, layer_x = int(ys.min()), int(xs.min())
        y0, x0 = layer_y, layer_x
        h = min(int(ys.max()) + 1, bh) - y0
        w = min(int(xs.max()) + 1, bw) - x0
        a = alpha[y0 : y0 + h, x0 : x0 + w]
    elif alpha.shape[:2] == base.shape[:2]:
        a = alpha[y0 : y0 + h, x0 : x0 + w]
    else:
        a = alpha[:h, :w]
    if a.ndim == 2:
        a = a[:, :, None]
    dst = base[y0 : y0 + h, x0 : x0 + w]
    mixed = (dst.astype(np.float32) * (1 - a)
             + layer[layer_y : layer_y + h, layer_x : layer_x + w].astype(np.float32) * a)
    base[y0 : y0 + h, x0 : x0 + w] = np.clip(mixed, 0, 255).astype(np.uint8)
    return base