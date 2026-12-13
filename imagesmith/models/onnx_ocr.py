"""PP-OCRv6 检测 + 识别（ONNX，纯 CPU）。

要点（都是实测踩出来的，别改）：
- det 输入 mean=[0.485,0.456,0.406] / std=[0.229,0.224,0.225]，最长边缩放到 detection_limit
- rec 输入高固定 48、宽动态，归一化 (x/255-0.5)/0.5
- 字典 = ["blank"] + metadata["character"].split("\n") + [" "]；manga rec 没有 metadata，
  改读同目录 ppocrv6_dict.txt（19053 行 + blank + space，必须与输出类数对齐）
- **竖排**：把框旋转 90° 再识别；日文多数逆时针胜出，但个别框顺时针
  置信度更高（实测 4/5 页各 1 框），韩文路由必须沿用胜出的旋转方向
- **韩文**：ocr 目录有 ko_rec.onnx + ko_dict.txt 时可选启用；JP rec 读韩文
  是汉字乱码，KO rec 读日/英文不产出谚文，按"KO 有谚文证据 + JP 无假名"路由。
  **页面级先验**（`ocr_lang_prior=auto`）：先用 3 个大框探出本页语种，其余框
  只跑那一个识别器；读数可疑（无假名无汉字又非纯拉丁）才补跑另一个。
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..config import Config
from ..core.ir import Region
from .tile import should_tile, spans

log = logging.getLogger("imagesmith.ocr")

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# 页面级语种先验：用几个框探测，其余框只跑一个识别器（见 ocr_lang_prior）
_PROBE_QUADS = 3      # 探测用几个框（按面积取最大，字多才有判别力）
_PROBE_AGREE = 2      # 至少几个框给出同样的裁决才认这个先验

_KANA = re.compile(r"[\u3040-\u30ff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff]")
_HANZI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _content_chars(text: str) -> list[str]:
    """只数"实字"：标点/空白/符号不参与语种比例（`쾅!` 和 `쾅` 该一样判）。"""
    return [c for c in text if c.isalnum()]


def _ascii_only(text: str) -> bool:
    chars = _content_chars(text)
    return bool(chars) and all(c.isascii() for c in chars)


def _ko_evidence(text: str, main_text: str = "") -> bool:
    """这段像不像韩文。

    原判据是 `n_hangul >= 2`，会漏掉单字拟声（`컥`/`쾅`）——韩漫里这类恰恰常见。
    改成比例判据，但单字情形要额外挡一道：主模型读出**纯拉丁**（如 `EH`）说明那
    本来就是英文，KO 把 `EH` 读成 `태` 属于噪声（03 号实测踩到）。
    """
    chars = _content_chars(text)
    if not chars:
        return False
    n = sum(1 for c in chars if _HANGUL.match(c))
    if n == 0:
        return False
    if n >= 2:
        return n / len(chars) >= 0.25
    return len(chars) == 1 and not _ascii_only(main_text)


def _jp_evidence(text: str) -> bool:
    """假名是日文的强证据（主模型字典里有 180 个假名、0 个谚文）。"""
    return bool(_KANA.search(text))


def _suspect_main(text: str) -> bool:
    """主模型的读数不像它能读的语言 → 可能其实是韩文，值得补跑一次 KO。

    只做"零成本"判断：有假名=日文、有汉字=日/中、纯拉丁=英文，都不追。
    真正可疑的是"既没假名也没汉字、又不是纯拉丁"的乱码输出——韩文行喂给主模型
    就是这种形态（它字典里根本没有谚文）。
    """
    if not text:
        return True
    if _KANA.search(text) or _HANZI.search(text):
        return False
    chars = _content_chars(text)
    if not chars:
        return False
    return sum(1 for c in chars if c.isascii()) / len(chars) < 0.6



def default_model_dir() -> Path:
    env = os.environ.get("IMAGESMITH_MODELS")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        cand = base / "assets" / ".ocr_models_manga"
        if cand.is_dir():
            return cand
    return Path("models")


def _sess(path: Path, threads: int, arena: bool = True,
          prefer: str | None = None) -> ort.InferenceSession:
    from .backend import make_session

    return make_session(path, threads=threads, arena=arena, prefer=prefer)


class PPOcr:
    def __init__(self, det_path: Path, rec_path: Path, threads: int = 0, arena: bool = True):
        # det 输入尺寸随页变化（动态形状），OV 每遇新形状都要重新编译，
        # 实测反而从 0.96s 涨到 1.47s → 留 ORT；rec 同理（收益仅 2% 且要 metadata）。
        self.det = _sess(det_path, threads, arena, prefer="ort")
        self.rec = _sess(rec_path, threads, arena, prefer="ort")
        self._det_in = self.det.get_inputs()[0].name
        self._rec_in = self.rec.get_inputs()[0].name
        meta = self.rec.get_modelmeta().custom_metadata_map
        if "character" in meta:
            chars = meta["character"].split("\n")
        else:
            # PP-OCRv6_manga 的 rec 没带 character 元数据，字典在模型同目录。
            cand = det_path.parent / "ppocrv6_dict.txt"
            if not cand.is_file():
                raise FileNotFoundError(f"{det_path.parent} 缺少 ppocrv6_dict.txt（rec 无 character 元数据）")
            chars = [ln.rstrip("\r") for ln in cand.read_text(encoding="utf-8").split("\n") if ln]
        self.dict: list[str] = ["blank"] + chars + [" "]
        # 可选韩文 rec：ocr 目录同时有 ko_rec.onnx + ko_dict.txt 才启用。
        # 韩文模型 = korean_PP-OCRv5_mobile_rec（Jamo 输出需 NFC 组合）。
        self.ko: ort.InferenceSession | None = None
        self.ko_dict: list[str] = []
        self._ko_in = ""
        self._load_korean(det_path.parent, threads, arena)

    def _load_korean(self, model_dir: Path, threads: int, arena: bool) -> None:
        """加载可选的韩文 rec；任何异常都只回退 JP，不影响主线。"""
        ko_path = model_dir / "ko_rec.onnx"
        ko_dict_path = model_dir / "ko_dict.txt"
        if not ko_path.is_file() and not ko_dict_path.is_file():
            return
        if not ko_path.is_file() or not ko_dict_path.is_file():
            log.warning("korean rec incomplete in %s (need ko_rec.onnx + ko_dict.txt); JP-only", model_dir)
            return
        try:
            sess = _sess(ko_path, threads, arena)
            chars = [ln.rstrip("\r") for ln in ko_dict_path.read_text(encoding="utf-8").split("\n") if ln]
            chars_dict = ["blank"] + chars + [" "]
            n_out = int(sess.get_outputs()[0].shape[-1])
            if n_out != len(chars_dict):
                raise ValueError(f"ko_dict has {len(chars_dict)} classes, model outputs {n_out}")
            self.ko = sess
            self._ko_in = sess.get_inputs()[0].name
            self.ko_dict = chars_dict
            log.info("korean rec loaded: %s (%d classes)", ko_path.name, len(chars_dict))
        except Exception:
            log.exception("failed to load korean rec, JP-only fallback")
            self.ko = None
            self.ko_dict = []
            self._ko_in = ""

    # ------------------------------------------------------------------
    def detect(self, img: np.ndarray, cfg: Config) -> list[np.ndarray]:
        return self.detect_with_prob(img, cfg)[0]

    def detect_with_prob(self, img: np.ndarray, cfg: Config) -> tuple[list[np.ndarray], np.ndarray]:
        """同 detect，但把文字概率图（原图分辨率，float32 0..1）一起返回。

        概率图是"贴字形掩码"的原料：矩形掩码在艺术字/压图文字上会把大块
        画面圈进来（封面实测 72 万像素的合并掩码），概率图能贴着笔画走。

        卷轴页（长宽比 ≥ SCROLL_ASPECT 且超过 detection_limit）走纵向分块：
        整页缩到 2048 后字只剩几个像素，检测**静默漏掉九成台词**
        （1204×17392 实测整页 7 行 vs 分块 40+ 行）。规则见 `models/tile.py`。
        """
        limit = max(64, int(cfg.detection_limit))
        h, w = img.shape[:2]
        if not should_tile(h, w, limit):
            return self._detect_once(img, cfg)
        prob_full = np.zeros((h, w), np.float32)
        boxes: list[np.ndarray] = []
        for y0, y1 in spans(h, w, limit):
            q, p = self._detect_once(img[y0:y1], cfg)
            prob_full[y0:y1] = np.maximum(prob_full[y0:y1], p)
            for qq in q:
                qq = qq.copy()
                qq[:, 1] += y0
                boxes.append(qq)          # 不丢任何框：跨块的框交给整页 merge 自愈
        return boxes, np.clip(prob_full, 0.0, 1.0)

    def _detect_once(self, img: np.ndarray, cfg: Config) -> tuple[list[np.ndarray], np.ndarray]:
        """单页（或卷轴的一块）检测：缩放 → 推理 → 轮廓 → 扩框 → 概率图。"""
        limit = max(64, int(cfg.detection_limit))
        h, w = img.shape[:2]
        ratio = min(1.0, limit / max(h, w))
        nh = max(32, int(round(h * ratio / 32) * 32))
        nw = max(32, int(round(w * ratio / 32) * 32))
        resized = cv2.resize(img, (nw, nh)) if (nh, nw) != (h, w) else img

        x = resized.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = np.transpose(x, (2, 0, 1))[None]
        pred = self.det.run(None, {self._det_in: x})[0]

        prob = pred[0, 0]
        seg = (prob > float(cfg.detect_threshold)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(seg, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = w / nw, h / nh
        boxes: list[np.ndarray] = []
        for c in contours:
            if len(c) < 4:
                continue
            (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
            if min(bw, bh) < float(cfg.min_box_size):
                continue
            pts = cv2.boxPoints(((cx, cy), (bw, bh), ang)).astype(np.int32)
            m = np.zeros((nh, nw), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            score = float((prob * m).sum() / max(m.sum(), 1))
            if score < float(cfg.box_threshold):
                continue
            d = bw * bh * float(cfg.unclip_ratio) / max(2 * (bw + bh), 1e-6)
            pts = cv2.boxPoints(((cx, cy), (bw + 2 * d, bh + 2 * d), ang))
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            quad = order_pts(pts.astype(np.float32))
            xs, ys = quad[:, 0], quad[:, 1]
            if (xs.max() - xs.min()) > w * 0.95 and (ys.max() - ys.min()) > h * 0.95:
                continue  # 整页误检
            boxes.append(quad)
        prob_full = prob if (nh, nw) == (h, w) else cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return boxes, np.clip(prob_full, 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------
    @staticmethod
    def _best_of(crop: np.ndarray, read) -> tuple[str, int | None, str, float]:
        """一个裁片的方向候选：横排 + （竖长时）顺/逆 90° 各一次，取置信最高。

        rotation=None 表示不旋转；不能把 0 当"不旋转"——cv2.ROTATE_90_CLOCKWISE
        本身就是 0。`read` 是取字函数（`_rec` / `_rec_ko`），便于测试替换。
        """
        h, w = crop.shape[:2]
        best: tuple[str, int | None, str, float] = ("h", None, *read(crop))
        if h > w * 1.2:
            for direction, rot in (("v", cv2.ROTATE_90_COUNTERCLOCKWISE),
                                   ("v", cv2.ROTATE_90_CLOCKWISE)):
                cand = (direction, rot, *read(cv2.rotate(crop, rot)))
                if cand[3] > best[3]:
                    best = cand
        return best

    def _cands_main(self, crop: np.ndarray) -> tuple[str, int | None, str, float]:
        return self._best_of(crop, self._rec)

    def _cands_ko(self, crop: np.ndarray) -> tuple[str, int | None, str, float]:
        return self._best_of(crop, self._rec_ko)

    def _ko_at(self, crop: np.ndarray, rotation: int | None) -> tuple[str, float]:
        """按主模型胜出的旋转方向读韩文（方向必须一致，否则倒字）。"""
        return self._rec_ko(crop if rotation is None else cv2.rotate(crop, rotation))

    @staticmethod
    def _choose(main: tuple[str, int | None, str, float],
                ko: tuple[str, float] | None, min_conf: float,
                ) -> tuple[tuple[str, int | None, str, float], str]:
        """日/韩两个读数都在手时选一个。返回 (候选, "main"|"ko")。

        判据仍是"KO 有谚文证据 + 主模型没有日文证据"，只是谚文证据从
        `>=2 个谚文` 改成比例判据（见 `_ko_evidence`）。
        """
        if ko is None:
            return main, "main"
        ko_text, ko_conf = ko
        if (ko_conf >= min_conf and _ko_evidence(ko_text, main[2]) and not _jp_evidence(main[2])):
            return (main[0], main[1], ko_text, ko_conf), "ko"
        return main, "main"

    def _page_prior(self, items: list[tuple[np.ndarray, np.ndarray]], cfg: Config,
                    min_conf: float) -> str | None:
        """探出本页用哪个识别器。拿不准就返回 None（整页退回每框双跑的现状）。

        取面积最大的几个框——字多的框判别力强，避免拿单个拟声字去定全页语种。

        投票只看**韩文证据**，不看 `_choose` 的裁决：韩文行喂给主模型会吐出假名
        乱码（真实韩漫实测 `제 얼굴에...` → `212ト ス をインイ`），`_choose` 里的
        "有假名就留主模型"会把整页判成日文。而 36 页日文实测没有任何一页的探测框
        里有 ≥2 个出现韩文证据，所以这个更宽的判据在日文侧是安全的。
        """
        if str(getattr(cfg, "ocr_lang_prior", "auto") or "auto").lower() == "off":
            return None
        if self.ko is None or len(items) <= _PROBE_QUADS:
            return None
        order = sorted(range(len(items)),
                       key=lambda i: -int(items[i][1].shape[0] * items[i][1].shape[1]))
        votes = 0
        for i in order[:_PROBE_QUADS]:
            crop = items[i][1]
            main = self._cands_main(crop)
            ko_text, ko_conf = self._ko_at(crop, main[1])
            if ko_conf >= min_conf and _ko_evidence(ko_text, main[2]):
                votes += 1
        return "ko" if votes >= _PROBE_AGREE else "main"

    def recognize(self, img: np.ndarray, quads: list[np.ndarray], cfg: Config,
                  prob: np.ndarray | None = None) -> list[Region]:
        items: list[tuple[np.ndarray, np.ndarray]] = []
        for quad in quads:
            crop = crop_quad(img, quad)
            if crop is not None:
                items.append((quad, crop))
        min_conf = float(cfg.ocr_min_conf)
        prior = self._page_prior(items, cfg, min_conf)
        if prior is not None:
            log.debug("ocr lang prior: %s (%d quads)", prior, len(items))

        out: list[Region] = []
        for quad, crop in items:
            used_main = True
            if prior == "ko" and self.ko is not None:
                kcand = self._cands_ko(crop)
                # 单谚文要拿主模型读数交叉验证，其余直接采信（省掉主模型那几次推理）
                single = len(_content_chars(kcand[2])) == 1
                if not single and kcand[3] >= min_conf and _ko_evidence(kcand[2]):
                    cand, used_main = kcand, False
                else:
                    # 这个框没读到谚文（可能是英文 SFX）或缺证据 → 补跑主模型
                    main = self._cands_main(crop)
                    cand, who = self._choose(main, (kcand[2], kcand[3]), min_conf)
                    used_main = who == "main"
            else:
                main = self._cands_main(crop)
                if self.ko is None:
                    cand = main
                elif prior == "main" and not _suspect_main(main[2]) and main[3] >= min_conf:
                    cand = main          # 有日文/英文证据，不必再跑韩文
                else:
                    # 先验是日文但读数可疑（或整页没定出先验）→ 按原有逻辑双跑
                    cand, who = self._choose(main, self._ko_at(crop, main[1]), min_conf)
                    used_main = who == "main"
            direction, _rotation, text, conf = cand
            text = text.strip()
            if not text or conf < min_conf:
                continue
            # 单字复核：det 对斜排小字常给旋转菱形框，轴对齐 bbox 重裁重读。
            # 只在已通过 ocr_min_conf 的结果上做，救不回来"根本没检出"的框。
            # 且只对主模型的结果做——复核用的是主模型，韩文单字会被读成乱码。
            if used_main and len(text) == 1 and conf < 0.95:
                fixed = self._reread_single(img, quad, text, conf)
                if fixed is not None:
                    direction, text, conf = fixed
            region = Region(quad=quad, direction=direction, source_text=text, prob=float(conf))
            if prob is not None:
                region.fg_color, region.bg_color = self._sample_colors(img, quad, prob)
            out.append(region)
        return out

    def _sample_colors(self, img: np.ndarray, quad: np.ndarray, prob: np.ndarray | None = None,
                       ) -> tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]:
        """采样原文字/背景色（BGR）——按颜色距离，不依赖 det 概率图。

        概率图对低对比彩色字（浅粉字白底、浅色艺术字）根本无响应（封面实测
        prob<0.2），基于它的"字芯"采样必然失败。改用模型无关的分离：
        背景 = 行框内缩 2px 的边环中位色；文字 = 与背景色距离 >60 的像素，
        取距离最远的 30% 再中位（躲开反锯齿稀释）。亮度差 <30 强制黑/白兜底。
        """
        ih, iw = img.shape[:2]
        xs, ys = quad[:, 0], quad[:, 1]
        x0, y0 = max(0, int(np.floor(xs.min()))), max(0, int(np.floor(ys.min())))
        x1, y1 = min(iw, int(np.ceil(xs.max()))), min(ih, int(np.ceil(ys.max())))
        if x1 - x0 < 6 or y1 - y0 < 6:
            return None, None
        si = img[y0:y1, x0:x1]
        h, w = si.shape[:2]
        ring = np.zeros((h, w), np.uint8)
        cv2.rectangle(ring, (1, 1), (w - 2, h - 2), 255, 2)
        if int(ring.sum()) == 0:
            return None, None
        bg = np.median(si[ring > 0], axis=0).astype(np.int16)
        d = np.abs(si.astype(np.int16) - bg).sum(axis=2)
        text = d > 60
        frac = float(text.mean())
        fg = None
        if 0.01 <= frac <= 0.90:
            tp = si[text].astype(np.float32)
            # 两簇法：`文字` 与 `描边/反锯齿` 本来就是两个颜色簇，取**离底色更远**的那簇。
            # 旧法「取最远 30% 再中位」会被白描边带偏：04 号「IT'S」、15/17 号黑字白边
            # 都被采成 (255,255,255)，于是译文被染白（用户 2026-11-16 在 17 号指出）。
            # 白描边的面积常大于细笔画，30% 分位里白色占多数，中位就落到白上。
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, lab, cen = cv2.kmeans(tp, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            d0 = float(np.abs(cen[0] - bg).sum())
            d1 = float(np.abs(cen[1] - bg).sum())
            far_idx = 0 if d0 > d1 else 1
            sel = tp[lab.ravel() == far_idx]
            fg = np.median(sel if len(sel) >= 6 else tp, axis=0)
        if fg is None:
            return None, None
        fg = tuple(int(c) for c in fg)
        bgt = tuple(int(c) for c in bg)
        lum = lambda c: 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]  # noqa: E731
        # 无彩暗色归位：细笔画的黑墨字采样出来永远是深灰（AA 混灰，中位数
        # 到不了纯黑，p4 实测 fg=(59,64,68)），但印刷原稿的墨就是黑的——
        # 无彩（通道散布≤20）且够暗（lum<80）就归位纯黑。真灰字 lum 更高不受影响。
        if max(fg) - min(fg) <= 20 and 0 < lum(fg) < 80:
            fg = (0, 0, 0)
        if abs(lum(fg) - lum(bgt)) < 30:
            fg = (0, 0, 0) if lum(bgt) >= 127 else (255, 255, 255)
        return fg, bgt

    def _reread_single(
        self, img: np.ndarray, quad: np.ndarray, orig_text: str, orig_conf: float
    ) -> tuple[str, str, float] | None:
        ih, iw = img.shape[:2]
        xs, ys = quad[:, 0], quad[:, 1]
        bx0 = max(0, int(np.floor(xs.min())))
        by0 = max(0, int(np.floor(ys.min())))
        bx1 = min(iw, int(np.ceil(xs.max())))
        by1 = min(ih, int(np.ceil(ys.max())))
        votes: list[tuple[str, str, float]] = []
        for inset in (2, 1):
            x0, y0, x1, y1 = bx0 + inset, by0 + inset, bx1 - inset, by1 - inset
            if y1 - y0 < 6 or x1 - x0 < 6:
                continue
            c = img[y0:y1, x0:x1]
            big = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cands: list[tuple[str, str, float]] = [("h", *self._rec(big))]
            hh, ww = big.shape[:2]
            if hh > ww * 1.2:
                cands.append(("v", *self._rec(cv2.rotate(big, cv2.ROTATE_90_COUNTERCLOCKWISE))))
                cands.append(("v", *self._rec(cv2.rotate(big, cv2.ROTATE_90_CLOCKWISE))))
            cands.sort(key=lambda t: -t[2])
            d, t, p = cands[0]
            t = t.strip()
            if t:
                votes.append((d, t, p))
        if len(votes) < 2:
            return None
        texts = {v[1] for v in votes}
        if len(texts) != 1:
            return None
        best = max(votes, key=lambda v: v[2])
        if best[1] == orig_text or best[2] < orig_conf - 0.05:
            return None
        return best

    def _rec(self, crop: np.ndarray, maxw: int = 640) -> tuple[str, float]:
        return self._rec_model(self.rec, self._rec_in, self.dict, crop, maxw, nfc=False)

    def _rec_ko(self, crop: np.ndarray, maxw: int = 640) -> tuple[str, float]:
        if self.ko is None:
            return "", 0.0
        text, conf = self._rec_model(self.ko, self._ko_in, self.ko_dict, crop, maxw, nfc=True)
        return self._normalize_ko(text), conf

    @staticmethod
    def _normalize_ko(text: str) -> str:
        # KO 字典缺真实标点条目，模型把 ?/!/:/, 等读成 '''（实测 가요'?'、
        # 담배':'던힐、소주'2'병반）。只还原被单引号夹住的标点，避免误伤
        # 正常单字引用；连续引号收敛成一个。
        text = re.sub(r"'([?!:;,.…])'", r"\1", text)
        return re.sub(r"'{2,}", "'", text)

    @staticmethod
    def _rec_model(
        sess: ort.InferenceSession, in_name: str, chars_dict: list[str],
        crop: np.ndarray, maxw: int = 640, nfc: bool = False,
    ) -> tuple[str, float]:
        h, w = crop.shape[:2]
        if h < 4 or w < 4:
            return "", 0.0
        nh = 48
        nw = max(4, min(maxw, int(round(w * nh / h))))
        if nw < 8:
            # 极端长宽比（竖排条不旋转直接横读）：48px 高归一化后宽度不足 8px，
            # CNN 下采样会塌成 0 宽（{1,0} 崩溃）。这一候选注定读不出，直接放弃，
            # 让竖排旋转候选（宽边变高）来读它。边缘重扫的细条实测会踩到。
            return "", 0.0
        r = cv2.resize(crop, (nw, nh)).astype(np.float32) / 255.0
        x = np.transpose((r - 0.5) / 0.5, (2, 0, 1))[None]
        out = sess.run(None, {in_name: x})[0][0]
        idx = out.argmax(1)
        prob = out.max(1)
        chars: list[str] = []
        confs: list[float] = []
        prev = 0
        for i, p in zip(idx, prob):
            if i != 0 and i != prev:
                chars.append(chars_dict[i] if i < len(chars_dict) else "")
                confs.append(float(p))
            prev = i
        text = "".join(chars)
        if nfc:  # 韩文模型按 Jamo 组成字母输出，组合成音节
            text = unicodedata.normalize("NFC", text)
        return text, (sum(confs) / len(confs) if confs else 0.0)


def order_pts(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32
    )


def crop_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    p = order_pts(quad)
    w = int(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3])))
    h = int(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2])))
    if w < 3 or h < 3:
        return None
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(p, dst)
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


_cache: dict[str, PPOcr] = {}


def get_ocr(model_dir: Path | None = None, threads: int = 0, arena: bool = True) -> PPOcr:
    d = Path(model_dir) if model_dir else default_model_dir()
    key = str(d.resolve())
    if key not in _cache:
        det = d / "PP-OCRv6_det_small.onnx"
        rec = d / "PP-OCRv6_rec_small.onnx"
        if not det.is_file() or not rec.is_file():
            raise FileNotFoundError(f"OCR models not found in {d} (need PP-OCRv6_det_small.onnx / PP-OCRv6_rec_small.onnx)")
        _cache[key] = PPOcr(det, rec, threads, arena)
    return _cache[key]