"""七阶段管线。内核唯一的主流程，不含任何协议知识。"""
from __future__ import annotations

import logging
import os
import threading
import time

import cv2
import numpy as np

from .._util import env_flag, env_str
from ..config import Config
from ..layout.render import render_page
from ..models import signals
from ..models.inpaint import get_eraser, interior_stats
from ..models.onnx_ocr import get_ocr
from ..thresholds import (ART_AREA_MIN, ART_FS_RATIO, ART_LINE_RATIO,
                          ART_LINES_MIN, ART_WIDTH_CV_MIN,
                          CTD_COVER_RATIO, FIELD_COLON_ROWS, FIELD_LINE_ROWS,
                          LOW_CONF_PROB, MASK_OVERLAP_PX, MASK_OVERLAP_RATIO,
                          SAME_TEXT_RATIO)
from ..translators import get_translator, resolve_vision
from ..translators.fallback import FallbackTranslator
from .events import EventBus
from .ir import Page, Region
from .merge import (assign_bubbles, grow_box, in_balloon, is_sfx, label_bubbles,
                    merge_by_instance, merge_lines)
from .terms import TermStore
from .paragraph import split_translation, stitch_groups

log = logging.getLogger("imagesmith.pipeline")


def _rect_hit(a, b) -> bool:
    """两个矩形是否有面积交集（overlap 模式用它区分"可提前擦"与"相交区"）。"""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return ix > 0 and iy > 0


def _mask_info(mask):
    """掩码的 bool 包围盒与像素数，用于重叠判断的预筛。空掩码返回 None。"""
    x, y, w, h = cv2.boundingRect(mask)
    if w <= 0 or h <= 0:
        return None
    crop = mask[y:y + h, x:x + w] > 0
    return (x, y, x + w, y + h, crop, int(np.count_nonzero(crop)))


def _mask_intersects(a, b) -> int:
    """两个掩码的相交像素数：先比包围盒，只在交集窗口内求与，不扫整页。"""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix0 >= ix1 or iy0 >= iy1:
        return 0
    pa = a[4][iy0 - a[1]:iy1 - a[1], ix0 - a[0]:ix1 - a[0]]
    pb = b[4][iy0 - b[1]:iy1 - b[1], ix0 - b[0]:ix1 - b[0]]
    return int(np.count_nonzero(pa & pb))


def _restore_orig(cur, orig, eraser, regions, cfg, prob=None, ctd_seg=None, union=None, masks=None):
    """把"提前擦了但没译出来"的区恢复成原图像素。

    掩码重叠保护：只恢复 `own & ~(union & ~own)` —— 落在其它区掩码里的部分保持擦除
    状态（那是邻居的地盘，邻居会画自己的字）。early 区按定义互不相交，正常情况
    下这个集合就等于整块 mask。
    """
    others = (union > 0) if union is not None else None
    # 擦除时的 alpha = GaussianBlur(mask, sigma=erase_feather)，所以它改动的范围
    # 比 mask 大一圈（sigma=0.5 → 半径 2px）。恢复必须按同样的扩张范围做，
    # 否则会留下羽化晕。
    sigma = float(getattr(cfg, "erase_feather", 0.5) or 0.0)
    rad = max(1, int(round(3 * sigma)) + 1)
    k = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)
    for r in regions:
        pre = masks.get(id(r)) if masks else None
        m = pre[0] if pre is not None else eraser._region_mask(orig, r, cfg, prob, ctd_seg)[0]
        if m is None:
            continue
        own = cv2.dilate((m > 0).astype(np.uint8), k) > 0
        keep = own if others is None else (own & ~(others & ~own))
        cur[keep] = orig[keep]

import re

_WORDY = re.compile(r"[0-9A-Za-z\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")


_DUP_PUNCT = re.compile(r"([，,。.、；;！!？?…])\1+")
_AFTER_QUOTE = re.compile(r"([」』”’】》）)])\s*[。.，,]")


def _tidy(text: str) -> str:
    """收尾：机器翻译常见的重复标点（"。”。"）、引号后多余的句号。"""
    if not text:
        return ""
    s = _DUP_PUNCT.sub(r"\1", text.strip())
    s = _AFTER_QUOTE.sub(r"\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def is_meaningful(text: str, min_chars: int = 2) -> bool:
    """过滤掉只有标点/符号的"伪文本"（检测器常在网点上抠出 `..` `TO` `?` 之类）。"""
    t = (text or "").strip()
    if len(_WORDY.findall(t)) < min_chars:
        return False
    # 1~2 个纯 ASCII 字符不算文本（网点噪声的典型产物）
    if len(t) <= 2 and t.isascii():
        return False
    return True


def _is_interjection(r: Region) -> bool:
    """单字假名/汉字语气词（な、あ…）不是网点噪声：置信度高就放行。

    is_meaningful 要求至少 2 个字，但漫画里「な…」「あ」是正常台词；
    manga OCR 会把它们检出来，旧过滤会直接丢掉。
    """
    t = (r.source_text or "").strip()
    if not t:
        return False
    wordy = _WORDY.findall(t)
    if len(wordy) != 1:
        return False
    # ASCII 语气词（03 号深泡上的「EH」prob0.78）：原口径 isascii 直接拒绝，
    # 但有气泡承载 + 高置信度的单词不是网点噪声（'TO' 类噪声没有气泡框），
    # 放行进擦译流程。
    if t.isascii():
        return r.prob >= 0.75
    return r.prob >= 0.8


_LATIN_WORD = re.compile(r"[A-Za-z]")


def _mark_art_flags(img: np.ndarray, regions: list[Region]) -> None:
    """给"整格大字 / 封面艺术字"打两个免费标记，供 `is_art_text` 快速通道用。

    为什么需要：`is_art_text` 的纸色判据要求"笔画缝隙里是画"（paper_share < 0.5），
    压在**大片留白**上的艺术字会漏（笔画缝隙全是纸白），于是被当正文，
    翻成巨型中文盖住整格。

    两条判据（都不用算掩码，只读几何）：

    ① `fs_ratio` = 行高 / 本页行高中位数；正常台词 1.0–1.8×，
       艺术字/拟声/作者名/logo 显著更高。
    ② `block_art` = 面积 ≥10% 页面积 且 行数 ≥6 且 行宽离散 ≥0.6。
       全库只有 30 号整格（29.9% / 20 行 / 0.67）和 t4 封面块（45.3% / 14 行 / 1.22）
       满足；t3 韩文设定页行宽离散 0.49 被挡——它必须保持可翻译。

    ② 是必要的：t4 封面整页字号都大，本页行高中位数被抬到 ~100px，它那块只有 4.3×，
    单靠 ① 抓不到，封面又会变回整块中文。
    """
    hs = [l.height for r in regions for l in (r.lines or [r])]
    body = float(np.median(hs)) if hs else 1.0
    page_area = float(img.shape[0] * img.shape[1])
    for r in regions:
        ls = r.lines or [r]
        r.sig["fs_ratio"] = float(max((l.height for l in ls), default=0)) / max(body, 1.0)
        ws = [l.width for l in ls]
        mean_w = float(np.mean(ws)) if ws else 0.0
        wide_cv = float(np.std(ws)) / mean_w if mean_w > 0 else 0.0
        r.sig["block_art"] = bool(
            r.width * r.height >= ART_AREA_MIN * page_area
            and len(ls) >= ART_LINES_MIN
            and wide_cv >= ART_WIDTH_CV_MIN)


def is_art_text(img: np.ndarray, prob: np.ndarray | None, r: Region, cfg: Config) -> bool:
    """压图大字：封面标题这类艺术字压在插画上，擦了必然毁图 → 不擦不写。

    判据（三关都要过，宁可漏判也别把该翻译的字幕框误伤）：
    1. 文字行内部"非文字像素"不是纸（缝隙里是画，不是均匀的底）——按**行**统计再
       按像素数加权：多框条带（作者名一串白盒）行间的画面空隙不能算进去，
       否则整条被误判；
    2. 且缝隙色散大（连"均匀深色"都不算——黑底白字的竖排条是可平涂的）；
    3. 且块面够大（max 边 >= 180px）——小字交给拟声词/贴字形路径就够了。
    开关 erase_over_art=True 时直接返回 False（恢复照擦照译）。
    """
    if cfg.erase_over_art or prob is None:
        return False
    # ③ 气泡证据豁免：detector/判据认为这块有气泡承载体（或 Koharu 给了 mask），
    # 就不是压图字——35#18（半透明气泡内的「ありがとう」）此前因 detector 把
    # 气泡判成 class 2 + in_bubble=0 被这里吞掉，整段不擦不译。
    sig = getattr(r, "sig", None) or {}
    # 通道二：压在大片留白上的艺术字，纸色判据必漏。
    # 两条免费几何判据，见 `_mark_art_flags`。放在气泡证据豁免**之前**——t4 那块整格
    # 艺术字 detector 给了 det_cls=1（把封面大标题当成了气泡承载体），走豁免会被放行回翻译。
    if sig.get("block_art") or float(sig.get("fs_ratio") or 0.0) >= ART_FS_RATIO:
        return True
    if sig.get("has_mask") or sig.get("det_cls") in (0, 1):
        return False
    # 竖排、尺寸不超过正文尺度的文字不是压图艺术字。
    # 封面刊头 / 大标题是横排巨型块（maxedge 1147 / 1213），而深灰气泡台词、
    # 压图竖排台词是竖排中等块（maxedge 184–243）。方案 0 原本把它们一起判成
    # 「不擦不写」，一页 9 个区域漏译 4 个。这里只放行竖排中小块，横排艺术字不动。
    if r.direction == "v" and max(r.width, r.height) < 400:
        return False
    # 气泡内的对白不是压图艺术字：只因尺寸过大就被判据吞成 arttext，
    # 整段不擦不写。封面刊头/大标题的 in_bubble 是 0，不受这条影响。
    if r.in_bubble:
        return False
    if max(r.width, r.height) < 180:
        return False
    tot_bg = tot_paper = 0
    std_sum = 0.0
    for part in (r.lines or [r]):
        share, std, n, _col = interior_stats(img, prob, part.rect)
        tot_bg += n
        tot_paper += int(round(share * n))
        std_sum += std * n
    if tot_bg < 40:
        return False
    paper_share = tot_paper / tot_bg
    std_mean = std_sum / tot_bg
    return paper_share < 0.5 and std_mean > 30.0


def looks_garbage(text: str, prob: float) -> bool:
    """OCR 明显读废的结果（典型：手写小字被拆成「王 S a m a i e m 的图 像」）。

    判据：短文本里塞满单字母 token（正常台词不会这样），或置信度极低且没几个字。
    宁可保留原文，也不要把乱码翻译后画到画面上。
    """
    t = (text or "").strip()
    if not t:
        return True
    tokens = t.split()
    singles = [x for x in tokens if len(x) == 1 and _LATIN_WORD.fullmatch(x)]
    if len(tokens) >= 3 and len(singles) / len(tokens) > 0.4:
        return True
    if prob < 0.55 and len(t) <= 6:
        return True
    return False


def _field_list(r: Region, tight: bool) -> bool:
    """多行区是不是"键:值"字段表（角色设定页/表格），该按行拆开翻译。

    两个触发信号（任一满足；都在 tight 页才生效）：
    ① 含冒号的行 ≥ FIELD_COLON_ROWS——字段表的稳定构成（t3 设定页 20 行全带
       冒号；台词区通常没有冒号，连续句不受影响）；
    ② 行数 ≥ FIELD_LINE_ROWS——覆盖没冒号的表。
    没冒号且行数不足的表接不住 → 退化为现状（整区一段送翻，不比现在差）。
    """
    if not tight:
        return False
    lines = r.lines or [r]
    if len(lines) < 2:
        return False
    colons = sum(1 for l in lines
                 if ":" in (l.source_text or "") or "：" in (l.source_text or ""))
    return colons >= FIELD_COLON_ROWS or len(lines) >= FIELD_LINE_ROWS


def _area(rect) -> int:
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def _sanitize(regions: list[Region]) -> list[Region]:
    """两个后处理：

    1. 过滤：无意义的碎片（is_meaningful / _is_interjection）与读废的区。
    2. 找不到气泡 / 气泡比文字框还小时，直接用文字框外扩，避免字号爆炸冲出画面。

    删掉了原来的「气泡框去重」（同泡 IoU>0.8 且字符集重叠率 >0.6 → 丢掉文本
    较短的组）：它会误杀合法短行（没有自己的擦除掩码、也没有译文）。真正的
    重复由 `merge._dedupe_lines` 按"包含度 + 文本相似度"在行级拦。
    """
    kept: list[Region] = []
    for r in sorted(regions, key=lambda x: -len(x.source_text)):
        if not is_meaningful(r.source_text) and not _is_interjection(r):
            continue
        if looks_garbage(r.source_text, r.prob):
            r.kind = "unreadable"     # 读废了：保留原文，不擦不写
            continue
        b = r.bubble
        if b is None or _area(b) < _area(r.rect) * 1.05:
            x0, y0, x1, y1 = r.rect
            dx, dy = max(4, int((x1 - x0) * 0.08)), max(4, int((y1 - y0) * 0.08))
            r.bubble = (x0 - dx, y0 - dy, x1 + dx, y1 + dy)
            r.bubble_fill = 1.0
            b = r.bubble
        kept.append(r)
    return kept


class Pipeline:
    def __init__(self, cfg: Config | None = None, bus: EventBus | None = None):
        self.cfg = cfg or Config()
        self.bus = bus or EventBus()
        self._ocr = None
        self._translator = None
        self._eraser = None
        self._bubble = None
        # 流式术语表：LLM 翻译档的跨页一致性层（见 core/terms.py 的数据流）
        self.terms = TermStore()
        self._page_seq = 0

    # ------------------------------------------------------------------
    @property
    def ocr(self):
        if self._ocr is None:
            t = time.perf_counter()
            self._ocr = get_ocr(threads=self.cfg.threads, arena=self.cfg.ort_arena)
            log.info("ocr loaded in %.2fs", time.perf_counter() - t)
        return self._ocr

    @property
    def translator(self):
        if self._translator is None:
            # 兜底链：主源 + IMAGESMITH_TRANSLATOR_FALLBACK 里的源，前一个失败换下一个。
            # 兜底源一律按纯文本构造（视觉档只对主源生效，避免把整页图发给不认识它的源）。
            self._translator = self._build_translator()
        return self._translator

    def _build_translator(self):
        cfg = self.cfg
        main = get_translator(cfg.translator, cfg.translator_opts,
                              vision=resolve_vision(cfg))
        names = [n.strip() for n in (cfg.translator_fallback or "").split(",") if n.strip()]
        if not names:
            return main
        chain = [main]
        for name in names:
            try:
                chain.append(get_translator(name, cfg.translator_opts, vision=False))
            except Exception as exc:  # noqa: BLE001 - 配错一个源不该让整页失败
                log.warning("fallback translator %s unavailable: %s", name, exc)
        return FallbackTranslator(chain) if len(chain) > 1 else main

    @property
    def bubble(self):
        if self._bubble is None:
            from ..models.bubble import get_bubble_detector

            self._bubble = get_bubble_detector(self.cfg.threads, self.cfg.bubble_model or None)
        return self._bubble

    @property
    def eraser(self):
        if self._eraser is None:
            # 擦字模型是唯一会留下"大块"内存的：AOT 的激活峰值跟 ROI 面积挂钩（1600×1200 时
            # 单次能到 1.6GB），它的 arena 一旦缓存就把这块钉在进程里。OCR/气泡的激活很小，
            # 关掉它们的 arena 只是白白损失速度，所以只对擦字关闭。
            # 走进程级单例：模型加载 0.4–0.6s + 首次推理 warmup 约 1.3s，按页 new 一次
            # 就等于按页重复付。ONNX session.run 可重入。
            self._eraser = get_eraser(self.cfg.inpainter, threads=self.cfg.threads, arena=False)
        return self._eraser

    # ------------------------------------------------------------------
    def run(self, page: Page) -> Page:
        cfg = self.cfg
        timing: dict[str, float] = {}
        t_all = time.perf_counter()

        # 1 detection + 2 ocr
        lines, det_prob = self._detect_and_ocr(page, timing)
        self.bus.stage("textline_merge", 0.45)

        # 3 textline_merge（合并成气泡 + 找气泡范围）
        regions, ctd_seg, boxes = self._merge_textlines(page, lines, det_prob, timing)
        self.bus.stage("translating", 0.55)

        # 4 translating
        t = time.perf_counter()
        keep_original, doing, units, payload, n_arttext = self._select_translate(
            page, regions, ctd_seg, det_prob, boxes)
        # 视觉翻译器要用整页图：把 image 传给认识它的翻译器，纯文本实现直接忽略。
        # 术语表：全区行源文 → 模糊匹配命中条目注入（见 core/terms.py 的数据流）。
        # 只注命中的条目，不是整表——vision 档的 prompt 预算保护。
        self._page_seq += 1
        self.terms.tick(self._page_seq)
        all_texts = [l.source_text or "" for r in regions for l in (r.lines or [r])]
        term_hits = self.terms.match(all_texts)
        ctx = {"image": page.image, "terms": self.terms.injection(term_hits)}
        # —— 翻译 ∥ 擦除（`IMAGESMITH_OVERLAP=1）：翻译是等网络（GIL 已释放），擦除吃 CPU，
        # 两者可真并行。默认开启，IMAGESMITH_NO_OVERLAP=1 可关回串行。
        overlap = not env_flag("NO_OVERLAP")
        early: list[Region] = []
        late: list[Region] = []
        orig_before_erase = None
        early_union = None
        thr = box = None
        if overlap and doing:
            # 线程要**先**起来：掩码预计算是纯 CPU，放在线程之前会把翻译推迟，
            # 结果重叠收益被完全抵消，反而更慢。
            box = {}

            def _job():
                try:
                    box["tr"] = self.translator.translate(
                        payload, cfg.source_lang, cfg.target_lang, ctx)
                except Exception as exc:  # noqa: BLE001
                    log.warning("translator failed: %s", exc)
                    box["tr"] = ["" for _ in payload]

            thr = threading.Thread(target=_job, daemon=True)
            thr.start()
            # 用**掩码**而不是矩形判安全区：lama 生长会让掩码超出矩形，矩形不相交
            # 但掩码相交时，回填会把邻居已擦干净的地方还原出原文。
            pre: dict = {}
            for r in doing:
                m, st = self.eraser._region_mask(page.image, r, cfg, prob=det_prob,
                                                 ctd_seg=ctd_seg)
                if m is not None:
                    pre[id(r)] = (m, st)
            # 包围盒预筛 + 只在交集窗口求与：旧实现对每对区都做整页 `own & (om > 0)`
            # 求和，22 区的页面要 1.6s，而真正包围盒相交的只有几对。结果完全等价。
            infos = {k: _mask_info(v[0]) for k, v in pre.items()}
            boxs = [(k, info) for k, info in infos.items() if info is not None]
            for r in doing:
                rid = id(r)
                if rid not in pre:
                    late.append(r)
                    continue
                info = infos.get(rid)
                if info is None:
                    # 空掩码跟谁都交不上，交不出重叠 → early（与旧实现 inter=0 一致）
                    early.append(r)
                    continue
                limit = max(MASK_OVERLAP_PX, int(MASK_OVERLAP_RATIO * info[5]))
                hit = False
                for oid, oinfo in boxs:
                    if oid == rid:
                        continue
                    if _mask_intersects(info, oinfo) > limit:
                        hit = True
                        break
                (late if hit else early).append(r)
            if early:
                orig_before_erase = page.image.copy()
                t_e0 = time.perf_counter()
                page.image, early_union = self.eraser.erase(
                    page.image, early, cfg, prob=det_prob, ctd_seg=ctd_seg,
                    masks={k: v for k, v in pre.items() if k in {id(r) for r in early}})
                early_erase_sec = time.perf_counter() - t_e0
        if thr is not None:
            thr.join()
        if thr is not None and box is not None:
            translated = box.get("tr") or ["" for _ in payload]
        else:
            try:
                translated = self.translator.translate(
                    payload, cfg.source_lang, cfg.target_lang, ctx)
            except Exception as exc:  # noqa: BLE001 - 翻译失败降级为空，后续保留原文
                log.warning("translator failed: %s", exc)
                translated = ["" for _ in payload]
        if len(translated) < len(units):
            translated += ["" for _ in range(len(units) - len(translated))]

        n_translated = self._apply_translations(page, doing, units, translated, n_arttext, ctx)
        timing["translating"] = time.perf_counter() - t
        self.bus.stage("mask-generation", 0.70)

        # 5/6 mask + inpainting（协议里是两个阶段名，前端逐个高亮）
        self.bus.stage("inpainting", 0.78)
        t = time.perf_counter()
        to_erase = [r for r in regions if r.target_text.strip()]  # 译文已过滤
        if overlap and orig_before_erase is not None:
            # ① 提前擦过但最终没译出来的区：用它自己的掩码把原像素贴回去
            #    （early 与其他区矩形不相交，正常情况下 restore == 整块 mask）
            erased_early_ids = {id(r) for r in early}
            failed = [r for r in early if not (r.target_text or "").strip()]
            if failed:
                _restore_orig(page.image, orig_before_erase, self.eraser, failed,
                              cfg, prob=det_prob, ctd_seg=ctd_seg, union=early_union,
                              masks=pre)
            # ② 剩下的（相交区 + 译出来的相交区）照常擦
            rest = [r for r in to_erase if id(r) not in erased_early_ids]
            if rest:
                page.image, _ = self.eraser.erase(
                    page.image, rest, cfg, prob=det_prob, ctd_seg=ctd_seg,
                    masks={k: v for k, v in pre.items()
                           if k in {id(r) for r in rest}})
        else:
            page.image, _ = self.eraser.erase(page.image, to_erase, cfg, prob=det_prob,
                                              ctd_seg=ctd_seg)
        timing["inpainting"] = time.perf_counter() - t + locals().get("early_erase_sec", 0.0)
        self.bus.stage("rendering", 0.90)

        # 7 rendering
        t = time.perf_counter()
        page = render_page(page, cfg)
        timing["rendering"] = time.perf_counter() - t

        # 这一页的所有大缓冲（检测图、OCR 裁切、mask、擦字输出）到此都不再用；
        # 主动把堆还给系统，避免进程 RSS 停在历史峰值上不动。
        from .mem import trim as _trim_heap

        _trim_heap()

        timing["total"] = time.perf_counter() - t_all
        page.meta["timing"] = {k: round(v, 3) for k, v in timing.items()}
        page.meta["n_lines"] = len(lines)
        page.meta["n_regions"] = len(regions)
        self.bus.stage("rendering", 1.0, "done")
        return page

    def _detect_and_ocr(self, page: Page, timing: dict[str, float]) -> tuple[list, np.ndarray]:
        """① 检测 + ② 识别；顺带给每行打字号比例，供 merge 判断大字行。"""
        cfg = self.cfg
        self.bus.stage("detection", 0.05)
        t = time.perf_counter()
        quads, det_prob = self.ocr.detect_with_prob(page.image, cfg)
        timing["detection"] = time.perf_counter() - t
        self.bus.stage("ocr", 0.20)

        t = time.perf_counter()
        lines = self.ocr.recognize(page.image, quads, cfg, prob=det_prob)
        # 大字行（≥ART_LINE_RATIO×本页中位数）不与正文行合并；只在无气泡框的页生效
        if lines:
            body = float(np.median([ln.height for ln in lines])) or 1.0
            for ln in lines:
                ln.sig["line_ratio"] = ln.height / body
        timing["ocr"] = time.perf_counter() - t
        return lines, det_prob

    def _merge_textlines(self, page: Page, lines, det_prob: np.ndarray,
                         timing: dict[str, float]):
        """③ 文本行 → 区域：气泡检测、几何合并、版面信号、实例合并。

        返回 (regions, ctd_seg, boxes)。ctd_seg 留给翻译决策做覆盖率豁免；
        boxes 用来区分"真气泡框"和"白底连通域框"（后者不可信）。
        """
        cfg = self.cfg
        t = time.perf_counter()
        # 子项计时（textline_merge 阶段拆解，只增不改；textline_merge 仍是阶段总时）
        for k in ("bubble_det", "merge_geom", "ctd", "koharu",
                  "koharu_detect", "koharu_mask", "merge_post"):
            timing[k] = 0.0
        found = None
        boxes = None
        det_labels_kept = np.zeros(0, dtype=np.int64)
        t_b = time.perf_counter()
        if cfg.bubble_detector != "off":
            try:
                # detector 原始三类：0/1=有气泡承载体，2=压图字；保留框只喂分组
                boxes, det_labels_kept = self.bubble.detect_raw(page.image, cfg.bubble_threshold)
                if boxes:
                    found = assign_bubbles(lines, boxes, page.image)
            except Exception as exc:      # 缺模型/模型坏了都不该让整页失败
                if cfg.bubble_detector == "always":
                    raise
                log.warning("bubble detector unavailable (%s); falling back to white regions", exc)
        if found is None:
            found = label_bubbles(page.image, lines)
        timing["bubble_det"] = time.perf_counter() - t_b
        # 白底连通域只作渲染/擦除参考，不能当"合并许可"：它只说明这片是白的，
        # 不说明这几行是一段话——合并仍交给几何。
        labels = [f[2] for f in found] if boxes else [-1] * len(lines)
        t_g = time.perf_counter()
        regions = merge_lines(lines, cfg, labels=labels,
                              bubbles=[f[0] for f in found],
                              fills=[f[1] for f in found])
        if boxes:
            for r in regions:
                r.in_bubble = in_balloon(r.rect, boxes)
        regions = _sanitize(regions)
        timing["merge_geom"] = time.perf_counter() - t_g
        # 擦除前一次性算 region 级信号 + erase_mode（Koharu mask / m_std / det_cls /
        # textured），is_art_text 的气泡证据豁免要消费它。
        ctd_seg = None
        t_c = time.perf_counter()
        try:
            ctd_seg = signals.ctd_page_seg(page.image, backend=cfg.ctd_backend)
            timing["ctd"] = time.perf_counter() - t_c
            t_k = time.perf_counter()
            signals.assign(page.image, det_prob, regions, boxes or [], det_labels_kept,
                           ctd_seg=ctd_seg, timing=timing)
            timing["koharu"] = time.perf_counter() - t_k
            # 同一 Koharu 实例的 region 按几何确认后合并；译文按合并后的整段生成
            t_p = time.perf_counter()
            regions = merge_by_instance(regions, cfg)
            timing["merge_post"] = time.perf_counter() - t_p
        except Exception:
            log.exception("signals assign failed; erase_mode 退回默认 lama")
            timing["ctd"] = timing["ctd"] or (time.perf_counter() - t_c)
        t_a = time.perf_counter()
        _mark_art_flags(page.image, regions)
        timing["merge_post"] += time.perf_counter() - t_a
        page.regions = regions
        timing["textline_merge"] = time.perf_counter() - t
        return regions, ctd_seg, boxes

    def _select_translate(self, page: Page, regions: list[Region],
                          ctd_seg, det_prob: np.ndarray, boxes):
        """④ 决定哪些区翻译、怎么切翻译单元。

        拟声词/压图大字保持原文（不擦不译），其余进翻译；相切气泡按整句翻
        再切回。返回 (keep_original, doing, units, payload, n_arttext)。
        """
        cfg = self.cfg
        keep_original: list[Region] = []
        for r in regions:
            sig = getattr(r, "sig", None) or {}
            # Koharu 给了 mask = 有气泡承载体，即使 detector 漏了气泡也不是拟声词
            bubble_evidence = bool(sig.get("has_mask"))
            # 低置信（prob<0.75）且不在泡内（压图）→ 保持原文，优先级高于覆盖率
            if r.prob < 0.75 and not r.in_bubble:
                r.kind = "sfx"
                keep_original.append(r)
                continue
            # CTD 覆盖 ≥19% = 规整文字行，是 det/OCR 都认可的正文，不按拟声词处理
            if ctd_seg is not None:
                x0, y0, x1, y1 = [max(0, int(v)) for v in r.rect]
                x1, y1 = min(ctd_seg.shape[1], x1), min(ctd_seg.shape[0], y1)
                if (x1 > x0 and y1 > y0
                        and float((ctd_seg[y0:y1, x0:x1] > 0.5).mean()) >= 0.19
                        and not (r.sig.get("block_art")
                                 or float(r.sig.get("fs_ratio") or 0.0) >= ART_FS_RATIO)):
                    continue
            if is_sfx(r) and (not r.in_bubble or not cfg.translate_onomatopoeia) and not bubble_evidence:
                r.kind = "sfx"
                keep_original.append(r)
            elif is_art_text(page.image, det_prob, r, cfg):
                r.kind = "arttext"     # 压图大字：kind 保留 arttext，别盖成 sfx
                keep_original.append(r)
        n_arttext = sum(1 for r in keep_original if r.kind == "arttext")
        keep_ids = {id(r) for r in keep_original}
        doing = [r for r in regions if id(r) not in keep_ids]
        for r in keep_original:
            r.target_text = ""     # 保持原文：不擦、不译、不写
            r.erase_mode = "skip"
        # 区分"真气泡框"和"白底连通域框"：后者只是整格白底糊的一片，不能当并句证据
        for r in regions:
            r.sig["bubble_trusted"] = bool(boxes)
        # 相切气泡里的一句话：先按整句翻，再按比例切回各自气泡；排版仍逐气泡
        groups = stitch_groups(doing) if cfg.stitch_bubbles else [[r] for r in doing]
        # 字段行区按 OCR 行拆成独立 payload 项（行对齐按构造保证，不猜切口）；
        # 普通多行台词保持整句，多区并句组不拆
        tight = not boxes
        units: list[tuple[str, object]] = []
        for g in groups:
            if len(g) == 1 and _field_list(g[0], tight):
                for ln in (g[0].lines or [g[0]]):
                    units.append(("line", (g[0], ln)))
            else:
                units.append(("group", g))
        payload = [
            u[1][1].source_text if u[0] == "line"
            else ("".join(r.source_text for r in u[1]) if len(u[1]) > 1
                  else u[1][0].source_text)
            for u in units
        ]
        return keep_original, doing, units, payload, n_arttext
    def _apply_translations(self, page: Page, doing: list[Region], units: list, translated: list,
                            n_arttext: int, ctx: dict) -> int:
        """⑤ 把译文回写到 region：切回失败重译、空译文补译、相似度过滤。"""
        cfg = self.cfg
        line_parts: dict[int, tuple[Region, list[str]]] = {}
        for (kind, obj), tr in zip(units, translated):
            tr = (tr or "").strip()
            if kind == "line":
                reg, _line = obj
                ent = line_parts.setdefault(id(reg), (reg, []))
                ent[1].append(tr)
                continue
            g = obj
            if len(g) == 1:
                # 译文只有标点 / 为空 → 视为没翻译出来，保留原图，不擦不写
                g[0].target_text = tr if is_meaningful(tr, 1) else ""
                continue
            if tr:
                for r, piece in zip(g, split_translation(tr, [x.source_text for x in g])):
                    r.target_text = piece if is_meaningful(piece, 1) else ""
            # 整句没译出来（百度把多行吃掉），或**切回时某块分到空片段** → 逐区重译。
            # 切回是按原文长度比例猜的：真译比原文短、或切口落在半句中间时，某一块
            # 会得到空串/纯标点，被 is_meaningful 拒掉。没有这一步的话，"猜错切口"
            # 就等于"整块漏翻"，而且只表现为那块保留原文，看不出是切分的问题。
            # （manga-image-translator 不需要这一步：它一个区一条文本，从不切回。）
            if any(not (r.target_text or "").strip() for r in g):
                singles = self.translator.translate(
                    [r.source_text for r in g], cfg.source_lang, cfg.target_lang, ctx
                )
                singles = list(singles) + [""] * (len(g) - len(singles))
                for r, piece in zip(g, singles):
                    r.target_text = piece.strip() if is_meaningful(piece or "", 1) else ""
        # 字段行区回写：每行译文按原行序拼回（行译文用「，」分隔——渲染层按宽度
        # 重排，不识别 \n；逗号既标出字段边界又是合法的 CJK 断行点）。
        # 同时把 (行框, 行译文) 交给 sig.field_rows——L2 渲染据此逐行画回原行
        # 位置（同一触发信号的两处消费，见 render._render_field_rows）。
        for r, parts in line_parts.values():
            lines = r.lines or [r]
            good = [(l, p) for l, p in zip(lines, parts) if is_meaningful(p, 1)]
            txt = _tidy("，".join(p for _, p in good))
            r.target_text = txt if is_meaningful(txt, 1) else ""
            if r.target_text and len(good) * 2 >= len(lines):
                r.sig["field_rows"] = [((int(l.rect[0]), int(l.rect[1]),
                                         int(l.rect[2]), int(l.rect[3])),
                                        _tidy(p)) for l, p in good]
        # 单条瞬时失败：批量返回行数不符时会退到逐行重发，而 `CloudTranslator._single`
        # 对单条失败直接返回空、不重试（`cloud.py:115-123`）——表现就是
        # "整页译出 13/14，某一块静默保留原文"，日志里看不出任何异常。
        # 只在**本页确实译出了东西**时补一次：翻译器整体不可用（余额/鉴权）时
        # 全部为空，`len(blanks) < len(doing)` 不成立，不会逐区打请求。
        blanks = [r for r in doing if not (r.target_text or "").strip()]
        if blanks and len(blanks) < len(doing):
            for r, piece in zip(blanks, self.translator.translate(
                    [r.source_text for r in blanks], cfg.source_lang, cfg.target_lang, ctx)):
                if piece and is_meaningful(piece, 1):
                    r.target_text = piece.strip()
        for r in doing:
            r.target_text = _tidy(r.target_text)
        # 译文与原文高度相似（≥SAME_TEXT_RATIO）→ 翻了等于没翻，还把手写体/
        # 艺术字换成正文体 → 保留原文。清空 target_text 后自然不擦不写。
        import difflib
        for r in doing:
            tr = (r.target_text or "").strip()
            src_t = (r.source_text or "").strip()
            if not tr or not src_t or len(tr) < 2:
                continue
            if difflib.SequenceMatcher(None, src_t, tr).ratio() >= 0.9:
                r.target_text = ""
        # 引擎连不上时整页会"成功但输出原图"（失败保留原文）。留一个显式记号，
        # 否则「没译出来」和「翻译器根本没连上」在日志/抓包里长得一模一样。
        # 术语收割：LLM 档响应里的 TERMS| 对 → 术语表（供后续页注入/人工查阅）
        drain = getattr(self._translator, "drain_terms", None)
        if drain:
            self.terms.harvest(drain(), self._page_seq)
        n_translated = sum(1 for r in doing if r.target_text.strip())
        page.meta["n_translated"] = n_translated
        page.meta["n_arttext"] = n_arttext
        if doing and not n_translated:
            page.meta["translation_failed"] = True
            log.warning("no translation produced for %d regions (translator=%s); "
                        "keeping original", len(doing),
                        getattr(self.translator, "name", type(self.translator).__name__))
        return n_translated
