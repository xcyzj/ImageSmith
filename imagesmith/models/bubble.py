"""气泡检测：RT-DETR-v2 (ogkalu comic-text-and-bubble-detector, int8 ONNX)。

为什么要一个模型：光靠"白色连通域"判气泡，在嵌套气泡、相切气泡、网点背景上
都会判歪（连通域顺着网点缝隙连到版面留白）。11MB 的检测器一次前向在 CPU 上
只有几十毫秒，比后面任何一步都便宜。

类别：0 = bubble（空白气泡框）、1 = text_bubble（带文字的气泡）、2 = text_free
（没有气泡的旁白/拟声词）。我们只用 0/1 作为排版容器。
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .tile import should_tile, spans

log = logging.getLogger("imagesmith.bubble")

_INPUT = 640
_CLASS_KEEP = {0, 1}


def default_bubble_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parent.parent.parent, here.parent.parent):
        d = base / "assets" / ".bubble_models"
        if d.is_dir():
            return d
    return Path("assets/.bubble_models")


class BubbleDetector:
    def __init__(self, model_path: str | None = None, threads: int = 4, arena: bool = False):
        import onnxruntime as ort

        from .ortenv import session_options

        path = Path(model_path) if model_path else default_bubble_dir() / "detector.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"bubble model not found: {path}")
        so = session_options(threads=threads, arena=arena)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()
        self.out_names = [o.name for o in self.sess.get_outputs()]
        log.info("bubble detector loaded: %s", path)

    def detect(self, img: np.ndarray, threshold: float = 0.3) -> list[tuple[int, int, int, int]]:
        boxes, _ = self.detect_raw(img, threshold)
        return boxes

    def detect_raw(self, img: np.ndarray, threshold: float = 0.3,
                   ) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        """返回 (保留框, 全部原始类别)。保留框 = 生产一直用的 0/1 两类（排版容器）；
        原始类别给 ③ 的擦除决策用（class 2 = 压图字，此前每页都算出来却被丢弃）。

        卷轴页（长宽比 ≥3 且超高）纵向分块：整页压缩 17 倍时**气泡外框全丢**，
        只剩贴着字的紧框（1204×17392 顶部气泡实测），下游 `in_balloon` 会失去
        气球边界。分块规则见 `models/tile.py`。
        """
        h, w = img.shape[:2]
        if not should_tile(h, w, _INPUT):
            return self._detect_core(img, threshold)
        items: list[tuple[tuple[int, int, int, int], int]] = []
        for y0, y1 in spans(h, w, _INPUT):
            res, labs = self._detect_core(img[y0:y1], threshold)
            for (x0, a, x1, b), lab in zip(res, labs):
                items.append(((x0, a + y0, x1, b + y0), int(lab)))
        return ([it[0] for it in items],
                np.array([it[1] for it in items], dtype=np.int64))

    def _detect_core(self, img: np.ndarray, threshold: float = 0.3,
                     ) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        """单页（或卷轴的一块）气泡检测。"""
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (_INPUT, _INPUT), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
        feed = {}
        for i in self.inp:
            name = i.name
            if i.type == "tensor(int64)":
                feed[name] = np.array([[w, h]], dtype=np.int64)
            else:
                feed[name] = x
        outs = dict(zip(self.out_names, self.sess.run(None, feed)))
        labels = outs.get("labels")
        boxes = outs.get("boxes")
        scores = outs.get("scores")
        if boxes is None:
            log.warning("unexpected bubble model outputs: %s", list(outs))
            return [], np.zeros(0, dtype=np.int64)
        boxes = np.asarray(boxes).reshape(-1, 4)
        scores = np.asarray(scores).reshape(-1)
        labels = np.asarray(labels).reshape(-1) if labels is not None else np.zeros(len(boxes), dtype=np.int64)
        keep = scores >= float(threshold)
        if labels.size == len(boxes):
            keep &= np.isin(labels, list(_CLASS_KEEP))
        res: list[tuple[int, int, int, int]] = []
        for b in boxes[keep]:
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w - 1, x1), min(h - 1, y1)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                res.append((x0, y0, x1, y1))
        # labels 必须跟 res 一一对应：res 已被 keep 过滤（低分/class2 被丢），
        # 直接返回全长 labels 会让下游 zip(det_boxes, det_labels) 错位——
        # det_cls 决定路由规则2、Koharu 定向救援与 is_art_text 豁免。
        return res, labels[keep]


_CACHE: dict[str, BubbleDetector] = {}


def get_bubble_detector(threads: int = 4, model_path: str | None = None, arena: bool = False) -> BubbleDetector:
    key = f"{model_path or ''}|{threads}"
    det = _CACHE.get(key)
    if det is None:
        det = BubbleDetector(model_path=model_path, threads=threads, arena=arena)
        _CACHE[key] = det
    return det