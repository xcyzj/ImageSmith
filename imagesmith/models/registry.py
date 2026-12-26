"""模型注册表：key -> 实现，且**永不因为 key 不认识而报错**。

上游 manga-image-translator 的 OCR 有 32px / 48px / 48px_ctc / mocr 四个 key，我们首期只有一个
ppocr-v6；其余 key 全部别名映射过来，未知 key 降级到默认并告警。
"""
from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger("imagesmith.models")

_OCR: dict[str, str] = {
    "ppocr-v6": "ppocr-v6",
    "ppocr_v6": "ppocr-v6",
    "default": "ppocr-v6",
    # 上游别名：只留名字，不留权重
    "48px": "ppocr-v6",
    "32px": "ppocr-v6",
    "48px_ctc": "ppocr-v6",
    "mocr": "ppocr-v6",
}

_INPAINT: dict[str, str] = {
    "auto": "auto",
    "flat": "flat",
    "lama": "lama",
    "lama_large": "lama",
    "lama_mpe": "lama",
    "aot": "lama",  # AOT 模型已移除，旧配置映射到模型档
    "default": "auto",
    "sd": "auto",
    "none": "none",
    "original": "none",
}


def resolve_ocr(key: str | None) -> str:
    k = (key or "default").strip().lower()
    if k not in _OCR:
        log.warning("unknown ocr key %r, falling back to ppocr-v6", key)
        return "ppocr-v6"
    return _OCR[k]


def resolve_inpainter(key: str | None) -> str:
    k = (key or "auto").strip().lower()
    if k not in _INPAINT:
        log.warning("unknown inpainter key %r, falling back to auto", key)
        return "auto"
    return _INPAINT[k]


def register(table: dict[str, str], *names: str, target: str) -> None:
    for n in names:
        table[n.strip().lower()] = target
