"""把 manga-image-translator / 其他客户端的配置 JSON 翻译成 ImageSmith 的 Config。

原则：**宽容解析**——认识的字段就映射，不认识的一律忽略并告警，
绝不因为某个枚举值不认识就返回 4xx/5xx。这正是 hgmzhn/manga-translator-ui
接不了 ComicRead 的原因。

键名映射**不再手写**：imagesmith/params.py 的声明表是唯一真相，这里只负责
"按 paths 顺序取值 → 按类型转换 → 汇总被忽略的键"。以前 compat 手写一份、
config.py 再手写一份，两处都会漂（历史事故：box_threshold 映射到不存在的
字段，整轮阈值对比白跑）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import fields
from typing import Any

from ..config import Config
from ..params import BY_KEY, PARAMS, PATH_TO_KEY
from ..translators import registry
from ..translators.base import UnknownTranslator

log = logging.getLogger("imagesmith.compat")


def _get_path(d: Any, path: str):
    """按 "a.b.c" 取值；任一层不是 dict 或缺失就返回 None。"""
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
        if cur is None:
            return None
    return cur


# 客户端会发、我们"有意不生效"的键：必须显式登记理由，并写进 /debug/meta。
# 教训：box_threshold 曾被映射到一个不存在的字段，一整轮阈值对比全跑在同一组
# 参数上，客户端却以为设置生效了。宁可多列一张表，也不要静默。
_IGNORED = {
    "kernel_size": "manga-image-translator 的掩码膨胀核；我们用 mask_dilation 并按其自身尺度封顶",
    "detector.detector": "只有 ppocr-v6 一个检测器，任何名字都映射到它",
    "ocr": "只有 ppocr-v6 一个识别器，任何名字都用它",
    "ocr.ocr": "只有 ppocr-v6 一个识别器，任何名字都用它",
    "upscaler": "未实现（不做超分）",
    "colorizer": "未实现（不做上色）",
    "force_simplified_chinese": "未实现；目标语言走 translator.target_lang",
    "verbose": "未实现；日志级别由服务端控制",
}

# 视觉三态：这三个键不是声明表里的可调参数（它随模型能力走），但要单独认。
# 注意：别的键都是"不认识就忽略"，vision 必须区分"没发"和"发 false"。
_VISION_PATHS = ("vision", "use_vision", "translator.vision", "translator.use_vision")

# "客户端发了、我们认"的全部键名（由声明表生成）
_SUPPORTED = set(PATH_TO_KEY) | set(_VISION_PATHS)


def normalize_lang(value: Any) -> str | None:
    """目标语言枚举归一（CHS/zh/… → zh）；不认识返回 None 并告警，绝不静默改成中文。"""
    got = _mapping_for("target_lang", value)
    return got


def _mapping_for(key: str, value: Any) -> Any | None:
    for p in PARAMS:
        if p.key == key:
            return p.coerce(value)
    return None


def _flatten(d: Any, prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.append((key, v))
            out.extend(_flatten(v, key + "."))
        else:
            out.append((key, v))
    return out


def _as_dict(raw: str | dict | None) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            got = json.loads(raw) if raw.strip() else {}
        except Exception:
            log.warning("config is not valid JSON; using defaults")
            return {}
        return got if isinstance(got, dict) else {}
    return {}


def _describe(raw: dict) -> list[dict[str, str]]:
    """"客户端发了、我们没用"的键 + 原因，写进调试元数据供自查。"""
    seen: list[dict[str, str]] = []
    keys = [k for k, _ in _flatten(raw)]
    for key, _ in _flatten(raw):
        if key in _SUPPORTED:
            continue
        if key in _IGNORED:
            seen.append({"key": key, "reason": _IGNORED[key]})
        elif not any(k.startswith(key + ".") for k in keys):
            seen.append({"key": key, "reason": "未实现的键，已忽略"})
    return seen


def describe_ignored(raw: str | dict | None) -> list[dict[str, str]]:
    """兼容旧调用：只返回被忽略的键。"""
    return _describe(_as_dict(raw))


def requested_translator(raw: str | dict | None) -> str | None:
    """客户端显式点名的翻译器（别名/大小写归一）。

    与其它参数的"不认识就忽略"不同：翻译器错了会静默输出原图，用户以为翻译成功。
    所以这里不宽容——不认识就抛 UnknownTranslator，由 HTTP 层返回 400。
    """
    data = _as_dict(raw)
    for path in BY_KEY["translator"].paths:
        value = _get_path(data, path)
        # "translator" 这一层在 manga-image-translator 里既可能是字符串也可能是对象 {"translator": ...}
        if value is None or isinstance(value, (dict, list)):
            continue
        canon = registry.canonical(value)
        if canon is None:
            raise UnknownTranslator(str(value))
        return canon
    return None


def _mapping(raw: dict) -> dict:
    """原始 config → Config.merged() 能吃的覆盖项（只含我们能用的字段）。"""
    out: dict = {}
    for p in PARAMS:
        for path in p.paths:
            value = _get_path(raw, path)
            if value is None:
                continue
            got = p.coerce(value)
            if got is not None:
                out[p.key] = got
                break

    # 视觉：发 true/false 就照办，没发就保持 None（跟着 VISION_MODEL 配置走）
    for path in _VISION_PATHS:
        value = _get_path(raw, path)
        if value is None:
            continue
        if isinstance(value, bool):
            out["vision"] = value
        elif isinstance(value, (int, float)):
            out["vision"] = bool(value)
        elif isinstance(value, str) and value.strip():
            out["vision"] = value.strip().lower() in ("1", "true", "yes", "on")
        break

    # 防呆：声明表里的字段名必须真的存在于 Config，否则客户端设置就"看起来生效、其实没有"。
    names = {f.name for f in fields(Config)}
    for k in list(out):
        if k not in names:
            log.warning("config mapping produced unknown field %r; dropped", k)
            out.pop(k)
    return out


def parse_config(raw: str | dict | None) -> tuple[dict, list[dict[str, str]]]:
    """一次解析：覆盖项 + 被忽略的键。app 用这个，别再来第二遍。"""
    data = _as_dict(raw)
    ignored = _describe(data)
    if ignored:
        log.info("config keys received but not used: %s",
                 "; ".join(f"{i['key']} = {i['reason']}" for i in ignored))
    return _mapping(data), ignored


def from_mmt_config(raw: str | dict | None) -> dict:
    """返回可以直接喂给 Config.from_dict 的覆盖项（只含我们能用的字段）。"""
    return parse_config(raw)[0]


