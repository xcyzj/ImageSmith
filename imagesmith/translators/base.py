"""翻译器接口与工厂：一次调用翻译一批文本，顺序必须与输入一一对应。"""
from __future__ import annotations

import logging
from typing import Protocol

from . import registry

log = logging.getLogger("imagesmith.translate")


class UnknownTranslator(ValueError):
    """配置里写了一个不认识的翻译器。

    以前这里静默降级成 passthrough，用户选了 sakura/openai 会"成功"但输出原图，
    是最难查的故障；现在由调用方把它翻成 400（请求里发的）或启动期报错（配置里写的）。
    """

    def __init__(self, key: str):
        self.key = key
        super().__init__(
            f"unsupported translator: {key}; supported: {', '.join(registry.ids())}")


class UnsupportedVision(ValueError):
    """请求要发图，但这个厂商没配视觉模型（或这个翻译器根本不支持图片）。

    不猜、不静默降级：HTTP 层把它翻成 400 unsupported_vision，用户立刻知道
    IMAGESMITH_<ID>_VISION_MODEL 没配，而不是拿到一张"成功但只有文本"的图。
    """

    def __init__(self, key: str, env: str = ""):
        self.key = key
        name = env or f"IMAGESMITH_{key.upper()}_VISION_MODEL"
        super().__init__(
            f"vision not configured for translator: {key}; "
            f"set {name} to a multimodal model id")


class Translator(Protocol):
    name: str

    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        ...


class Passthrough:
    name = "none"

    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        return ["" for _ in texts]


def resolve_vision(cfg) -> bool:
    """这一页要不要把图片发给模型。

    * cfg.vision is True  → 必须有视觉模型，否则 UnsupportedVision（→ 400）
    * cfg.vision is False → 永远纯文本
    * cfg.vision is None  → 看选的是哪一档：
      "deepseek" 纯文本、"deepseek-vision" 强制看图。默认不再"配了模型就
      自动发图"——那会让两条档位变得一模一样，用户也就没法选纯文本。
    """
    spec = registry.spec(cfg.translator)
    if spec is None:
        raise UnknownTranslator(str(cfg.translator))
    has = bool(registry.vision_model(spec)) and spec.kind == "openai"
    env = spec.vision_env[0] if spec.vision_env else ""
    if spec.vision_only and not has:
        raise UnsupportedVision(spec.id, env)
    if cfg.vision is True:
        if not has:
            raise UnsupportedVision(spec.id, env)
        return True
    if cfg.vision is False:
        return False
    return spec.vision_only


def get_translator(key: str | None, opts: dict | None = None,
                   vision: bool = False) -> Translator:
    """按登记表造翻译器；不认识就抛 UnknownTranslator，绝不再静默降级。"""
    spec = registry.spec(key)
    if spec is None:
        raise UnknownTranslator(str(key))
    opts = opts or {}
    if vision and (spec.kind != "openai" or not registry.vision_model(spec)):
        raise UnsupportedVision(
            spec.id, spec.vision_env[0] if spec.vision_env else "")
    if spec.kind == "baidu":
        from .baidu import BaiduTranslator

        return BaiduTranslator(**opts)
    if spec.kind == "openai":
        from . import openai as _openai

        return _openai.build(spec, opts, vision=vision)
    if spec.kind in ("aliyun", "deepl", "youdao", "caiyun", "microsoft", "papago"):
        from . import cloud

        return cloud.build(spec, opts)
    return Passthrough()
