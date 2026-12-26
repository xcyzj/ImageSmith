"""参数声明表：可调参数的类型、范围、枚举、manga-image-translator 键名与中文标签。

**这张表是唯一真相**：兼容层（compat.py）的键名映射、GET /v1/capabilities、
网页控件都由它生成。以前同一套参数在三个地方各写一遍（Config 默认值、
compat 的手写映射、index.html 的 option 列表），任何一处改动都会漂移——
网页把 box_threshold 写死 0.6 就是活例子：服务端改默认，页面不跟随，
而且每次都把页面值下发，等于永远覆盖服务端默认。

约定：
* 这里**不写默认值**。默认值的真相是 Config 的 dataclass 字段，
  capabilities 直接从运行中的 Config 读，所以服务端改默认，页面自动跟随。
* paths 的第一项是我们自己的字段名（配置文件/网页用），其余是 manga-image-translator
  等客户端的键名。顺序即优先级：先匹配到的胜出。
* 未知枚举值返回 None（保留服务端默认并告警），绝不静默改成别的语言。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .translators import registry as translator_registry

log = logging.getLogger("imagesmith.params")

# 输入上限（同时用于 capabilities，让页面不用再抄一份 32MB）
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 50_000_000

SCHEMA_VERSION = 1


def _to_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


_LANG = {
    "chs": "zh", "zh": "zh", "zh-cn": "zh", "zh-hans": "zh",
    "cht": "zh-TW", "zh-tw": "zh-TW", "zh-hk": "zh-TW", "zh-hant": "zh-TW",
    "eng": "en", "en": "en",
    "jpn": "ja", "ja": "ja",
    "kor": "ko", "ko": "ko",
}
_INPAINTER = {
    "auto": "auto", "default": "auto", "sd": "auto",
    "flat": "flat",
    "lama": "lama", "lama_large": "lama", "lama_mpe": "lama",
    "aot": "lama",  # AOT 模型已移除，旧配置映射到模型档
    "none": "none", "original": "none",
}
# 翻译器枚举由登记表生成（id + 别名），新增一个引擎只改 registry.py
_TRANSLATOR = translator_registry.aliases()
_DIRECTION = {"auto": "auto", "horizontal": "horizontal", "vertical": "vertical"}
_BUBBLE = {"auto": "auto", "always": "always", "on": "always", "true": "always",
           "off": "off", "false": "off", "none": "off"}


@dataclass(frozen=True)
class Param:
    key: str                                   # Config 字段名
    label: str                                 # 中文标签（页面直接显示）
    kind: str                                  # int / float / bool / enum
    group: str
    paths: tuple[str, ...] = ()                # 第一项=自己的键名；其余=manga-image-translator 别名
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[tuple[str, str], ...] = ()  # (值, 中文标签)
    aliases: dict[str, str] = field(default_factory=dict)
    hint: str = ""
    unit: str = ""
    # 以下三项在 PARAMS 定义之后由 _EN / _CHOICES_EN / _BASIC 统一注入，
    # 免得同一段说明在中文/英文两处各写一遍。
    label_en: str = ""
    hint_en: str = ""
    choices_en: dict[str, str] = field(default_factory=dict)
    basic: bool = False

    def coerce(self, raw: Any) -> Any | None:
        """按声明类型转换；越界夹紧、未知枚举丢弃（返回 None 保留默认）。"""
        if raw is None:
            return None
        if self.kind == "bool":
            return _to_bool(raw)
        if self.kind in ("int", "float"):
            if isinstance(raw, bool):
                return None
            try:
                num = float(raw)
            except (TypeError, ValueError):
                return None
            if num != num or num in (float("inf"), float("-inf")):   # NaN / inf
                return None
            if self.kind == "int":
                num = int(round(num))
            if self.min is not None and num < self.min:
                log.info("%s=%r below min %s; clamped", self.key, raw, self.min)
                num = self.min
            if self.max is not None and num > self.max:
                log.info("%s=%r above max %s; clamped", self.key, raw, self.max)
                num = self.max
            return int(num) if self.kind == "int" else float(num)
        # string：自由文本（如逗号分隔的兜底翻译源列表）
        if self.kind == "string":
            text = str(raw).strip()
            return text or None
        # enum
        text = str(raw).strip()
        if not text:
            return None
        low = text.lower()
        val = self.aliases.get(low)
        if val is None:
            for value, _ in self.choices:
                if low == value.lower():
                    val = value
                    break
        if val is None:
            log.warning("%s: unknown value %r; keeping server default", self.key, raw)
            return None
        return val

    def to_json(self, default: Any) -> dict:
        out: dict[str, Any] = {
            "key": self.key,
            "label": self.label,
            "label_en": self.label_en,
            "kind": self.kind,
            "default": default,
            "mmt": list(self.paths[1:]),
            "hint": self.hint,
            "hint_en": self.hint_en,
            "basic": self.basic,
        }
        if self.unit:
            out["unit"] = self.unit
        if self.kind in ("int", "float"):
            out["min"] = self.min
            out["max"] = self.max
            out["step"] = self.step
        if self.choices:
            out["choices"] = [
                {"value": v, "label": lab, "label_en": self.choices_en.get(v, lab)}
                for v, lab in self.choices
            ]
        return out


GROUPS: tuple[tuple[str, str, str], ...] = (
    ("interface", "翻译", "Translation"),
    ("detection", "检测与识别", "Detection & OCR"),
    ("erase", "擦字", "Erasing"),
    ("bubble", "气泡与拟声词", "Bubbles & SFX"),
    ("render", "排版", "Typesetting"),
    ("advanced", "性能与其他", "Performance & misc"),
)

_LANGS = (("zh", "简体中文"), ("zh-TW", "繁體中文"), ("en", "English"),
          ("ja", "日本語"), ("ko", "한국어"))

PARAMS: tuple[Param, ...] = (
    # --- 翻译 ---
    Param("translator", "翻译器", "enum", "interface",
          paths=("translator", "translator.translator"),
          choices=translator_registry.choice_pairs(),
          aliases=_TRANSLATOR,
          hint="none 不调用翻译接口；输出图只擦字不写译文（用于抓包/对比原文）"),
    Param("translator_fallback", "兜底翻译源", "string", "interface",
          paths=("translator_fallback",),
          hint="逗号分隔的翻译器列表；主源失败（异常/整批全空）按顺序换下一个"),
    Param("target_lang", "目标语言", "enum", "interface",
          paths=("target_lang", "to", "translator.target_lang"),
          choices=_LANGS, aliases=_LANG),
    # --- 检测 ---
    Param("detection_limit", "检测边长", "int", "detection",
          paths=("detection_limit", "detector.detection_size", "detection_size"),
          min=512, max=2048, step=64, unit="px",
          hint="检测前把最长边缩到这个上限。1024 更快但小字/斜排容易切不全，2048 最准"),
    Param("box_threshold", "框阈值", "float", "detection",
          paths=("box_threshold", "detector.box_threshold"),
          min=0.0, max=1.0, step=0.05,
          hint="文字框置信度阈值；调高筛掉误检，调低保住淡字"),
    Param("unclip_ratio", "外扩比例", "float", "detection",
          paths=("unclip_ratio", "detector.unclip_ratio"),
          min=1.0, max=4.0, step=0.1,
          hint="检测框外扩多少，太小会切掉笔画，太大把邻行吞进来"),
    Param("detect_threshold", "检测阈值", "float", "detection",
          paths=("detect_threshold", "detector.text_threshold"),
          min=0.0, max=1.0, step=0.05,
          hint="像素级文本概率阈值（manga-image-translator: detector.text_threshold）"),
    Param("ocr_min_conf", "OCR 置信度", "float", "detection",
          paths=("ocr_min_conf",), min=0.0, max=1.0, step=0.05,
          hint="低于该置信度的识别结果丢弃"),
    Param("ocr_lang_prior", "OCR 语种先验", "enum", "detection",
          paths=("ocr_lang_prior",),
          choices=(("auto", "页级探测"), ("off", "每框双跑")),
          hint="auto 先用 3 个大框探出本页语种，其余框只跑一个识别器；off 回到每框都跑日/韩两遍"),
    # --- 擦字 ---
    Param("inpainter", "擦字方式", "enum", "erase",
          paths=("inpainter", "inpainter.inpainter"),
          choices=(("auto", "自动"), ("flat", "平涂"),
                   ("lama", "LGLaMa"), ("none", "跳过擦字")),
          aliases=_INPAINTER,
          hint="auto 按底色自动选平涂/模型（LGLaMa）；flat 快且不会把字猜回来；none 只排版不擦字"),
    Param("inpaint_max_edge", "擦字边长", "int", "erase",
          paths=("inpaint_max_edge", "inpainter.inpainting_size", "inpainting_size"),
          min=256, max=2048, step=64, unit="px",
          hint="擦除 ROI 的最长边上限；越小越省内存（512 约 270MB，不设上限约 1.7GB）"),
    Param("mask_dilation", "掩码膨胀", "int", "erase",
          paths=("mask_dilation", "mask_dilation_offset"),
          min=0, max=40, step=1, unit="px",
          hint="掩码向外扩的像素；按行框短边 18% 封顶"),
    Param("inpaint_padding", "行框外扩", "int", "erase",
          paths=("inpaint_padding",), min=0, max=40, step=1, unit="px",
          hint="擦除范围先按行框外扩这个比例（百分比）"),
    Param("ink_protect_min_area", "线画保护", "int", "erase",
          paths=("ink_protect_min_area",), min=0, max=20000, step=50, unit="px²",
          hint="框外深色连通块超过该面积视为线画不擦；小于它当字形碎笔画照擦"),
    Param("erase_feather", "羽化", "float", "erase",
          paths=("erase_feather",), min=0.0, max=4.0, step=0.1,
          hint="擦除边缘高斯 sigma；0 为硬边，2 以上会让描边发虚"),
    # --- 气泡 ---
    Param("bubble_detector", "气泡检测", "enum", "bubble",
          paths=("bubble_detector",),
          choices=(("auto", "自动"), ("always", "强制模型"), ("off", "关闭")),
          aliases=_BUBBLE,
          hint="auto 有模型用模型、没有退回白色连通域；off 只用连通域"),
    Param("bubble_threshold", "气泡阈值", "float", "bubble",
          paths=("bubble_threshold",), min=0.0, max=1.0, step=0.05),
    Param("translate_onomatopoeia", "翻译拟声词", "bool", "bubble",
          paths=("translate_onomatopoeia", "translate_sfx"),
          hint="关闭时气泡外拟声词保持原文、不擦不写（平涂会盖掉背景线画）"),
    Param("erase_over_art", "擦除压图大字", "bool", "bubble",
          paths=("erase_over_art",),
          hint="关闭时封面标题这类压在插画上的艺术字保持原文（擦了必然毁图）；打开恢复照擦照译"),
    Param("stitch_bubbles", "拼接气泡", "bool", "bubble",
          paths=("stitch_bubbles",),
          hint="相切气泡里的同一句话拼起来翻译，再按比例切回各自气泡"),
    # --- 排版 ---
    Param("direction", "文字方向", "enum", "render",
          paths=("direction", "render_direction", "render.direction"),
          choices=(("auto", "自动"), ("horizontal", "横排"), ("vertical", "竖排")),
          aliases=_DIRECTION),
    Param("font_size_readable", "可读字号", "int", "render",
          paths=("font_size_readable",), min=4, max=60, step=1, unit="px",
          hint="字号下限；宁可轻微出框也不压到看不清"),
    Param("line_spacing", "行距", "float", "render",
          paths=("line_spacing",), min=1.0, max=2.5, step=0.02),
    Param("ort_arena", "ORT arena", "bool", "advanced",
          paths=("ort_arena",),
          hint="缓存中间张量换速度；峰值内存会留在进程里"),
    Param("threads", "线程数", "int", "advanced",
          paths=("threads",), min=0, max=32, step=1,
          hint="0 = 按 CPU 核数自动"),
    Param("signals", "版面信号模型", "bool", "advanced",
          paths=("signals",),
          hint="CTD/Koharu 两路信号：决定透明泡/压图字的擦除方式并做实例合并；关闭会快很多但质量下降"),
    Param("ctd_backend", "CTD 后端", "enum", "advanced",
          paths=("ctd_backend",),
          choices=(("auto", "自动"), ("ov", "OpenVINO"), ("opencv", "OpenCV"),
                   ("ort", "ONNX Runtime"), ("off", "关闭")),
          hint="CTD 推理后端；auto 依次试 OpenVINO/OpenCV/ORT。i3 上 OV 0.88s、OpenCV 6.5s、ORT 17.9s；off 仅用于消融 A/B"),
)
# ---------------------------------------------------------------------------
# 英文标签（页面语言可切换）与"默认页显示哪几项"
# ---------------------------------------------------------------------------
# 中文标签留在上面每个 Param 里（它同时是服务端日志/文档的口径），英文标签
# 集中在这里：同一段说明不写两遍，漏一条测试就会失败（见 tests/test_params.py）。
_EN: dict[str, tuple[str, str]] = {
    "translator": ("Translator",
                   "none skips the translation API: text is erased but nothing is written back "
                   "(useful for raw output and A/B comparison)"),
    "translator_fallback": ("Fallback translators",
                            "Comma-separated list; when the primary fails (error or all-empty "
                            "batch) the next one is tried in order"),
    "target_lang": ("Target language",
                    "Language of the rendered text; the source language is detected per line"),
    "detection_limit": ("Detection size",
                        "Longest edge is scaled to this cap before detection. 1024 is faster but "
                        "small or rotated text gets clipped; 2048 is the most accurate"),
    "box_threshold": ("Box threshold",
                      "Confidence threshold for text boxes; raise it to drop false positives, "
                      "lower it to keep faint text"),
    "unclip_ratio": ("Unclip ratio",
                     "How far each detected box is expanded; too small clips strokes, "
                     "too large swallows the next line"),
    "detect_threshold": ("Detect threshold",
                         "Pixel-level text probability threshold (manga-image-translator: detector.text_threshold)"),
    "ocr_min_conf": ("OCR confidence", "Recognition results below this confidence are dropped"),
    "ocr_lang_prior": ("OCR language prior",
                       "auto probes 3 large boxes to pick one recognizer per page; "
                       "off runs both the JP and KO recognizer on every box"),
    "inpainter": ("Erase method",
                  "auto picks flat fill or the model by background; flat is fast and never "
                  "hallucinates text back; none only typesets"),
    "inpaint_max_edge": ("Erase size",
                         "Longest edge of the inpainting ROI; smaller saves memory "
                         "(512 ≈ 270MB, uncapped ≈ 1.7GB)"),
    "mask_dilation": ("Mask dilation",
                      "Pixels added around the mask; capped at 18% of the box short edge"),
    "inpaint_padding": ("Box padding",
                        "Percentage the erase mask is expanded beyond the text box"),
    "ink_protect_min_area": ("Line-art protect",
                             "Dark components outside the box larger than this are treated as "
                             "line art and kept; smaller ones are erased as glyph fragments"),
    "erase_feather": ("Feather",
                      "Gaussian sigma on the erase edge; 0 is a hard edge, above 2 makes "
                      "outlines look blurry"),
    "bubble_detector": ("Bubble detector",
                        "auto uses the model when present, otherwise white connected components; "
                        "off only uses components"),
    "bubble_threshold": ("Bubble threshold", "Confidence threshold for bubble detection"),
    "translate_onomatopoeia": ("Translate SFX",
                               "When off, sound effects outside bubbles stay untouched "
                               "(no erase, no text); flat fill would cover the artwork"),
    "erase_over_art": ("Erase text over art",
                       "When off, display text drawn over artwork (cover titles) stays "
                       "untouched — inpainting large glyphs always ruins the art"),
    "stitch_bubbles": ("Stitch bubbles",
                       "Sentences split across touching bubbles are translated as one and "
                       "sliced back into each bubble"),
    "direction": ("Text direction",
                  "auto follows the source line; horizontal/vertical force the layout"),
    "font_size_readable": ("Min font size",
                           "Lower bound for the rendered font; slight overflow beats "
                           "unreadable text"),
    "line_spacing": ("Line spacing", "Line-height multiplier for rendered text"),
    "ort_arena": ("ORT arena",
                  "Caches intermediate tensors for speed; peak memory stays in the process"),
    "threads": ("Threads", "0 = one per CPU core"),
    "signals": ("Layout signal models",
                "CTD/Koharu decide erase mode for see-through bubbles and art text and "
                "merge instances; turning this off is much faster but lowers quality"),
    "ctd_backend": ("CTD backend",
                    "Inference backend for CTD; auto tries OpenVINO, then OpenCV, then "
                    "ONNX Runtime. On the i3 NAS: OV 0.88s / OpenCV 6.5s / ORT 17.9s"),
}

_CHOICES_EN: dict[str, dict[str, str]] = {
    "translator": translator_registry.labels_en(),
    # 语言名在英文界面也翻成英文（中文界面仍显示 简体中文 / 繁體中文）
    "target_lang": {"zh": "Simplified Chinese", "zh-TW": "Traditional Chinese",
                    "en": "English", "ja": "Japanese", "ko": "Korean"},
    "inpainter": {"auto": "Auto", "flat": "Flat fill", "lama": "LGLaMa",
                  "none": "Skip erase"},
    "ocr_lang_prior": {"auto": "Per-page probe", "off": "Both recognizers"},
    "bubble_detector": {"auto": "Auto", "always": "Force model", "off": "Off"},
    "direction": {"auto": "Auto", "horizontal": "Horizontal", "vertical": "Vertical"},
    "ctd_backend": {"auto": "Auto", "ov": "OpenVINO", "opencv": "OpenCV",
                    "ort": "ONNX Runtime", "off": "Off (A/B)"},
}

# 默认页只显示这一小组常用参数（就是老页面的两行），其余收进「高级选项」。
_BASIC: frozenset[str] = frozenset({
    "translator", "target_lang", "detection_limit", "box_threshold",
    "unclip_ratio", "inpainter", "inpaint_max_edge", "font_size_readable",
})

_KEYS = [p.key for p in PARAMS]
if set(_EN) != set(_KEYS):
    raise RuntimeError(f"en labels mismatch: {sorted(set(_KEYS) ^ set(_EN))}")
if not _BASIC <= set(_KEYS):
    raise RuntimeError(f"basic param unknown: {sorted(_BASIC - set(_KEYS))}")
for _p in PARAMS:
    for _value, _ in _p.choices:
        if _value not in _CHOICES_EN.get(_p.key, {}):
            raise RuntimeError(f"missing en label for {_p.key}={_value}")

PARAMS = tuple(
    replace(p, label_en=_EN[p.key][0], hint_en=_EN[p.key][1],
            choices_en=_CHOICES_EN.get(p.key, {}), basic=p.key in _BASIC)
    for p in PARAMS
)
BY_KEY: dict[str, Param] = {p.key: p for p in PARAMS}

# 不做成可调参数的字段，写清理由（测试会检查 Config 的每个字段都有归属，
# 新增字段忘了登记会直接失败——这是防止三份真相再一次漂移的闸门）。
NOT_TUNABLE: dict[str, str] = {
    "source_lang": "源语言固定 auto，多语言由翻译器自己判",
    "translator_opts": "翻译器私有选项，不暴露给网页",
    "min_box_size": "检测器内部过滤，调了只会丢字",
    "merge_gap_ratio": "合行启发式，跟检测分辨率耦合，不建议用户调",
    "merge_overlap_ratio": "合行启发式，同上",
    "bubble_model": "模型文件路径属于部署，不属于请求",
    "alignment": "尚未接入排版（设计保留）",
    "font_path": "字体路径属于部署，不属于请求",
    "font_size_min": "排版内部下限，由可读字号推导",
    "font_size_max": "排版内部上限，由框尺寸推导",
    "font_color": "None = 按底色自动选黑白，手动指定尚无入口",
    "verbose": "日志级别由服务端控制",
    "host": "监听地址只能由部署方决定",
    "port": "端口只能由部署方决定",
    "max_concurrent": "并发上限是服务端资源策略，不能由单个任务改",
    "max_queue": "队列上限是服务端资源策略",
    "cors_origins": "跨源白名单是服务端安全策略",
    "save_debug": "落盘开关是服务端策略",
    "debug_dir": "路径属于部署",
    "debug_endpoints": "调试端点是服务端安全策略",
    "vision": "视觉由翻译器档位决定（deepseek / deepseek-vision），请求里也可显式发 vision",
}

# 路径 → 字段名，用于"客户端发来的键认不认识"的判断；重复路径会在导入时暴露
PATH_TO_KEY: dict[str, str] = {}
for _p in PARAMS:
    for _path in _p.paths:
        if _path in PATH_TO_KEY and PATH_TO_KEY[_path] != _p.key:
            raise RuntimeError(f"param path {_path!r} claimed by both {PATH_TO_KEY[_path]!r} and {_p.key!r}")
        PATH_TO_KEY[_path] = _p.key


# ---------------------------------------------------------------------------
# 能力探测：页面据此把不可用的选项标灰
# ---------------------------------------------------------------------------
def _inpaint_model_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parent.parent, here.parent):
        cand = base / "assets" / ".inpaint_models"
        if cand.is_dir():
            return cand
    return Path("models")


def translators() -> list[dict]:
    """翻译器可用性：只看凭据配置，不探活（探活会把 /v1/capabilities 拖成慢接口）。"""
    out = []
    for spec in translator_registry.SPECS:
        ok, reason, reason_en = translator_registry.available(spec)
        vm = translator_registry.vision_model(spec)
        out.append({"id": spec.id, "label": spec.label, "label_en": spec.label_en,
                    "available": ok, "reason": reason, "reason_en": reason_en,
                    # 视觉模型由部署方用 IMAGESMITH_<ID>_VISION_MODEL 配。
                    # vision_forced=True 的是 "-vision" 档：它始终看图，页面不再给开关；
                    # 其余档（vision=True 但未锁定）可以显式勾选"使用图片"，默认纯文本。
                    "vision_model": vm, "vision": bool(vm),
                    "vision_forced": spec.vision_only})
    return out


def inpainters() -> list[dict]:
    d = _inpaint_model_dir()
    model = (d / "lg_lama_qdq.onnx").is_file() or (d / "lama_manga.onnx").is_file()
    reason = "" if model else ("未找到 assets/.inpaint_models/lg_lama_qdq.onnx"
                               "（或旧版 lama_manga.onnx）；auto 会退回平涂")
    reason_en = "" if model else ("assets/.inpaint_models/lg_lama_qdq.onnx "
                                  "(or legacy lama_manga.onnx) not found; auto falls back to flat fill")
    return [
        {"id": "auto", "label": "自动", "label_en": "Auto", "available": True,
         "reason": "", "reason_en": ""},
        {"id": "flat", "label": "平涂", "label_en": "Flat fill", "available": True,
         "reason": "", "reason_en": ""},
        {"id": "lama", "label": "LGLaMa", "label_en": "LGLaMa", "available": model,
         "reason": reason, "reason_en": reason_en},
        {"id": "none", "label": "跳过擦字", "label_en": "Skip erase", "available": True,
         "reason": "", "reason_en": ""},
    ]


def describe(cfg, version: str = "0.1.0") -> dict:
    """capabilities 载荷：分组 + 参数 + 可用翻译器/擦字器。

    cfg 是**运行中的服务端默认配置**；页面拿它当初始值，改过的项才下发。
    """
    defaults = cfg.to_dict()
    groups = []
    for gid, glabel, glabel_en in GROUPS:
        items = [p.to_json(defaults.get(p.key)) for p in PARAMS if p.group == gid]
        if items:
            groups.append({"id": gid, "label": glabel, "label_en": glabel_en, "params": items})
    return {
        "schema_version": SCHEMA_VERSION,
        "service": {"name": "imagesmith", "version": version},
        "settings": {"endpoint": "/v1/capabilities", "reset": "diff"},
        "groups": groups,
        "translators": translators(),
        "inpainters": inpainters(),
        "limits": {"max_upload_bytes": MAX_UPLOAD_BYTES, "max_pixels": MAX_PIXELS},
    }

