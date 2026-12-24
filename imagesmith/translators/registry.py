"""翻译器登记表：id、标签、凭据环境变量、默认端点与模型。

一张表同时供三处使用，避免像以前那样三处各写一份：
* imagesmith/params.py —— 网页下拉框的 choices、capabilities 的 available/reason
* imagesmith/adapters/compat.py —— 客户端发来的枚举值是否认识（未知 → 400）
* imagesmith/translators/base.py —— 按 id 造出真正的翻译器

凭据沿用 manga-image-translator 的环境变量名（BAIDU_APP_ID / OPENAI_API_KEY …），
同时兼容我们自己的 IMAGESMITH_ 前缀，便于老部署直接迁移。
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace

log = logging.getLogger("imagesmith.translate.registry")


@dataclass(frozen=True)
class Spec:
    id: str
    label: str                 # 中文
    label_en: str
    kind: str                  # baidu / openai / none
    key_env: tuple[str, ...] = ()      # 任一存在即可（按顺序取第一个非空）
    secret_env: tuple[str, ...] = ()   # 需要两段凭据的厂商（百度 appid+key、有道 appKey+secret）
    base_env: tuple[str, ...] = ()
    base_default: str = ""
    model_env: tuple[str, ...] = ()
    model_default: str = ""
    requires_key: bool = True
    aliases: tuple[str, ...] = ()
    # 视觉模型的环境变量名（第一个非空者生效）。留空 = 这个厂商不支持图片。
    # 为什么是环境变量而不是能力探测：用户要"显式配置优先"，同一家配两个模型
    # （一个文本一个视觉）也能分开，不用我们去猜谁支持图片。
    vision_env: tuple[str, ...] = ()
    # 需要显式开关才出现的实验性引擎（Papago 网页接口），避免"默认可选"又不可用。
    flag_env: tuple[str, ...] = ()
    # 视觉专用档：同一个厂商在登记表里出现两次（deepseek / deepseek-vision），
    # 前者纯文本、后者强制看图。env 仍沿用基础 id（见 env_id），
    # 这样 IMAGESMITH_DEEPSEEK_VISION_MODEL、EXTRA_JSON 不用写两套。
    vision_only: bool = False
    env_id: str = ""


_BASE_SPECS: tuple[Spec, ...] = (
    Spec("baidu", "百度翻译", "Baidu Translate", "baidu",
         key_env=("BAIDU_APP_ID",),
         secret_env=("BAIDU_SECRET_KEY",),
         aliases=("baidu_ai",)),
    # OpenAI 兼容：同一个客户端覆盖五家，靠 base_url / model / key 区分
    Spec("chatgpt", "ChatGPT", "ChatGPT", "openai",
         key_env=("OPENAI_API_KEY",),
         base_env=("OPENAI_API_BASE",), base_default="https://api.openai.com/v1",
         model_env=("OPENAI_MODEL",), model_default="gpt-4o-mini",
         aliases=("openai", "gpt", "openai_gpt"),
         vision_env=("IMAGESMITH_CHATGPT_VISION_MODEL", "OPENAI_VISION_MODEL")),
    Spec("custom_openai", "自定义 OpenAI", "Custom OpenAI", "openai",
         key_env=("CUSTOM_OPENAI_API_KEY",),
         base_env=("CUSTOM_OPENAI_API_BASE",), base_default="http://127.0.0.1:11434/v1",
         model_env=("CUSTOM_OPENAI_MODEL",), model_default="qwen2.5:7b",
         requires_key=False,
         aliases=("custom", "ollama", "openai_compatible"),
         vision_env=("IMAGESMITH_CUSTOM_OPENAI_VISION_MODEL", "CUSTOM_OPENAI_VISION_MODEL")),
    Spec("deepseek", "DeepSeek", "DeepSeek", "openai",
         key_env=("DEEPSEEK_API_KEY",),
         base_env=("DEEPSEEK_API_BASE",), base_default="https://api.deepseek.com",
         model_env=("DEEPSEEK_MODEL",), model_default="deepseek-chat",
         vision_env=("IMAGESMITH_DEEPSEEK_VISION_MODEL", "DEEPSEEK_VISION_MODEL")),
    # Gemini / 智谱 / Kimi 都提供 OpenAI 兼容端点：同一个客户端，只是登记表多几行。
    # 模型名故意不给默认值：glm-* / kimi-* / gemini-* 换代比接口快，写死等于埋
    # 一颗"默认模型 404"的雷；缺 *_MODEL 就不算 available、不进菜单。
    Spec("gemini", "Gemini", "Gemini", "openai",
         key_env=("GEMINI_API_KEY",),
         base_env=("GEMINI_API_BASE",),
         base_default="https://generativelanguage.googleapis.com/v1beta/openai",
         model_env=("GEMINI_MODEL",),
         aliases=("google", "google_gemini"),
         vision_env=("IMAGESMITH_GEMINI_VISION_MODEL", "GEMINI_VISION_MODEL")),
    Spec("zhipu", "智谱 GLM", "Zhipu GLM", "openai",
         key_env=("ZHIPU_API_KEY", "GLM_API_KEY", "BIGMODEL_API_KEY"),
         base_env=("ZHIPU_API_BASE",),
         base_default="https://open.bigmodel.cn/api/paas/v4",
         model_env=("ZHIPU_MODEL", "GLM_MODEL"),
         aliases=("glm", "bigmodel", "zhipuai"),
         vision_env=("IMAGESMITH_ZHIPU_VISION_MODEL", "ZHIPU_VISION_MODEL")),
    Spec("kimi", "Kimi", "Kimi", "openai",
         key_env=("KIMI_API_KEY", "MOONSHOT_API_KEY"),
         base_env=("KIMI_API_BASE",),
         base_default="https://api.moonshot.cn/v1",
         model_env=("KIMI_MODEL", "MOONSHOT_MODEL"),
         aliases=("moonshot", "kimi_k2"),
         vision_env=("IMAGESMITH_KIMI_VISION_MODEL", "KIMI_VISION_MODEL")),
    Spec("groq", "Groq", "Groq", "openai",
         key_env=("GROQ_API_KEY",),
         base_env=("GROQ_API_BASE",), base_default="https://api.groq.com/openai/v1",
         model_env=("GROQ_MODEL",), model_default="llama-3.3-70b-versatile",
         vision_env=("IMAGESMITH_GROQ_VISION_MODEL", "GROQ_VISION_MODEL")),
    Spec("atlascloud", "AtlasCloud", "AtlasCloud", "openai",
         key_env=("ATLASCLOUD_API_KEY",),
         base_env=("ATLASCLOUD_API_BASE",), base_default="https://api.atlascloud.ai/v1",
         model_env=("ATLASCLOUD_MODEL",), model_default="deepseek-ai/DeepSeek-V3-0324",
         vision_env=("IMAGESMITH_ATLASCLOUD_VISION_MODEL", "ATLASCLOUD_VISION_MODEL")),
    # 本地 Sakura：不校验密钥，界面上始终可选（连不上时按"翻译失败保留原文"处理）
    Spec("sakura", "Sakura", "Sakura", "openai",
         base_env=("SAKURA_API_BASE",), base_default="http://127.0.0.1:8080/v1",
         model_env=("SAKURA_MODEL", "SAKURA_VERSION"), model_default="sakura-v1.1",
         requires_key=False,
         vision_env=("IMAGESMITH_SAKURA_VISION_MODEL", "SAKURA_VISION_MODEL")),
    # ---- 传统云 API：没有 OpenAI 兼容端点，各自一套请求形状（translators/cloud.py）
    Spec("aliyun", "阿里云翻译", "Aliyun Machine Translation", "aliyun",
         key_env=("ALIYUN_MT_ACCESS_KEY_ID", "ALIYUN_ACCESS_KEY_ID"),
         secret_env=("ALIYUN_MT_ACCESS_KEY_SECRET", "ALIYUN_ACCESS_KEY_SECRET"),
         base_env=("ALIYUN_MT_API_URL",),
         base_default="https://mt.cn-hangzhou.aliyuncs.com/",
         aliases=("alimt", "aliyun_mt")),
    Spec("deepl", "DeepL", "DeepL", "deepl",
         key_env=("DEEPL_AUTH_KEY", "DEEPL_API_KEY"),
         base_env=("DEEPL_API_URL",)),
    Spec("youdao", "有道翻译", "Youdao", "youdao",
         key_env=("YOUDAO_APP_KEY",),
         secret_env=("YOUDAO_SECRET_KEY",),
         base_env=("YOUDAO_API_URL",),
         base_default="https://openapi.youdao.com/api",
         aliases=("youdao_ai",)),
    Spec("caiyun", "彩云小译", "Caiyun", "caiyun",
         key_env=("CAIYUN_TOKEN",),
         base_env=("CAIYUN_API_URL",),
         base_default="https://api.interpreter.caiyunai.com/v1/translator",
         aliases=("lingocloud",)),
    Spec("microsoft", "微软翻译", "Microsoft", "microsoft",
         key_env=("AZURE_TRANSLATOR_KEY", "AZURE_TRANSLATOR_SUBSCRIPTION_KEY"),
         base_env=("AZURE_TRANSLATOR_ENDPOINT",),
         base_default="https://api.cognitive.microsofttranslator.com",
         aliases=("azure", "bing", "ms_translator")),
    Spec("papago", "Papago", "Papago", "papago",
         requires_key=False,
         base_env=("PAPAGO_API_URL",),
         base_default="https://papago.naver.com/apis/n2mt/translate",
         flag_env=("IMAGESMITH_ENABLE_PAPAGO",),
         aliases=("naver", "papago_nmt")),
    Spec("none", "原文（不翻译）", "Original text (no translation)", "none",
         requires_key=False, aliases=("original", "off")),
)


def _with_vision_variants(base: tuple[Spec, ...]) -> tuple[Spec, ...]:
    """给每个支持视觉的厂商补一条"视觉"档（纯文本 / 看图两条都要能选）。

    为什么要两条而不是一个"使用图片"开关：
    * ComicRead 这类客户端不会发 vision 字段，只能靠翻译器 id 表达意图；
    * 同一个厂商的文字模型和视觉模型是两套计价、两种延迟，用户选哪条就该
      走哪条，而不是由服务端猜。
    变体始终登记（发现不了模型时 available=false，页面直接隐藏），
    这样枚举与 capabilities 的结构不随环境变量变化。
    """
    out: list[Spec] = []
    for s in base:
        out.append(s)
        if s.kind == "openai" and s.vision_env:
            out.append(replace(
                s,
                id=f"{s.id}-vision",
                label=f"{s.label} 视觉",
                label_en=f"{s.label_en} Vision",
                aliases=(f"{s.id}_vision", f"{s.id}-vl"),
                vision_only=True,
                env_id=s.id,
            ))
    return tuple(out)


SPECS: tuple[Spec, ...] = _with_vision_variants(_BASE_SPECS)

BY_ID: dict[str, Spec] = {s.id: s for s in SPECS}

_ALIASES: dict[str, str] = {}
for _s in SPECS:
    _ALIASES[_s.id] = _s.id
    for _a in _s.aliases:
        _ALIASES[_a] = _s.id


def ids() -> list[str]:
    return [s.id for s in SPECS]


def choice_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((s.id, s.label) for s in SPECS)


def labels_en() -> dict[str, str]:
    return {s.id: s.label_en for s in SPECS}


def aliases() -> dict[str, str]:
    return dict(_ALIASES)


def spec(key: str | None) -> Spec | None:
    return BY_ID.get(_ALIASES.get((key or "").strip().lower(), ""))


def canonical(key: str | None) -> str | None:
    """别名/大小写归一；不认识的返回 None（调用方决定 400 还是保留默认）。"""
    return _ALIASES.get((key or "").strip().lower())


def _env(*names: str, default: str = "") -> str:
    for n in names:
        v = os.environ.get(n, "")
        if v:
            return v
    return default


def credentials(s: Spec) -> tuple[str, str]:
    """返回 (appid/api_key, secret/secondary)；百度/有道需要两段，其它只要一段。"""
    return (_env(*s.key_env), _env(*s.secret_env))


def available(s: Spec) -> tuple[bool, str, str]:
    """能不能用（只看配置，不探活）。返回 (available, reason, reason_en)。"""
    if s.vision_only and not vision_model(s):
        name = s.vision_env[0]
        return False, f"未配置 {name}", f"{name} not set"
    if s.flag_env and not _env(*s.flag_env):
        name = s.flag_env[0]
        return False, f"实验性接口，需设 {name}=1 启用", f"set {name}=1 to enable"
    if not s.requires_key:
        # 无密钥的本地端点（custom_openai / sakura）不能"默认可选"：
        # 内置的 127.0.0.1:11434 / :8080 只给同机开发用，容器里连的是容器自己的回环，
        # 永远连不上。没有显式 base 就不进菜单，免得选了以后静默退回原图。
        if s.base_default and not s.flag_env and not _env(*s.base_env):
            name = s.base_env[0] if s.base_env else "API_BASE"
            return False, f"未配置 {name}", f"{name} not set"
        return True, "", ""
    key, second = credentials(s)
    if s.secret_env:
        missing = []
        if not key:
            missing.extend(s.key_env[:1])
        if not second:
            missing.extend(s.secret_env[:1])
    else:
        missing = [] if key else list(s.key_env)
    if not missing:
        # 模型名没有默认值（Gemini/智谱/Kimi：型号换代太快）→ 必须显式配。
        # 视觉档不需要文字模型：运行时用视觉模型顶替（openai.py 的 model 回退）。
        if (not s.vision_only and s.model_env and not s.model_default
                and not _env(*s.model_env)):
            name = s.model_env[0]
            return False, f"未配置 {name}", f"{name} not set"
        return True, "", ""
    names = " / ".join(missing)
    return False, f"缺少环境变量 {names}", f"{names} not set"


def vision_model(s: Spec) -> str:
    """配置里点名的视觉模型（空 = 这个厂商没配视觉，请求视觉就必须 400）。"""
    if not s.vision_env:
        return ""
    return _env(*s.vision_env)


def vision_edge() -> int:
    """送给视觉模型的图片长边（px）。1024 实测已够纠错，token 却省 40%。"""
    raw = os.environ.get("IMAGESMITH_VISION_MAX_EDGE", "")
    try:
        got = int(raw)
    except (TypeError, ValueError):
        return 1024
    return max(256, min(2048, got))


def extra(s: Spec) -> dict:
    """并进 /chat/completions 请求体的额外字段（JSON 对象）。

    只做透传，不提供默认值——"默认关思考"是 openai.py 里对所有 OpenAI 兼容
    厂商统一做的事（见 _NO_THINKING），不按厂商分支。优先
    IMAGESMITH_<ID>_EXTRA_JSON，其次 IMAGESMITH_TRANSLATOR_EXTRA_JSON；
    值为 null 表示把这个键从请求体里删掉。
    """
    sid = (s.env_id or s.id).upper()
    raw = _env(f"IMAGESMITH_{sid}_EXTRA_JSON",
               "IMAGESMITH_TRANSLATOR_EXTRA_JSON")
    if not raw:
        return {}
    try:
        got = json.loads(raw)
    except ValueError:
        log.warning("%s: EXTRA_JSON is not valid JSON; ignored", s.id)
        return {}
    if not isinstance(got, dict):
        log.warning("%s: EXTRA_JSON must be a JSON object; ignored", s.id)
        return {}
    return got


def configure(s: Spec, opts: dict | None = None) -> dict:
    """把「显式 opts > 环境变量 > 默认值」合成为 openai 客户端参数。"""
    o = dict(opts or {})
    key, second = credentials(s)
    return {
        "api_key": str(o.get("api_key") or key or ""),
        "secret": str(o.get("secret") or second or ""),
        "base_url": str(o.get("base_url") or _env(*s.base_env, default=s.base_default)).rstrip("/"),
        "model": str(o.get("model") or _env(*s.model_env, default=s.model_default)),
        "vision_model": str(o.get("vision_model") or vision_model(s)),
        "timeout": int(o.get("timeout") or 60),
        "extra": dict(o.get("extra") or extra(s)),
    }
