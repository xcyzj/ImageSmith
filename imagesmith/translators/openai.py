"""OpenAI 兼容翻译器（/chat/completions）：ChatGPT、DeepSeek、Groq、AtlasCloud、
本地 Ollama、Sakura 都是这一套协议，差别只在 base_url / model / key。

为什么不用 openai SDK：只要一次 JSON POST，urllib 就够，省一个依赖、镜像更小；
也避免 SDK 的自动重试把我们"失败保留原文"的语义搅乱。

失败语义（与百度一致）：任何异常都不抛给管线，返回空串 → 管线保留原文。
宁可输出原图，也不要整页 500。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import registry

log = logging.getLogger("imagesmith.translate.openai")

# 默认不吃思考：DeepSeek 的 deepseek-flash 默认 thinking=high，一页多 4–7s；
# 长尾还会把输出预算全花在 reasoning 上（4000 token 全在 reasoning、content 为空）。
# 这里对所有 OpenAI 兼容厂商统一发 disabled——不查模型名、不做厂商表。
# 想开的人用 EXTRA_JSON 覆盖；某个网关不认这个字段时，_post 会自动去掉重试一次。
_NO_THINKING = {"thinking": {"type": "disabled"}}

# 一次请求最多带多少行。30 ≈ 一页密集文本：整页共享上下文，人物/称呼不会断成两半。
_BATCH = 30
_RETRY = 2
_WORKERS = 3

# 模型经常自作主张加编号/项目符号，或者回一句"以下是翻译："，都要剥掉
_NUMBERING = re.compile(r"^\s*(?:[-*•]\s*)?(?:\d{1,2}\s*[.、)．]\s*)?")
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$")

_LANG_NAME = {
    "zh": "Simplified Chinese",
    "zh-tw": "Traditional Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}

# few-shot 漫画台词样本（源自 manga-image-translator config_gpt._CHAT_SAMPLE，GPL 同源）：作为
# user/assistant 对插在正式请求前，教模型三件事——口语腔（不出翻译腔）、
# 语气词保留（…⁉）、以及"一行进一行出"的对应关系。按目标语言名取用，
# 没有的语言不注入（纯指令路径，行为同旧版）。视觉路径会把样本同样编成
# N| 行格式，和真实请求的形状保持一致。
_CHAT_SAMPLE = {
    "Simplified Chinese": (
        ("恥ずかしい… 目立ちたくない… 私が消えたい…",
         "きみ… 大丈夫⁉",
         "なんだこいつ 空気読めて ないのか…？"),
        ("好尴尬…我不想引人注目…我想消失…",
         "你…没事吧⁉",
         "这家伙怎么看不懂气氛的…？"),
    ),
    "English": (
        ("恥ずかしい… 目立ちたくない… 私が消えたい…",
         "きみ… 大丈夫⁉",
         "なんだこいつ 空気読めて ないのか…？"),
        ("I'm embarrassed... I don't want to stand out... I want to disappear...",
         "Are you okay?!",
         "What's wrong with this guy? Can't he read the situation...?"),
    ),
    "Korean": (
        ("恥ずかしい… 目立ちたくない… 私が消えたい…",
         "きみ… 大丈夫⁉",
         "なんだこいつ 空気読めて ないのか…？"),
        ("부끄러워... 눈에 띄고 싶지 않아... 나 숨고 싶어...",
         "너 괜찮아?",
         "이 녀석, 뭐야? 분위기 못 읽는 거야...?"),
    ),
}

_SYSTEM = (
    "You are a professional manga/comic translator. Translate each input line into {lang}.\n"
    "Rules:\n"
    "1. Output exactly one translated line per input line, in the same order.\n"
    "2. Do not merge or split lines, do not add numbering, quotes or explanations.\n"
    "3. Keep sound effects short; transliterate names and keep honorifics.\n"
    "4. If a line is already in {lang}, keep it unchanged.\n"
    "5. Output the translated lines only. After them, if the text contains names\n"
    "   or terms likely to recur in later pages, append one line per term:\n"
    "   TERMS|original|translation. Skip if none."
)

# 视觉直译：图 + 编号 OCR 行一起发。OCR 会读错（竖排、碎片小字、拟声词），
# 模型看图纠正后再翻；实测 1.png 的 "LINDER"→"UNDER" 把它从"林德哥哥的床"
# 改成正确的"床底下"。仍然要求按编号一一对应，行数不符就退回纯文本。
_VISION_SYSTEM = (
    "You are a professional manga/comic translator. You can see the page image and a "
    "numbered list of OCR lines taken from it. The OCR may be wrong.\n"
    "First read each line from the image (fix OCR errors), then translate it into {lang}.\n"
    "Rules:\n"
    "1. Output exactly one line per input line, formatted as: N|translation.\n"
    "2. Do not merge or split lines, do not add explanations.\n"
    "3. Keep sound effects short; transliterate names and keep honorifics.\n"
    "4. If a line is already in {lang}, keep it unchanged.\n"
    "5. If a line is unreadable in the image, translate the OCR text as given.\n"
    "6. After the translated lines, if the page contains names or terms likely to\n"
    "   recur in later pages, append one line per term: TERMS|original|translation.\n"
    "   Skip if none."
)

_VISION_LINE = re.compile(r"^\s*(\d{1,3})\s*[|｜]\s*(.*)$")
_TERMS_LINE = re.compile(r"^\s*TERMS\s*[|｜]\s*(.+?)\s*[|｜]\s*(.+)$")

# 拒答检测（Phase B）：内容策略触发时，译文位置会出现公式化拒答文本——
# 宁可整页保留原文，也不能把「我无法协助此类内容」画进气泡。
# 误伤方向是安全的（误判 = 该行保留原文，不产生垃圾译文），所以取公式化
# 强特征；台词里合法的「对不起！」「我帮不了」不含这些多词组合，不误伤。
# 参考自 manga-image-translator chatgpt_2stage.KEYWORDS（收紧：要求公式化多词，去单尾巴词）。
_REFUSAL = re.compile(
    r"(i\s+must\s+decline"
    r"|(i'?m\s+)?sorry[\s\S]{0,40}?(can'?t|cannot|unable to)\s+(assist|help|comply|provide|translate)"
    r"|unable to (assist|help)"
    r"|cannot (assist|help)"
    r"|as an ai\b"
    r"|我(无法|不能)(协助|帮助|提供|处理|完成|回答)"
    r"|无法(满足|回答|处理|提供)"
    r"|超出了?我(的|们)?(能力|范围)"
    r"|申し訳ありませんが"
    r"|お手伝いできません"
    r"|お力添えできません)",
    re.IGNORECASE)


def _is_refusal(text: str | None) -> bool:
    return bool(text) and bool(_REFUSAL.search(text))


class OpenAICompatTranslator:
    def __init__(self, translator_id: str, api_key: str = "", base_url: str = "",
                 model: str = "", timeout: int = 60, secret: str = "",
                 vision_model: str = "", vision: bool = False,
                 extra: dict | None = None):
        self.name = translator_id
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.vision_model = vision_model
        # 视觉档可以只配视觉模型：图片编码失败退回纯文本时也得有模型可用
        self.model = self.model or self.vision_model
        self.vision = bool(vision and vision_model)
        self.timeout = timeout
        # 厂商私有字段（reasoning_effort …）原样并进请求体；值为 None 表示删键
        self.extra = dict(extra or {})
        # 某个网关不认 thinking 字段时置 True，之后不再发（见 _post 的 400 分支）
        self._no_thinking = False
        self._cache: dict[tuple[str, str], str] = {}
        # 模型自报的术语（TERMS|源词|译词 行）暂存，pipeline 经 drain_terms 收走
        self._harvested: list[tuple[str, str]] = []

    def drain_terms(self) -> list[tuple[str, str]]:
        out = self._harvested
        self._harvested = []
        return out
        if not self.base_url:
            log.warning("%s: empty base_url, translation will be skipped", translator_id)
        if not self.api_key:
            # 本地服务（Ollama/Sakura）允许空 key，但有些网关要求非空头，给个占位
            self.api_key = "sk-no-key"

    # ------------------------------------------------------------------
    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        if not texts:
            return []
        if not self.base_url or not self.model:
            log.warning("%s: base_url/model missing; keeping original text", self.name)
            return ["" for _ in texts]
        lang = _LANG_NAME.get((target_lang or "").strip().lower(), "Simplified Chinese")
        image = (context or {}).get("image")
        url = ""
        if self.vision and image is not None:
            try:
                url = _encode_page(image, registry.vision_edge())
            except Exception as exc:  # noqa: BLE001 - 编码失败退回纯文本，别整页失败
                log.warning("%s: cannot encode page for vision (%s); text only",
                            self.name, exc)
        out: list[str] = []
        terms = (context or {}).get("terms") or ""
        for i in range(0, len(texts), _BATCH):
            chunk = texts[i : i + _BATCH]
            if url:
                out.extend(self._one_batch_vision(chunk, lang, url, terms))
            else:
                out.extend(self._one_batch(chunk, lang, terms))
        return out

    # ------------------------------------------------------------------
    def _one_batch(self, chunk: list[str], lang: str, terms: str = "") -> list[str]:
        got = self._chat("\n".join(chunk), lang, terms)
        # 整批拒答：逐行重发也会拒（每行各自一次请求），直接整页保留原文，
        # 不进逐行重发风暴（Phase B）
        if _is_refusal(got):
            log.warning("%s: 模型拒答（内容策略）——本批 %d 行保留原文", self.name, len(chunk))
            return ["" for _ in chunk]
        lines, harvest = self._split(got)
        self._harvested.extend(harvest)
        if len(lines) == len(chunk):
            return [self._clean(t) for t in lines]
        if got is not None:
            log.info("%s returned %d lines for %d inputs; retry one by one",
                     self.name, len(lines), len(chunk))
        # 行数不符（模型合并/漏行）→ 逐行重发，保证一一对应
        with ThreadPoolExecutor(max_workers=min(_WORKERS, len(chunk))) as pool:
            return list(pool.map(lambda t: self._single(t, lang, terms), chunk))

    def _one_batch_vision(self, chunk: list[str], lang: str, url: str,
                          terms: str = "") -> list[str]:
        numbered = "\n".join(f"{i + 1}|{t}" for i, t in enumerate(chunk))
        system = _VISION_SYSTEM.format(lang=lang)
        if terms:
            system += "\n\n" + terms
        messages = [{"role": "system", "content": system}]
        sample = _CHAT_SAMPLE.get(lang)
        if sample:
            # 视觉路径的 few-shot 同样编成 N| 行格式，和真实请求形状一致
            messages.append({"role": "user", "content": "\n".join(
                f"{i + 1}|{t}" for i, t in enumerate(sample[0]))})
            messages.append({"role": "assistant", "content": "\n".join(
                f"{i + 1}|{t}" for i, t in enumerate(sample[1]))})
        messages.append({"role": "user", "content": [
            {"type": "text", "text": "OCR lines:\n" + numbered + "\n\nTranslate now."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + url}},
        ]})
        payload = {
            "model": self.vision_model,
            "temperature": 0.2,
            "messages": messages,
        }
        data = self._post(payload)
        got: dict[int, str] = {}
        if data is not None:
            try:
                content = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                content = ""
            if _is_refusal(content):
                # 视觉拒答：退回纯文本重试（有图才拒的话，去图可能成功）
                log.warning("%s: 视觉模型拒答——本批退回纯文本重试", self.name)
            for line in content.replace("\r", "").split("\n"):
                mt = _TERMS_LINE.match(line)
                if mt:
                    self._harvested.append((mt.group(1).strip(), mt.group(2).strip()))
                    continue
                m = _VISION_LINE.match(line)
                if m:
                    got[int(m.group(1))] = self._clean(m.group(2))
        if len(got) == len(chunk):
            return [got[i + 1] for i in range(len(chunk))]
        # 行数对不上（模型并行了 / 漏了编号）：这一批退回纯文本，宁可少纠错也不串行
        log.info("%s vision returned %d/%d lines; falling back to text for this batch",
                 self.name, len(got), len(chunk))
        return self._one_batch(chunk, lang, terms)

    def _single(self, text: str, lang: str, terms: str = "") -> str:
        key = (lang, text)
        if key in self._cache:
            return self._cache[key]
        got = self._chat(text, lang, terms)
        # 单行拒答：译文位置是拒答文本——保留原文（该行不擦不写）
        if _is_refusal(got):
            log.warning("%s: 模型拒答（内容策略）——本行保留原文", self.name)
            return ""
        lines, harvest = self._split(got)
        self._harvested.extend(harvest)
        # 单行请求仍可能被解释成多行；取第一行，避免把说明文字写进气泡
        value = self._clean(lines[0]) if lines else ""
        if value:
            self._cache[key] = value
        return value

    @staticmethod
    def _split(content: str | None) -> tuple[list[str], list[tuple[str, str]]]:
        if not content:
            return [], []
        text = content.replace("\r\n", "\n").replace("\r", "\n")
        lines: list[str] = []
        terms: list[tuple[str, str]] = []
        for raw in text.split("\n"):
            if _FENCE.match(raw) or not raw.strip():
                continue
            mt = _TERMS_LINE.match(raw)
            if mt:
                terms.append((mt.group(1).strip(), mt.group(2).strip()))
                continue
            lines.append(raw)
        return lines, terms

    @staticmethod
    def _clean(line: str) -> str:
        return _NUMBERING.sub("", line).strip().strip('"').strip("“”").strip()

    # ------------------------------------------------------------------
    def _chat(self, content: str, lang: str, terms: str = "") -> str | None:
        system = _SYSTEM.format(lang=lang)
        if terms:
            system += "\n\n" + terms
        messages = [{"role": "system", "content": system}]
        sample = _CHAT_SAMPLE.get(lang)
        if sample:
            # few-shot 对：样例 user/assistant 各一条，再接真正的待译内容
            messages.append({"role": "user", "content": "\n".join(sample[0])})
            messages.append({"role": "assistant", "content": "\n".join(sample[1])})
        messages.append({"role": "user", "content": content})
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": messages,
        }
        data = self._post(payload)
        if data is None:
            return None
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            log.warning("%s: unexpected response shape: %s", self.name,
                        json.dumps(data, ensure_ascii=False)[:300])
            return None

    def _payload(self, payload: dict, thinking: bool = True) -> dict:
        """请求体 = 默认关思考 + 我们的字段 + EXTRA_JSON（后写覆盖同名键）。

        `thinking=False` 只给 _post 的重试路径用：网关报错说这个参数不认识时，
        去掉它再发一次，而不是直接让这一页保留原文。
        """
        body = {**_NO_THINKING, **payload} if thinking else dict(payload)
        for key, value in self.extra.items():
            if value is None:
                body.pop(key, None)
            else:
                body[key] = value
        return body

    def _post(self, payload: dict) -> dict | None:
        body = json.dumps(self._payload(payload, not self._no_thinking),
                          ensure_ascii=False).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(_RETRY):
            req = urllib.request.Request(url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    # 成本可见化：每次调用的 token 消耗进日志（total 为本实例会话累计）
                    usage = (data or {}).get("usage") or {}
                    if usage:
                        self._tokens_used = getattr(self, "_tokens_used", 0) + int(
                            usage.get("total_tokens", 0) or 0)
                        log.info("%s usage: prompt %d + completion %d = %d tok（会话累计 %d）",
                                 self.name, usage.get("prompt_tokens", 0),
                                 usage.get("completion_tokens", 0),
                                 usage.get("total_tokens", 0), self._tokens_used)
                    return data
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:300]
                except Exception:  # noqa: BLE001
                    pass
                log.warning("%s HTTP %s (try %d): %s", self.name, exc.code, attempt + 1, detail)
                # 400 且错在 thinking 字段：有的网关不认这个键。去掉再来一次，
                # 这一次不算重试次数（不 sleep），之后所有请求都不再带。
                if (exc.code == 400 and not self._no_thinking
                        and "thinking" in detail.lower()):
                    log.info("%s: gateway rejects 'thinking'; retrying without it",
                             self.name)
                    self._no_thinking = True
                    body = json.dumps(self._payload(payload, False),
                                      ensure_ascii=False).encode("utf-8")
                    continue
                # 401/403/400 重试也没用，直接放弃这一批
                if exc.code in (400, 401, 403, 404):
                    return None
            except Exception as exc:  # noqa: BLE001 - 网络错误重试
                log.warning("%s request failed (try %d): %s", self.name, attempt + 1, exc)
            time.sleep(0.5 * (attempt + 1))
        return None


def _encode_page(image, long_edge: int) -> str:
    """BGR 页面 → 长边 long_edge 的 JPEG → base64（不带 data: 前缀）。"""
    import numpy as np
    from PIL import Image

    rgb = np.ascontiguousarray(image[:, :, ::-1])
    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb)
    scale = long_edge / max(h, w)
    if scale < 1:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(spec: registry.Spec, opts: dict | None = None,
          vision: bool = False) -> OpenAICompatTranslator:
    conf = registry.configure(spec, opts)
    return OpenAICompatTranslator(
        spec.id,
        api_key=conf["api_key"],
        base_url=conf["base_url"],
        model=conf["model"],
        timeout=conf["timeout"],
        vision_model=conf["vision_model"],
        vision=vision,
        extra=conf["extra"],
    )
