"""传统云翻译 API：DeepL / 有道 / 彩云（+ Papago 网页接口，默认关闭）。

这些厂商没有 OpenAI 兼容端点，各自一套请求形状，所以单独一个模块；
但对外仍然只有一件事：`translate(list[str]) -> list[str]`，顺序一一对应，
失败返回空串让管线保留原文。

为什么不用官方 SDK：三个 SDK 加起来比这三个实现还大，而镜像有 600MB 的预算
（G4）。用 urllib 直连，签名自己算，测试用本地假服务器。

参考实现（同为 GPL-3.0，借物表署名）：zyddnys/manga-image-translator 的
`manga_translator/translators/{deepl,youdao,caiyun,papago}.py`。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import random
import re
import string
import time
import urllib.parse
import urllib.request
import urllib.error
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import formatdate

from . import registry
from .breaker import Breaker

log = logging.getLogger("imagesmith.translate.cloud")

_BATCH = 30
_RETRY = 3
_WORKERS = 3
_ALIYUN_TRANSIENT = {"10001", "10002", "19999"}
_ALIYUN_VERSION = "2018-10-12"
# 10009 鉴权失败/服务未开通、10010 账号没有开通服务、10013 未开通或欠费
_ALIYUN_NOT_OPEN = {"10009", "10010"}
_ALIYUN_REST_PATH = "/api/translate/web/general"

# 目标语言统一成内部写法，再由各厂商自己的表翻成对方要的码。
# 键覆盖 manga-image-translator 的枚举（CHS/CHT/JPN/ENG/KOR）和 BCP-47（zh-CN/zh-TW）。
_CANON = {
    "zh": "zh", "chs": "zh", "zh-cn": "zh", "zh-hans": "zh", "chinese": "zh",
    "zh-tw": "zh-TW", "cht": "zh-TW", "zh-hk": "zh-TW", "zh-hant": "zh-TW",
    "en": "en", "eng": "en", "en-us": "en", "english": "en",
    "ja": "ja", "jp": "ja", "jpn": "ja", "japanese": "ja",
    "ko": "ko", "kor": "ko", "korean": "ko",
    "fr": "fr", "fra": "fr", "de": "de", "deu": "de", "es": "es", "spa": "es",
    "ru": "ru", "rus": "ru", "pt": "pt", "ptb": "pt", "it": "it", "ita": "it",
    "vi": "vi", "vin": "vi", "th": "th", "tha": "th", "id": "id", "ind": "id",
    "tr": "tr", "trk": "tr", "ar": "ar", "ara": "ar",
}


def canonical(code: str | None) -> str:
    return _CANON.get((code or "").strip().lower(), "")


def _auto(code: str | None) -> bool:
    return (code or "").strip().lower() in ("", "auto")


def _request(url: str, data: bytes, headers: dict, timeout: int) -> dict | None:
    for attempt in range(_RETRY):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("%s request failed (try %d): %s", url, attempt + 1, exc)
            if attempt == _RETRY - 1:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


class CloudTranslator:
    """批处理骨架：整批一次 → 行数不符/失败则逐行重发。"""

    name = "cloud"
    endpoint = ""

    def __init__(self, timeout: int = 30, base_url: str = ""):
        self.timeout = timeout
        self.base_url = (base_url or self.endpoint).rstrip("/")
        self._cache: dict[tuple[str, str, str], str] = {}

    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        if not texts:
            return []
        out: list[str] = []
        for i in range(0, len(texts), _BATCH):
            chunk = texts[i : i + _BATCH]
            out.extend(self._one_batch(chunk, source_lang, target_lang))
        return out

    def _one_batch(self, chunk: list[str], src: str, dst: str) -> list[str]:
        got = self._translate_batch(chunk, src, dst)
        if got is not None and len(got) == len(chunk):
            return got
        if got is not None:
            log.info("%s returned %d lines for %d inputs; retry one by one",
                     self.name, len(got), len(chunk))
        with ThreadPoolExecutor(max_workers=min(_WORKERS, len(chunk))) as pool:
            return list(pool.map(lambda t: self._single(t, src, dst), chunk))

    def _single(self, text: str, src: str, dst: str) -> str:
        key = (src, dst, text)
        if key in self._cache:
            return self._cache[key]
        got = self._translate_batch([text], src, dst)
        value = (got[0] if got else "") or ""
        if value:
            self._cache[key] = value
        return value

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    def _json(self, data, headers: dict, url: str = "") -> dict | list | None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        return _request(url or self.base_url, body,
                        {"Content-Type": "application/json", **headers}, self.timeout)

    def _form(self, data: list[tuple[str, str]], headers: dict) -> dict | None:
        body = urllib.parse.urlencode(data).encode("utf-8")
        return _request(self.base_url, body,
                        {"Content-Type": "application/x-www-form-urlencoded", **headers},
                        self.timeout)


class DeepLTranslator(CloudTranslator):
    name = "deepl"
    endpoint = "https://api.deepl.com/v2/translate"
    _LANG = {
        "zh": "ZH-HANS", "zh-TW": "ZH-HANT", "en": "EN-US", "ja": "JA", "ko": "KO",
        "fr": "FR", "de": "DE", "es": "ES", "ru": "RU", "pt": "PT-PT", "it": "IT",
        "ar": "AR", "tr": "TR", "vi": "VI", "th": "TH", "id": "ID",
    }

    def __init__(self, key: str | None = None, timeout: int = 30, base_url: str = ""):
        env_key, _ = registry.credentials(registry.BY_ID["deepl"])
        self.key = key or env_key
        if not base_url:
            # 免费版 key 以 :fx 结尾，端点必须是 api-free；走错端点会 403。
            base_url = ("https://api-free.deepl.com" if self.key.endswith(":fx")
                        else "https://api.deepl.com") + "/v2/translate"
        super().__init__(timeout=timeout, base_url=base_url)
        if not self.key:
            log.warning("deepl key missing; set DEEPL_AUTH_KEY")

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        if not self.key:
            return None
        target = self._LANG.get(canonical(dst), "ZH-HANS")
        data: list[tuple[str, str]] = [("text", t) for t in chunk]
        data.append(("target_lang", target))
        source = canonical(src)
        if source and not _auto(src):
            data.append(("source_lang", self._LANG.get(source, "").split("-")[0]))
        got = self._form(data, {"Authorization": f"DeepL-Auth-Key {self.key}"})
        if not got:
            return None
        try:
            return [str(t.get("text", "")).replace("\n", " ") for t in got["translations"]]
        except (KeyError, TypeError):
            log.warning("deepl: unexpected response: %s", json.dumps(got, ensure_ascii=False)[:200])
            return None


class YoudaoTranslator(CloudTranslator):
    name = "youdao"
    endpoint = "https://openapi.youdao.com/api"
    _LANG = {
        "zh": "zh-CHS", "zh-TW": "zh-CHT", "en": "en", "ja": "ja", "ko": "ko",
        "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt", "it": "it",
        "vi": "vi", "th": "th", "id": "id", "ar": "ar", "tr": "tr",
    }

    def __init__(self, app_key: str | None = None, secret: str | None = None,
                 timeout: int = 30, base_url: str = ""):
        env_key, env_secret = registry.credentials(registry.BY_ID["youdao"])
        self.app_key = app_key or env_key
        self.secret = secret or env_secret
        super().__init__(timeout=timeout, base_url=base_url)
        if not self.app_key or not self.secret:
            log.warning("youdao credentials missing; set YOUDAO_APP_KEY / YOUDAO_SECRET_KEY")

    @staticmethod
    def _truncate(q: str) -> str:
        # 官方规则：长度 > 20 时取前 10 + 总长 + 后 10 参与签名
        return q if len(q) <= 20 else q[:10] + str(len(q)) + q[-10:]

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        if not self.app_key or not self.secret:
            return None
        q = "\n".join(chunk)
        salt = str(int(time.time() * 1000)) + str(random.randint(0, 999))
        curtime = str(int(time.time()))
        sign = hashlib.sha256(
            (self.app_key + self._truncate(q) + salt + curtime + self.secret).encode("utf-8")
        ).hexdigest()
        data = [
            ("q", q), ("from", "auto" if _auto(src) else self._LANG.get(canonical(src), "auto")),
            ("to", self._LANG.get(canonical(dst), "zh-CHS")),
            ("appKey", self.app_key), ("salt", salt), ("curtime", curtime),
            ("sign", sign), ("signType", "v3"),
        ]
        got = self._form(data, {})
        if not got:
            return None
        # 有道 HTTP 200 也可能带业务错误码：errorCode != 0 一律当失败
        if str(got.get("errorCode", "0")) != "0":
            log.warning("youdao errorCode=%s: %s", got.get("errorCode"),
                        json.dumps(got, ensure_ascii=False)[:200])
            return None
        try:
            lines: list[str] = []
            for part in got["translation"]:
                lines.extend(str(part).split("\n"))
            return [t.replace("\n", " ") for t in lines]
        except (KeyError, TypeError):
            log.warning("youdao: unexpected response: %s", json.dumps(got, ensure_ascii=False)[:200])
            return None


class CaiyunTranslator(CloudTranslator):
    name = "caiyun"
    endpoint = "https://api.interpreter.caiyunai.com/v1/translator"
    _LANG = {
        "zh": "zh", "zh-TW": "zh-Hant", "en": "en", "ja": "ja", "ko": "ko",
        "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt", "it": "it",
        "vi": "vi", "th": "th", "id": "id", "tr": "tr",
    }

    def __init__(self, token: str | None = None, timeout: int = 30, base_url: str = ""):
        env_token, _ = registry.credentials(registry.BY_ID["caiyun"])
        self.token = token or env_token
        super().__init__(timeout=timeout, base_url=base_url)
        if not self.token:
            log.warning("caiyun token missing; set CAIYUN_TOKEN")

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        if not self.token:
            return None
        frm = "auto" if _auto(src) else self._LANG.get(canonical(src), "auto")
        to = self._LANG.get(canonical(dst), "zh")
        data = {
            "trans_type": f"{frm}2{to}",
            "source": chunk,
            "request_id": "imagesmith",
        }
        if frm == "auto":
            data["detect"] = True
        got = self._json(data, {"x-authorization": f"token {self.token}"})
        if not got:
            return None
        try:
            return [str(t).replace("\n", " ") for t in got["target"]]
        except (KeyError, TypeError):
            log.warning("caiyun: unexpected response: %s", json.dumps(got, ensure_ascii=False)[:200])
            return None


class MicrosoftTranslator(CloudTranslator):
    """Azure Translator（F0 免费层 200 万字符/月）。

    POST {endpoint}/translate?api-version=3.0&to=zh-Hans[&from=ja]
    Headers: Ocp-Apim-Subscription-Key / Ocp-Apim-Subscription-Region
    Body: [{"Text": "..."}, ...]（最多 100 条、5 万字符）

    注意不是 Bing 网页接口：那条无 key 路径实测已失效（205/404），
    这里只实现要 key 的官方 REST。Region 对多服务/区域资源是必需的，全球资源
    可留空；所以它不参与 available()，只在有值时发头。
    """

    name = "microsoft"
    endpoint = "https://api.cognitive.microsofttranslator.com"
    _LANG = {
        "zh": "zh-Hans", "zh-TW": "zh-Hant", "en": "en", "ja": "ja", "ko": "ko",
        "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt", "it": "it",
        "vi": "vi", "th": "th", "id": "id", "ar": "ar", "tr": "tr",
    }

    def __init__(self, key: str | None = None, timeout: int = 30, base_url: str = ""):
        env_key, _ = registry.credentials(registry.BY_ID["microsoft"])
        self.key = key or env_key
        self.region = os.environ.get("AZURE_TRANSLATOR_REGION", "")
        super().__init__(timeout=timeout, base_url=base_url)
        if not self.key:
            log.warning("microsoft key missing; set AZURE_TRANSLATOR_KEY")

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        if not self.key:
            return None
        target = self._LANG.get(canonical(dst), "zh-Hans")
        url = f"{self.base_url}/translate?api-version=3.0&to={target}"
        source = canonical(src)
        if source and not _auto(src):
            url += f"&from={self._LANG.get(source, '')}"
        headers = {"Ocp-Apim-Subscription-Key": self.key}
        if self.region:
            headers["Ocp-Apim-Subscription-Region"] = self.region
        got = self._json([{"Text": t} for t in chunk], headers, url)
        if not got or not isinstance(got, list):
            return None
        try:
            return [str(item["translations"][0]["text"]).replace("\n", " ") for item in got]
        except (KeyError, IndexError, TypeError):
            log.warning("microsoft: unexpected response: %s", json.dumps(got, ensure_ascii=False)[:200])
            return None


class PapagoTranslator(CloudTranslator):
    """Papago 网页接口（manga-image-translator 同款）。

    官方 Papago NMT API 已停止服务，manga-image-translator 改用 papago.naver.com
    的网页接口：先从首页 main*.js 里读出版本号，再用 HMAC-MD5 生成
    `Authorization: PPG <guid>:<token>`。这是非官方、无契约的接口，随时可能失效，
    所以默认关闭（registry 里的 `flag_env` 要求显式 IMAGESMITH_ENABLE_PAPAGO=1）。
    """

    name = "papago"
    endpoint = "https://papago.naver.com/apis/n2mt/translate"
    _MAIN = "https://papago.naver.com"
    _LANG = {
        "zh": "zh-CN", "zh-TW": "zh-TW", "en": "en", "ja": "ja", "ko": "ko",
        "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt", "it": "it",
        "vi": "vi", "th": "th", "id": "id",
    }

    def __init__(self, timeout: int = 30, base_url: str = ""):
        super().__init__(timeout=timeout, base_url=base_url)
        self._version: str = ""

    def _version_key(self) -> str:
        if self._version:
            return self._version
        with urllib.request.urlopen(self._MAIN, timeout=self.timeout) as resp:
            html = resp.read().decode("utf-8", "replace")
        m = re.search(r"/(main[^\"]*\.js)", html)
        if not m:
            return ""
        with urllib.request.urlopen(self._MAIN + "/" + m.group(1), timeout=self.timeout) as resp:
            js = resp.read().decode("utf-8", "replace")
        v = re.search(r'"PPG .*,"(v[^"]*)', js)
        self._version = v.group(1) if v else ""
        return self._version

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        version = self._version_key()
        if not version:
            log.warning("papago: cannot extract version key; page may have changed")
            return None
        guid = "".join(random.choice(string.hexdigits.lower()) for _ in range(32))
        timestamp = int(time.time() * 1000)
        code = f"{guid}\n{self.endpoint}\n{timestamp}".encode("utf-8")
        token = base64.b64encode(hmac.new(version.encode("utf-8"), code, "MD5").digest()).decode("utf-8")
        data = [
            ("honorific", "false"),
            ("source", "auto" if _auto(src) else self._LANG.get(canonical(src), "auto")),
            ("target", self._LANG.get(canonical(dst), "zh-CN")),
            ("text", "\n".join(chunk)),
        ]
        got = self._form(data, {
            "Authorization": f"PPG {guid}:{token}",
            "Timestamp": str(timestamp),
        })
        if not got:
            return None
        try:
            return [t.strip() for t in str(got["translatedText"]).split("\n")]
        except (KeyError, TypeError):
            log.warning("papago: unexpected response: %s", json.dumps(got, ensure_ascii=False)[:200])
            return None


def _pct(value) -> str:
    """阿里云 RPC 的 percent-encode：只保留 A-Za-z0-9-_.~ 。"""
    return urllib.parse.quote(str(value), safe="~")


class AliyunTranslator(CloudTranslator):
    """阿里云机器翻译（alimt / mt.cn-hangzhou.aliyuncs.com）。

    和其它云厂商最大的不同是**鉴权**：ROA 风格，要自己算
    `Authorization: acs <AK>:<签名>`，签名覆盖 method/Accept/Content-MD5/
    Content-Type/Date/三个 x-acs-* 头和 URI 路径（顺序不能变）。

    两个实测定律：
    1. `SourceText` 里塞 `\n` **能原样返回带换行的译文**，所以整页一次请求即可，
       不必像"一段一请求"那样把延迟叠起来；
    2. 鉴权/参数类错误（Code 10001/10004/10005…）返回的是错误体而不是译文，
       而且**只有 errorCode 才是账号级问题**，重试没有意义 —— 交给 Breaker。
    """

    name = "aliyun"
    endpoint = "https://mt.cn-hangzhou.aliyuncs.com/api/translate/web/general"
    _VERSION = "2019-01-02"
    # 阿里云的码比较简单，但**不支持繁体中文目标**（10005），只能退到简体并告警。
    _LANG = {"zh": "zh", "zh-TW": "zh", "en": "en", "ja": "ja", "ko": "ko",
             "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt",
             "it": "it", "vi": "vi", "th": "th", "id": "id", "ar": "ar", "tr": "tr"}

    def __init__(self, key: str | None = None, secret: str | None = None,
                 timeout: int = 30, base_url: str = ""):
        env_key, env_secret = registry.credentials(registry.BY_ID["aliyun"])
        self.key = key or env_key
        self.secret = secret or env_secret
        super().__init__(timeout=timeout, base_url=base_url or self.endpoint)
        self._breaker = Breaker(tag="aliyun")
        self._warned_tw = False
        self._hard_failed = False
        self._use_rest = False
        if not self.key or not self.secret:
            log.warning("aliyun credentials missing; set ALIYUN_MT_ACCESS_KEY_ID / _SECRET")

    # ------------------------------------------------------------------
    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        if not texts:
            return []
        if not self.key or not self.secret:
            return ["" for _ in texts]
        if not self._breaker.allow():
            return ["" for _ in texts]
        return super().translate(texts, source_lang, target_lang, context)

    def _translate_batch(self, chunk: list[str], src: str, dst: str) -> list[str] | None:
        self._hard_failed = False
        # 空串会让阿里云报 10004，而且空行可能在译文里被吞掉导致行数错位
        if any(not (t or "").strip() for t in chunk):
            return None
        target = self._LANG.get(canonical(dst), "zh")
        if canonical(dst) == "zh-TW" and not self._warned_tw:
            self._warned_tw = True
            log.warning("aliyun 不支持繁体中文目标，本次按简体输出（需要繁体请换 deepl/openai）")
        source = "auto" if _auto(src) else self._LANG.get(canonical(src), "auto")
        got = self._rpc({
            "FormatType": "text",
            "SourceLanguage": source,
            "TargetLanguage": target,
            "SourceText": "\n".join(chunk),
            "Scene": "general",
        })
        if not self._use_rest and str(got.get("Code") if got else "") in _ALIYUN_NOT_OPEN:
            # 产品没开通（10009/10010）时 RPC 一定失败，但 web 通道通常还能用。
            # 降级一次并记住，免得每次请求都白跑 RPC。
            self._use_rest = True
            log.warning("aliyun RPC 未开通（%s），改用 web 通道；建议去控制台开通通用版",
                        got.get("Message", "")[:60])
            got = None
        if self._use_rest:
            got = self._rest_batch(chunk, source, target)
        if self._hard_failed:                 # AK 失效/签名错：别再逐行重发
            return ["" for _ in chunk]
        if not got:
            return None
        code = str(got.get("Code") or "")
        if code != "200":
            self._breaker.fail(f"{code} {got.get('Message', '')}".strip())
            # 只有 10001/10002/19999 是"重试可能好"的，其余（参数/语种/未开通/欠费）
            # 一律当成硬错误：返回等长空串，让上层直接保留原文，不跑逐行重发。
            return None if code in _ALIYUN_TRANSIENT else ["" for _ in chunk]
        self._breaker.ok()
        try:
            lines = str(got["Data"]["Translated"]).split("\n")
        except (KeyError, TypeError):
            log.warning("aliyun: unexpected response: %s",
                        json.dumps(got, ensure_ascii=False)[:200])
            return None
        return lines if len(lines) == len(chunk) else None   # 行数不符 → 交给逐行重发

    def _rpc(self, params: dict) -> dict | None:
        """RPC 版 TranslateGeneral（官方接口，需要控制台开通产品）。

        签名是阿里云 RPC 规则：参数按名字排序 → CanonicalizedQueryString →
        `GET&%2F&<percentEncode(query)` → HMAC-SHA1(secret + "&") → Base64。
        少了 `SignatureVersion` 会被拒（实测 MissingSignatureVersion）。
        """
        p = {
            "Format": "JSON", "Version": _ALIYUN_VERSION, "AccessKeyId": self.key,
            "SignatureMethod": "HMAC-SHA1", "SignatureVersion": "1.0",
            "SignatureNonce": str(uuid.uuid4()),
            "Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Action": "TranslateGeneral", **params,
        }
        canon = "&".join(f"{_pct(k)}={_pct(v)}" for k, v in sorted(p.items()))
        to_sign = "GET&%2F&" + _pct(canon)
        sig = base64.b64encode(
            hmac.new((self.secret + "&").encode("utf-8"),
                     to_sign.encode("utf-8"), hashlib.sha1).digest()).decode()
        url = f"https://{urllib.parse.urlparse(self.base_url).netloc}/?{canon}&Signature={_pct(sig)}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            log.warning("aliyun rpc http %s: %s", exc.code, raw[:200])
            if exc.code < 500:
                self._hard_failed = True
                self._breaker.fail(f"HTTP {exc.code}: {raw[:80]}".replace("\n", " "))
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("aliyun rpc failed: %s", exc)
            return None

    def _rest_batch(self, chunk: list[str], source: str, target: str) -> dict | None:
        body = json.dumps({
            "FormatType": "text",
            "SourceLanguage": source,
            "TargetLanguage": target,
            "SourceText": "\n".join(chunk),
            "Scene": "general",
        }, ensure_ascii=False).encode("utf-8")
        return self._signed_post(body)

    # ------------------------------------------------------------------
    def _signed_post(self, body: bytes) -> dict | None:
        """按 ROA 规则签名并 POST 一次；网络异常返回 None（不重试，交给上层）。"""
        host = urllib.parse.urlparse(self.base_url).netloc
        path = _ALIYUN_REST_PATH          # 降级通道固定走 web 路径，与 base_url 无关
        url = f"https://{host}{path}"
        md5 = base64.b64encode(hashlib.md5(body).digest()).decode()
        date = formatdate(usegmt=True)
        nonce = str(uuid.uuid4())
        ctype = "application/json;charset=utf-8"
        to_sign = "\n".join([
            "POST", "application/json", md5, ctype, date,
            "x-acs-signature-method:HMAC-SHA1",
            f"x-acs-signature-nonce:{nonce}",
            f"x-acs-version:{self._VERSION}",
            path,
        ])
        sig = base64.b64encode(
            hmac.new(self.secret.encode("utf-8"), to_sign.encode("utf-8"),
                     hashlib.sha1).digest()).decode()
        headers = {
            "Authorization": f"acs {self.key}:{sig}",
            "Content-Type": ctype,
            "Content-MD5": md5,
            "Date": date,
            "Accept": "application/json",
            "Host": host,
            "x-acs-signature-method": "HMAC-SHA1",
            "x-acs-signature-nonce": nonce,
            "x-acs-version": self._VERSION,
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            # 鉴权失败时阿里云返回 **XML 或纯 Message** 而不是 JSON —— 不显式处理
            # 就只剩一个 JSONDecodeError，完全看不出是签名/AK 的问题。
            # 实测（禁用 AK）：HTTP 400 `Specified access key is disabled.`
            log.warning("aliyun http %s: %s", exc.code, raw[:200])
            if exc.code < 500:               # 4xx = 账号级（AK 失效/签名错/参数错）
                self._hard_failed = True
                self._breaker.fail(f"HTTP {exc.code}: {raw[:80]}".replace("\n", " "))
            return None
        except Exception as exc:  # noqa: BLE001 - 网络异常交给上层
            log.warning("aliyun request failed: %s", exc)
            return None


_CLASSES = {
    "aliyun": AliyunTranslator,
    "deepl": DeepLTranslator,
    "youdao": YoudaoTranslator,
    "caiyun": CaiyunTranslator,
    "microsoft": MicrosoftTranslator,
    "papago": PapagoTranslator,
}


def build(spec: registry.Spec, opts: dict | None = None):
    cls = _CLASSES.get(spec.kind)
    if cls is None:
        raise ValueError(f"no cloud translator for kind {spec.kind!r}")
    conf = registry.configure(spec, opts)
    if spec.kind == "deepl":
        return cls(key=conf["api_key"], timeout=conf["timeout"], base_url=conf["base_url"])
    if spec.kind == "youdao":
        return cls(app_key=conf["api_key"], secret=conf["secret"],
                   timeout=conf["timeout"], base_url=conf["base_url"])
    if spec.kind == "aliyun":
        return cls(key=conf["api_key"], secret=conf["secret"],
                   timeout=conf["timeout"], base_url=conf["base_url"])
    if spec.kind == "caiyun":
        return cls(token=conf["api_key"], timeout=conf["timeout"], base_url=conf["base_url"])
    if spec.kind == "microsoft":
        return cls(key=conf["api_key"], timeout=conf["timeout"], base_url=conf["base_url"])
    return cls(timeout=conf["timeout"], base_url=conf["base_url"])
