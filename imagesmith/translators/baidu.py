"""百度翻译（大模型 AI 接口）。

POST https://fanyi-api.baidu.com/ait/api/aiTextTranslate
Header: Authorization: Bearer <API_KEY>
Body: {appid, from, to, q}   — q 里用 \n 分隔多行，一次请求带整页上下文

凭据从环境变量读取，不写进仓库（manga-image-translator 的名字优先，我们自己的前缀兼容）：
    BAIDU_APP_ID / BAIDU_SECRET_KEY（沿用 manga-image-translator 的变量名）

两个实测坑（都踩过）：
1. 一次送 15 行时百度可能把若干行合并/拆开返回，行号会整体错位，所以数量不符
   时必须逐行重发。
2. 并发重发会触发限流，返回体没有 trans_result（没有异常！），如果当成空字符串
   就会静默丢译文。所以这里限制并发 + 失败重试 + 打日志。
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import registry
from .breaker import Breaker

# 假名：用来判断"这一行本该被翻译，却原样返回了"
_KANA = re.compile(r"[\u3040-\u30ff]")

log = logging.getLogger("imagesmith.translate.baidu")

_ENDPOINT = "https://fanyi-api.baidu.com/ait/api/aiTextTranslate"
# ComicRead 下发的是 manga-image-translator 的语言枚举（CHS/CHT/JPN/ENG…），百度只认 jp/en/zh；
# 不做这层映射会直接返回 58001「语言方向不支持」，整页静默保留原文。
_LANG = {
    "jp": "jp", "ja": "jp", "jpn": "jp", "japanese": "jp",
    "en": "en", "eng": "en", "english": "en",
    "zh": "zh", "chs": "zh", "cht": "zh", "zh-cn": "zh", "zh-tw": "zh",
    "zh-hans": "zh", "zh-hant": "zh", "chinese": "zh",
    "ko": "kor", "kor": "kor", "korean": "kor",
    "auto": "auto", "": "auto",
}
# 一次请求最多带多少行。30 ≈ 一页密集文本，能让整页共享上下文；
# 15 时一页 19 区域会断成两批，第二句看不到第一句的人物和语气。
_BATCH = 30
_RETRY = 3
_WORKERS = 3


class BaiduTranslator:
    name = "baidu"

    def __init__(self, appid: str | None = None, key: str | None = None, timeout: int = 30):
        env_appid, env_key = registry.credentials(registry.BY_ID["baidu"])
        self.appid = appid or env_appid
        self.key = key or env_key
        self.timeout = timeout
        self._cache: dict[tuple[str, str, str], str] = {}
        self._breaker = Breaker(tag="baidu")
        self._hard_failed = False      # 上一次 _post 是否是账号级硬错误（不该逐行重发）
        if not self.appid or not self.key:
            log.warning("baidu credentials missing; set BAIDU_APP_ID / BAIDU_SECRET_KEY")

    def translate(self, texts: list[str], source_lang: str, target_lang: str,
                  context: dict | None = None) -> list[str]:
        if not texts:
            return []
        if not self.appid or not self.key:
            return ["" for _ in texts]
        if not self._breaker.allow():
            return ["" for _ in texts]        # 熔断中：整批直接放弃，不发任何请求
        # 枚举大小写不统一（ComicRead 发 CHS，yml 里可能写 zh-CN），统一小写查表
        src = _LANG.get((source_lang or "").strip().lower(), "auto")
        dst = _LANG.get((target_lang or "").strip().lower(), "zh")
        out: list[str] = []
        for i in range(0, len(texts), _BATCH):
            out.extend(self._one_batch(texts[i : i + _BATCH], src, dst))
        return out

    # ------------------------------------------------------------------
    def _one_batch(self, chunk: list[str], src: str, dst: str) -> list[str]:
        res = self._post("\n".join(chunk), src, dst)
        if self._hard_failed:
            return ["" for _ in chunk]        # 账号级错误：逐行重发只会再错一遍
        if res is None or len(res) != len(chunk):
            # 熔断了就别再逐行发（每行都会立刻返回 None，纯浪费时间）
            if not self._breaker.allow():
                return ["" for _ in chunk]
            # 行数不符就逐行重发（限并发，否则限流）
            if res is not None:
                log.info("baidu returned %d lines for %d inputs; retry one by one", len(res), len(chunk))
            with ThreadPoolExecutor(max_workers=min(_WORKERS, len(chunk))) as pool:
                return list(pool.map(lambda t: self._single(t, src, dst), chunk))
        out = [str(r.get("dst", "")).replace("\n", "") for r in res]
        return self._retry_untranslated(out, chunk, src, dst)

    def _retry_untranslated(self, out: list[str], chunk: list[str], src: str, dst: str) -> list[str]:
        """整批送翻译时百度按"整段"判语种，日文行会被当英文漏译，原样返回。

        实测：一页 11 行混排时 from=auto 判成 en，ヨイヨっ / すーん
        原样返回；单独送同一行则正确识别为 jp 并译出。所以对"含假名却原样返回"
        的行逐行重发一次，让百度重新判语种。
        """
        fixed = list(out)
        todo = [
            i
            for i, (src_text, dst_text) in enumerate(zip(chunk, out))
            if _KANA.search(src_text or "") and (dst_text or "").strip() == (src_text or "").strip()
        ]
        if not todo:
            return fixed
        with ThreadPoolExecutor(max_workers=min(_WORKERS, len(todo))) as pool:
            got = list(pool.map(lambda i: self._single(chunk[i], "auto", dst), todo))
        for i, text in zip(todo, got):
            if text and text.strip() != (chunk[i] or "").strip():
                fixed[i] = text
        return fixed

    def _single(self, text: str, src: str, dst: str) -> str:
        key = (src, dst, text)
        if key in self._cache:
            return self._cache[key]
        res = self._post(text, src, dst)
        got = str(res[0].get("dst", "")).replace("\n", "") if res else ""
        if got:
            self._cache[key] = got
        return got

    def _post(self, q: str, src: str, dst: str) -> list | None:
        self._hard_failed = False
        if not self._breaker.allow():
            return None                       # 熔断中：不再发请求，也不再逐行重发
        body = json.dumps(
            {"appid": self.appid, "from": src, "to": dst, "q": q}, ensure_ascii=False
        ).encode("utf-8")
        for attempt in range(_RETRY):
            data = self._http(body)
            if data is None:                  # 网络异常（可恢复）→ 退避重试
                log.warning("baidu request failed (try %d)", attempt + 1)
                time.sleep(0.4 * (attempt + 1))
                continue
            res = data.get("trans_result")
            if res:
                self._breaker.ok()
                return res
            code = data.get("error_code")
            # 带 error_code = 账号级硬错误（54004 余额不足、54003 配额、鉴权失败…），
            # 重试一分钟也一样，立即返回并计入熔断。
            if code is not None:
                self._hard_failed = True
                self._breaker.fail(f"{code} {data.get('error_msg', '')}".strip())
                return None
            # 没有 trans_result 也没有 error_code = 偶发限流，保留退避重试
            log.warning(
                "baidu no trans_result (try %d): %s",
                attempt + 1,
                json.dumps({k: v for k, v in data.items() if k != "trans_result"},
                           ensure_ascii=False)[:200],
            )
            time.sleep(0.5 * (attempt + 1))
        return None

    def _http(self, body: bytes) -> dict | None:
        """发一次请求并解析 JSON；网络层失败返回 None（由调用方决定是否重试）。"""
        req = urllib.request.Request(
            _ENDPOINT,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - 网络错误由调用方重试
            log.debug("baidu http error: %s", exc)
            return None
