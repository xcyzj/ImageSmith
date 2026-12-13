"""传统云翻译：本地假服务器验证请求形状、签名与失败语义（不需要真 key）。

这些用例跑的是真实 socket：urlencode / header / 签名 / 行数回退都在这里暴露，
比 mock 掉 _request 更接近线上。
"""
from __future__ import annotations

import hashlib
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from imagesmith.translators import registry
from imagesmith.translators.base import get_translator
from imagesmith.translators.cloud import DeepLTranslator


class FakeAPI:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.replies: list[dict] = []
        self.reply_fn = None   # 设置后按请求体计算响应（并发安全；FIFO 有到达序竞态）
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/api"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def push(self, payload: dict) -> None:
        self.replies.append(payload)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length)
                ctype = self.headers.get("content-type") or ""
                if "json" in ctype:
                    body = json.loads(raw.decode("utf-8"))
                else:
                    body = urllib.parse.parse_qs(raw.decode("utf-8"), keep_blank_values=True)
                api.requests.append({"path": self.path,
                                     "headers": {k.lower(): v for k, v in self.headers.items()},
                                     "body": body, "raw": raw.decode("utf-8")})
                payload = (api.reply_fn(body) if api.reply_fn
                           else (api.replies.pop(0) if api.replies else {}))
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # 安静
                pass

        return Handler


@pytest.fixture
def api(monkeypatch):
    srv = FakeAPI()
    monkeypatch.setenv("DEEPL_API_URL", srv.url)
    monkeypatch.setenv("YOUDAO_API_URL", srv.url)
    monkeypatch.setenv("CAIYUN_API_URL", srv.url)
    monkeypatch.setenv("AZURE_TRANSLATOR_ENDPOINT", srv.url)
    yield srv
    srv.close()


def test_deepl_form_and_auth(api, monkeypatch):
    monkeypatch.setenv("DEEPL_AUTH_KEY", "secret:fx")
    api.push({"translations": [{"text": "甲"}, {"text": "乙"}]})
    got = get_translator("deepl").translate(["a", "b"], "ja", "zh")
    assert got == ["甲", "乙"]
    call = api.requests[0]
    assert call["headers"]["authorization"] == "DeepL-Auth-Key secret:fx"
    assert call["body"]["text"] == ["a", "b"]
    assert call["body"]["target_lang"] == ["ZH-HANS"]
    assert call["body"]["source_lang"] == ["JA"]


def test_deepl_endpoint_follows_key_suffix():
    assert DeepLTranslator(key="abc:fx").base_url == "https://api-free.deepl.com/v2/translate"
    assert DeepLTranslator(key="abc").base_url == "https://api.deepl.com/v2/translate"


def test_youdao_signature_and_line_split(api, monkeypatch):
    monkeypatch.setenv("YOUDAO_APP_KEY", "appkey")
    monkeypatch.setenv("YOUDAO_SECRET_KEY", "secret")
    api.push({"errorCode": "0", "translation": ["甲\n乙"]})
    got = get_translator("youdao").translate(["a", "b"], "auto", "zh")
    assert got == ["甲", "乙"]
    body = api.requests[0]["body"]
    q = body["q"][0]
    assert q == "a\nb"
    sign = hashlib.sha256(
        ("appkey" + q + body["salt"][0] + body["curtime"][0] + "secret").encode("utf-8")
    ).hexdigest()
    assert body["sign"][0] == sign
    assert body["signType"] == ["v3"]
    assert body["from"] == ["auto"]
    assert body["to"] == ["zh-CHS"]


def test_youdao_business_error_keeps_original(api, monkeypatch):
    monkeypatch.setenv("YOUDAO_APP_KEY", "appkey")
    monkeypatch.setenv("YOUDAO_SECRET_KEY", "secret")
    api.push({"errorCode": "108", "translation": []})
    api.push({})  # 逐行重发也失败
    api.push({})
    assert get_translator("youdao").translate(["a", "b"], "ja", "zh") == ["", ""]


def test_caiyun_token_header_and_trans_type(api, monkeypatch):
    monkeypatch.setenv("CAIYUN_TOKEN", "tok")
    api.push({"target": ["甲", "乙"]})
    got = get_translator("caiyun").translate(["a", "b"], "ja", "zh-TW")
    assert got == ["甲", "乙"]
    call = api.requests[0]
    assert call["headers"]["x-authorization"] == "token tok"
    assert call["body"]["source"] == ["a", "b"]
    assert call["body"]["trans_type"] == "ja2zh-Hant"
    assert "detect" not in call["body"]


def test_caiyun_auto_sets_detect(api, monkeypatch):
    monkeypatch.setenv("CAIYUN_TOKEN", "tok")
    api.push({"target": ["甲"]})
    assert get_translator("caiyun").translate(["a"], "", "zh") == ["甲"]
    assert api.requests[0]["body"]["detect"] is True
    assert api.requests[0]["body"]["trans_type"] == "auto2zh"


def test_microsoft_query_headers_and_body(api, monkeypatch):
    monkeypatch.setenv("AZURE_TRANSLATOR_KEY", "azkey")
    monkeypatch.setenv("AZURE_TRANSLATOR_REGION", "eastasia")
    api.push([
        {"detectedLanguage": {"language": "ja"}, "translations": [{"text": "甲", "to": "zh-Hans"}]},
        {"detectedLanguage": {"language": "ja"}, "translations": [{"text": "乙", "to": "zh-Hans"}]},
    ])
    got = get_translator("microsoft").translate(["a", "b"], "ja", "zh")
    assert got == ["甲", "乙"]
    call = api.requests[0]
    assert call["path"].startswith("/api/translate?")
    assert "api-version=3.0" in call["path"]
    assert "to=zh-Hans" in call["path"]
    assert "from=ja" in call["path"]
    assert call["headers"]["ocp-apim-subscription-key"] == "azkey"
    assert call["headers"]["ocp-apim-subscription-region"] == "eastasia"
    assert call["body"] == [{"Text": "a"}, {"Text": "b"}]


def test_microsoft_availability(monkeypatch):
    monkeypatch.delenv("AZURE_TRANSLATOR_KEY", raising=False)
    monkeypatch.delenv("AZURE_TRANSLATOR_SUBSCRIPTION_KEY", raising=False)
    ok, reason, _ = registry.available(registry.BY_ID["microsoft"])
    assert not ok and "AZURE_TRANSLATOR_KEY" in reason
    monkeypatch.setenv("AZURE_TRANSLATOR_KEY", "k")
    assert registry.available(registry.BY_ID["microsoft"])[0]


def test_line_mismatch_retries_one_by_one(api, monkeypatch):
    monkeypatch.setenv("DEEPL_AUTH_KEY", "k")
    def reply(body: dict) -> dict:
        texts = body.get("text") or []
        if len(texts) == 2:            # 整批：只回一行 → 触发逐行重发
            return {"translations": [{"text": "整批只回一行"}]}
        return {"translations": [{"text": "甲" if texts[0] == "a" else "乙"}]}
    api.reply_fn = reply
    assert get_translator("deepl").translate(["a", "b"], "ja", "zh") == ["甲", "乙"]
    assert len(api.requests) == 3


def test_cloud_availability(monkeypatch):
    monkeypatch.delenv("DEEPL_AUTH_KEY", raising=False)
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    ok, reason, _ = registry.available(registry.BY_ID["deepl"])
    assert not ok and "DEEPL_AUTH_KEY" in reason
    monkeypatch.setenv("DEEPL_AUTH_KEY", "k")
    assert registry.available(registry.BY_ID["deepl"])[0]

    ok, reason, _ = registry.available(registry.BY_ID["youdao"])
    assert not ok and "YOUDAO_APP_KEY" in reason
    monkeypatch.setenv("YOUDAO_APP_KEY", "a")
    ok, reason, _ = registry.available(registry.BY_ID["youdao"])
    assert not ok and "YOUDAO_SECRET_KEY" in reason
    monkeypatch.setenv("YOUDAO_SECRET_KEY", "s")
    assert registry.available(registry.BY_ID["youdao"])[0]

    ok, reason, _ = registry.available(registry.BY_ID["caiyun"])
    assert not ok and "CAIYUN_TOKEN" in reason

    # Papago 网页接口是非官方接口，默认不出现
    ok, reason, _ = registry.available(registry.BY_ID["papago"])
    assert not ok and "IMAGESMITH_ENABLE_PAPAGO" in reason
    monkeypatch.setenv("IMAGESMITH_ENABLE_PAPAGO", "1")
    assert registry.available(registry.BY_ID["papago"])[0]


def test_capabilities_list_cloud_engines(client, monkeypatch):
    monkeypatch.setenv("DEEPL_AUTH_KEY", "k")
    by_id = {t["id"]: t for t in client.get("/v1/capabilities").json()["translators"]}
    assert by_id["deepl"]["available"]
    assert not by_id["youdao"]["available"]
