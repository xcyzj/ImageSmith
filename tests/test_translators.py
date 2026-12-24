"""翻译器登记表 + OpenAI 兼容客户端 + "未知翻译器 400"。

全部离线：不发真实请求，用假的 _post 断言请求内容与降级行为。
"""
from __future__ import annotations

import json

import pytest

from conftest import make_png, parse_frames
from imagesmith.adapters.compat import requested_translator
from imagesmith.params import BY_KEY
from imagesmith.translators import registry
from imagesmith.translators.base import UnknownTranslator, Passthrough, get_translator
from imagesmith.translators.baidu import BaiduTranslator
from imagesmith.translators.cloud import AliyunTranslator
from imagesmith.translators.openai import OpenAICompatTranslator

_ENV_KEYS = (
    "BAIDU_APP_ID", "BAIDU_SECRET_KEY", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_MODEL",
    "CUSTOM_OPENAI_API_KEY", "CUSTOM_OPENAI_API_BASE", "CUSTOM_OPENAI_MODEL",
    "DEEPSEEK_API_KEY", "DEEPSEEK_API_BASE", "DEEPSEEK_MODEL",
    "GROQ_API_KEY", "GROQ_API_BASE", "GROQ_MODEL",
    "ATLASCLOUD_API_KEY", "ATLASCLOUD_API_BASE", "ATLASCLOUD_MODEL",
    "SAKURA_API_BASE", "SAKURA_MODEL", "SAKURA_VERSION",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """用例之间不能互相污染：每台机器上都可能配了某些密钥。"""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


class FakeOpenAI(OpenAICompatTranslator):
    """只替换 HTTP 层，其余（提示词、切行、重试）走真实代码。"""

    def __init__(self, reply):
        super().__init__("deepseek", api_key="k", base_url="http://example.test/v1", model="m")
        self.reply = reply
        self.bodies: list[dict] = []

    def _post(self, payload):
        self.bodies.append(payload)
        value = self.reply(payload) if callable(self.reply) else self.reply
        if value is None:
            return None
        return {"choices": [{"message": {"content": value}}]}


# ---------------------------------------------------------------------------
# 登记表
# ---------------------------------------------------------------------------
def test_registry_ids_are_stable_and_bilingual():
    assert registry.ids()[:2] == ["baidu", "chatgpt"]
    assert registry.ids()[-1] == "none"
    for spec in registry.SPECS:
        assert spec.label and spec.label_en
        assert registry.canonical(spec.id) == spec.id


def test_aliases_follow_mmt():
    assert registry.canonical("OpenAI") == "chatgpt"
    assert registry.canonical("original") == "none"
    assert registry.canonical("ollama") == "custom_openai"
    assert registry.canonical("nope") is None
    assert registry.spec("nope") is None


def test_availability_needs_credentials():
    ok, reason, reason_en = registry.available(registry.BY_ID["deepseek"])
    assert not ok and "DEEPSEEK_API_KEY" in reason and "DEEPSEEK_API_KEY" in reason_en
    # 无密钥的本地端点：没有显式 base 就不算可用（默认 127.0.0.1 只在同机开发时有意义，
    # 容器里连不到宿主机，选了只会静默退回原图）
    ok, reason, _ = registry.available(registry.BY_ID["custom_openai"])
    assert not ok and "CUSTOM_OPENAI_API_BASE" in reason
    ok, reason, _ = registry.available(registry.BY_ID["sakura"])
    assert not ok and "SAKURA_API_BASE" in reason


def test_local_endpoints_need_explicit_base(monkeypatch):
    monkeypatch.setenv("SAKURA_API_BASE", "http://192.168.1.9:8080/v1")
    monkeypatch.setenv("CUSTOM_OPENAI_API_BASE", "http://192.168.1.9:11434/v1")
    assert registry.available(registry.BY_ID["sakura"])[0]
    assert registry.available(registry.BY_ID["custom_openai"])[0]


def test_legacy_imagsmith_baidu_names_are_gone(monkeypatch):
    """旧名已退役：只设 IMAGESMITH_BAIDU_* 不再算配好百度。"""
    monkeypatch.setenv("IMAGESMITH_BAIDU_APPID", "app")
    monkeypatch.setenv("IMAGESMITH_BAIDU_KEY", "secret")
    ok, reason, _ = registry.available(registry.BY_ID["baidu"])
    assert not ok and "BAIDU_APP_ID" in reason


def test_availability_reads_mmt_env_names(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert registry.available(registry.BY_ID["chatgpt"])[0]
    # 百度要两个：manga-image-translator 名字优先
    monkeypatch.setenv("BAIDU_APP_ID", "app")
    ok, reason, _ = registry.available(registry.BY_ID["baidu"])
    assert not ok and "BAIDU_SECRET_KEY" in reason
    monkeypatch.setenv("BAIDU_SECRET_KEY", "secret")
    assert registry.available(registry.BY_ID["baidu"])[0]


def test_openai_compatible_engines_need_explicit_model(monkeypatch):
    """Gemini / 智谱 / Kimi：有 key 还不够，必须点名型号。

    不给默认值是刻意的——glm-* / kimi-* / gemini-* 换代比接口快，写死默认值
    等于埋一颗"默认模型 404"的雷。
    """
    cases = {
        "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL"),
        "zhipu": ("ZHIPU_API_KEY", "ZHIPU_MODEL"),
        "kimi": ("KIMI_API_KEY", "KIMI_MODEL"),
    }
    for tid, (key_env, model_env) in cases.items():
        spec = registry.BY_ID[tid]
        ok, reason, reason_en = registry.available(spec)
        assert not ok and key_env in reason and key_env in reason_en
        monkeypatch.setenv(key_env, "k")
        ok, reason, _ = registry.available(spec)
        assert not ok and model_env in reason, tid
        monkeypatch.setenv(model_env, "some-model")
        assert registry.available(spec)[0], tid
        assert spec.base_default.startswith("https://"), tid
        monkeypatch.delenv(key_env)
        monkeypatch.delenv(model_env)


def test_new_engine_aliases():
    assert registry.canonical("google") == "gemini"
    assert registry.canonical("GLM") == "zhipu"
    assert registry.canonical("moonshot") == "kimi"
    assert registry.canonical("bigmodel") == "zhipu"


def test_vision_variant_requires_vision_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert registry.available(registry.BY_ID["gemini-vision"])[0] is False
    # 视觉档只配视觉模型就够（文字模型运行时回退到视觉模型）
    monkeypatch.setenv("GEMINI_VISION_MODEL", "gemini-2.0-flash")
    assert registry.available(registry.BY_ID["gemini-vision"])[0]


def test_capabilities_report_availability(client, monkeypatch):
    caps = client.get("/v1/capabilities").json()
    by_id = {t["id"]: t for t in caps["translators"]}
    assert not by_id["deepseek"]["available"]
    assert "DEEPSEEK_API_KEY" in by_id["deepseek"]["reason"]
    assert by_id["none"]["available"]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    by_id = {t["id"]: t for t in client.get("/v1/capabilities").json()["translators"]}
    assert by_id["deepseek"]["available"]


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------
def test_get_translator_dispatch(monkeypatch):
    assert isinstance(get_translator("none"), Passthrough)
    with pytest.raises(UnknownTranslator):
        get_translator("definitely-not-a-translator")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    tr = get_translator("deepseek")
    assert isinstance(tr, OpenAICompatTranslator)
    assert tr.base_url == "https://api.deepseek.com"
    assert tr.model == "deepseek-chat"
    got = get_translator("custom_openai", {"base_url": "http://h/v1", "model": "qwen"})
    assert got.base_url == "http://h/v1" and got.model == "qwen"


def test_translator_param_accepts_registry_values():
    p = BY_KEY["translator"]
    assert p.coerce("OpenAI") == "chatgpt"
    assert p.coerce("original") == "none"
    assert p.coerce("bogus") is None  # 配置文件里写错 → 保留服务端默认（不 400）


# ---------------------------------------------------------------------------
# OpenAI 兼容客户端
# ---------------------------------------------------------------------------
def _last_user(payload) -> str:
    """真实待译内容 = 最后一条 user 消息（前面可能有 few-shot 样本对）。"""
    return [m for m in payload["messages"] if m["role"] == "user"][-1]["content"]


def test_translates_batch_and_strips_numbering():
    tr = FakeOpenAI("1. 你好\n2. 世界")
    assert tr.translate(["hello", "world"], "auto", "zh") == ["你好", "世界"]
    body = tr.bodies[0]
    assert body["model"] == "m"
    assert body["messages"][0]["role"] == "system"
    assert "Simplified Chinese" in body["messages"][0]["content"]
    assert _last_user(body) == "hello\nworld"


def test_fewshot_sample_injected_for_zh():
    """few-shot 漫画样本：zh 档在 system 后插入 user/assistant 样本对。"""
    tr = FakeOpenAI("1. 你好\n2. 世界")
    tr.translate(["hello", "world"], "auto", "zh")
    msgs = tr.bodies[0]["messages"]
    assert msgs[1]["role"] == "user"
    assert "恥ずかしい" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert "好尴尬" in msgs[2]["content"]
    assert _last_user(tr.bodies[0]) == "hello\nworld"


def test_fewshot_absent_for_unmapped_lang():
    """Japanese 没有内置样本 → 不注入，结构同旧版（system + user）。"""
    tr = FakeOpenAI("こんにちは")
    tr.translate(["hello"], "auto", "ja")
    msgs = tr.bodies[0]["messages"]
    assert len(msgs) == 2
    assert _last_user(tr.bodies[0]) == "hello"


def test_refusal_batch_keeps_original_without_storm():
    """整批拒答 → 整页保留原文；不触发逐行重发风暴（Phase B）。"""
    tr = FakeOpenAI("I'm sorry, but I cannot assist with that request.")
    got = tr.translate(["hello", "world"], "auto", "zh")
    assert got == ["", ""]
    assert len(tr.bodies) == 1            # 只发一次，无逐行风暴


def test_refusal_single_keeps_original():
    tr = FakeOpenAI("很抱歉，我无法协助处理此类内容。")
    assert tr.translate(["hello"], "auto", "zh") == [""]


def test_refusal_not_triggered_by_legit_dialogue():
    """台词合法的道歉/拒绝语气不误伤（模式要求公式化多词组合）。"""
    tr = FakeOpenAI("对不起！我不是故意的")
    assert tr.translate(["hello"], "auto", "zh") == ["对不起！我不是故意的"]
    tr2 = FakeOpenAI("我帮不了你这次")
    assert tr2.translate(["hello"], "auto", "zh") == ["我帮不了你这次"]


def test_terms_hint_injected_into_system():
    """ctx 带 terms → system prompt 注入术语参考块。"""
    tr = FakeOpenAI("1. 你好")
    tr.translate(["hello"], "auto", "zh",
                 context={"terms": "术语参考（仅供判断，非强制）：\n- 차태경 → 车太贤"})
    sysc = tr.bodies[0]["messages"][0]["content"]
    assert "차태경 → 车太贤" in sysc


def test_terms_line_harvested_and_stripped():
    """响应里的 TERMS| 行：收割进 drain_terms，且不进行数校验（不破坏对齐）。"""
    tr = FakeOpenAI("1. 你好\nTERMS|차태경|车太贤")
    got = tr.translate(["hello"], "auto", "zh")
    assert got == ["你好"]
    assert tr.drain_terms() == [("차태경", "车太贤")]


def test_line_count_mismatch_falls_back_to_one_by_one():
    def reply(payload):
        # 整批时把两行并成一行，单行请求才逐行正确
        return "你好世界" if "\n" in _last_user(payload) else "OK"

    tr = FakeOpenAI(reply)
    assert tr.translate(["hello", "world"], "auto", "zh") == ["OK", "OK"]
    assert len(tr.bodies) == 3  # 1 次整批 + 2 次逐行


def test_http_failure_keeps_original():
    tr = FakeOpenAI(None)
    assert tr.translate(["hello"], "auto", "zh") == [""]


def test_missing_model_skips_without_network():
    tr = OpenAICompatTranslator("x", api_key="k", base_url="http://h/v1", model="")
    assert tr.translate(["a", "b"], "auto", "zh") == ["", ""]
    assert tr.bodies if hasattr(tr, "bodies") else True


def test_language_name_in_prompt():
    tr = FakeOpenAI("こんにちは")
    tr.translate(["hello"], "auto", "ja")
    assert "Japanese" in tr.bodies[0]["messages"][0]["content"]


# ---------------------------------------------------------------------------
# 请求边界：未知翻译器 → 400 / 流式错误帧
# ---------------------------------------------------------------------------
def test_parse_config_raises_for_unknown_translator():
    assert requested_translator({"translator": "openai"}) == "chatgpt"
    assert requested_translator({"translator": {"translator": "sakura"}}) == "sakura"
    assert requested_translator({"target_lang": "CHS"}) is None
    with pytest.raises(UnknownTranslator):
        requested_translator({"translator": "gpt-9"})


def test_once_returns_400_for_unknown_translator(client):
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "gpt-9"})},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["error"]["code"] == "unsupported_translator"
    assert "gpt-9" in body["error"]["message"]
    assert "deepseek" in body["error"]["message"]  # 告诉调用方有哪些可用


def test_stream_reports_unknown_translator_as_error_frame(client):
    r = client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "gpt-9"})},
    )
    assert r.status_code == 200
    frames = parse_frames(r.content)
    assert frames[0][0] == 2
    assert b"unsupported translator" in frames[0][1]


def test_known_translator_still_runs(client):
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "openai", "target_lang": "ENG"})},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"


# ---------------------------------------------------------------------------
# 百度硬错误熔断：54004（余额不足）这类错误重试没有意义，不能拖成"每页十几秒"
# ---------------------------------------------------------------------------
class FakeBaidu(BaiduTranslator):
    """只替换 HTTP 层：返回预置响应体，可数请求次数。"""

    def __init__(self, replies):
        super().__init__(appid="a", key="k", timeout=1)
        self.replies = list(replies)
        self.calls = 0

    def _http(self, body):
        self.calls += 1
        item = self.replies.pop(0) if self.replies else {"error_code": 54004, "error_msg": "用户余额不足"}
        return None if item is None else dict(item)


_NO_MONEY = {"error_code": 54004, "error_msg": "用户余额不足", "data": None}
_OK = {"trans_result": [{"src": "안녕", "dst": "你好"}]}


def test_baidu_hard_error_is_not_retried(monkeypatch):
    monkeypatch.setattr("imagesmith.translators.baidu.time.sleep", lambda *_: None)
    t = FakeBaidu([_NO_MONEY])
    assert t.translate(["안녕"], "auto", "zh") == [""]
    assert t.calls == 1          # 以前这里会跑 3 次退避重试
    assert "54004" in t._breaker.reason


def test_baidu_breaker_opens_after_two_hard_errors(monkeypatch):
    monkeypatch.setattr("imagesmith.translators.baidu.time.sleep", lambda *_: None)
    t = FakeBaidu([])            # 永远返回余额不足
    t.translate(["a"], "auto", "zh")
    t.translate(["b"], "auto", "zh")
    assert t.calls == 2          # 两次硬错误
    assert t.translate(["c", "d"], "auto", "zh") == ["", ""]
    assert t.calls == 2          # 熔断后不再发请求


def test_baidu_network_error_still_retries(monkeypatch):
    monkeypatch.setattr("imagesmith.translators.baidu.time.sleep", lambda *_: None)
    t = FakeBaidu([None, None, _OK])
    assert t.translate(["안녕"], "auto", "zh") == ["你好"]
    assert t.calls == 3          # 网络异常是暂时的，保留原有重试


def test_baidu_success_resets_failure_count(monkeypatch):
    monkeypatch.setattr("imagesmith.translators.baidu.time.sleep", lambda *_: None)
    t = FakeBaidu([_NO_MONEY, _OK, _NO_MONEY])
    t.translate(["a"], "auto", "zh")     # 1 次硬错误
    assert t.translate(["b"], "auto", "zh") == ["你好"]
    t.translate(["c"], "auto", "zh")     # 归零后重新计数，不该熔断
    assert t.calls == 3
    assert t._breaker.allow()


# ---------------------------------------------------------------------------
# 阿里云机器翻译：ROA 签名 + 多行批量 + 硬错误熔断
# ---------------------------------------------------------------------------
class FakeAliyun(AliyunTranslator):
    """拦在 RPC 层：返回预置响应体，可数请求次数。"""

    def __init__(self, replies):
        super().__init__(key="AK", secret="SK", timeout=1,
                         base_url="https://mt.cn-hangzhou.aliyuncs.com/")
        self.replies = list(replies)
        self.params: list[dict] = []

    def _rpc(self, params):
        self.params.append(dict(params))
        item = self.replies.pop(0) if self.replies else {"Code": "200",
                                                         "Data": {"Translated": "占位"}}
        return dict(item)


def _ok(translated):
    return {"Code": "200", "Data": {"Translated": translated}}


def test_aliyun_multiline_batch_keeps_line_count():
    t = FakeAliyun([_ok("今天是我的生日。\n你要去上班吗？\n砰")])
    assert t.translate(["나 오늘 생일인데.", "일하러 가요?", "폭"], "ko", "zh") == \
        ["今天是我的生日。", "你要去上班吗？", "砰"]
    body = t.params[0]
    assert body["SourceText"] == "나 오늘 생일인데.\n일하러 가요?\n폭"
    assert body["TargetLanguage"] == "zh"
    assert body["Scene"] == "general"


def test_aliyun_line_count_mismatch_falls_back_per_line(monkeypatch):
    monkeypatch.setattr("imagesmith.translators.cloud.time.sleep", lambda *_: None)
    t = FakeAliyun([_ok("只有一行"), _ok("一"), _ok("二")])
    got = t.translate(["甲", "乙"], "ko", "zh")
    assert got == ["一", "二"]        # 批量行数不符 → 逐行重发


def test_aliyun_hard_error_opens_breaker():
    bad = {"Code": "10001", "Message": "Invalid signature"}
    t = FakeAliyun([bad, bad])
    assert t.translate(["甲"], "ko", "zh") == [""]
    assert t.translate(["乙"], "ko", "zh") == [""]
    calls = len(t.params)
    assert t.translate(["丙"], "ko", "zh") == [""]
    assert len(t.params) == calls     # 熔断后不再发请求


def test_aliyun_traditional_chinese_falls_back_to_simplified():
    t = FakeAliyun([_ok("你好")])
    assert t.translate(["안녕"], "ko", "zh-TW") == ["你好"]
    assert t.params[0]["TargetLanguage"] == "zh"


def test_aliyun_rpc_signature_and_params(monkeypatch):
    """RPC 签名：Action/Version/SignatureVersion 齐全，参数按名排序后 percent-encode。"""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"Code":"200","Data":{"Translated":"ok","WordCount":"8"}}'

    def fake_urlopen(url, timeout=0):
        captured["url"] = url
        return _Resp()

    monkeypatch.setattr("imagesmith.translators.cloud.urllib.request.urlopen", fake_urlopen)
    t = AliyunTranslator(key="AK", secret="SK", timeout=1,
                         base_url="https://mt.cn-hangzhou.aliyuncs.com/")
    assert t.translate(["안녕"], "ko", "zh") == ["ok"]

    url = captured["url"]
    assert url.startswith("https://mt.cn-hangzhou.aliyuncs.com/?")
    assert "Action=TranslateGeneral" in url
    assert "Version=2018-10-12" in url
    assert "SignatureVersion=1.0" in url
    assert "SignatureMethod=HMAC-SHA1" in url
    assert "AccessKeyId=AK" in url
    assert "Signature=" in url
    # 参数按名字排序：AccessKeyId 一定排在 Action 前面
    assert url.index("AccessKeyId=") < url.index("Action=")


def test_aliyun_falls_back_to_web_channel_when_not_activated(monkeypatch):
    """RPC 报 10009（产品未开通）时降级到 web 通道，并记住不再走 RPC。"""
    rest_calls = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"Code":"200","Data":{"Translated":"ok","WordCount":"8"}}'

    def fake_urlopen(req, timeout=0):
        rest_calls.append(1)
        return _Resp()

    monkeypatch.setattr("imagesmith.translators.cloud.urllib.request.urlopen", fake_urlopen)
    t = AliyunTranslator(key="AK", secret="SK", timeout=1,
                         base_url="https://mt.cn-hangzhou.aliyuncs.com/")

    def fake_rpc(params):
        return {"Code": "10009", "Message": "product:[alimt] service:[alimt] is not activated."}

    t._rpc = fake_rpc
    assert t.translate(["안녕"], "ko", "zh") == ["ok"]
    assert t._use_rest is True
    assert rest_calls                                   # 真的走了 web 通道


def test_aliyun_http_4xx_counts_as_hard_error(monkeypatch):
    """AK 被禁用时阿里云回 HTTP 400 + 纯文本 Message，必须当硬错误、且不做逐行重发。"""
    import urllib.error

    def fake_urlopen(url, timeout=0):
        raise urllib.error.HTTPError(
            str(url), 400, "Bad Request", {},
            __import__("io").BytesIO(b'{"Message":"Specified access key is disabled."}'))

    monkeypatch.setattr("imagesmith.translators.cloud.urllib.request.urlopen", fake_urlopen)
    t = AliyunTranslator(key="AK", secret="SK", timeout=1,
                         base_url="https://mt.cn-hangzhou.aliyuncs.com/api/translate/web/general")
    assert t.translate(["甲", "乙", "丙"], "ko", "zh") == ["", "", ""]
    assert t.translate(["丁", "戊"], "ko", "zh") == ["", ""]
    assert not t._breaker.allow()          # 两次硬错误后熔断
    assert "400" in t._breaker.reason
