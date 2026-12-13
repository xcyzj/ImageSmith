"""视觉：翻译器两条档位（纯文本 / 看图）+ 请求级 vision 覆盖。

语义（2026-11-10 改版，用户要求"两条都要能选"）：
* "deepseek" 默认纯文本，即使配了 VISION_MODEL 也不自动发图——否则两条档位
  一模一样，用户就没法选纯文本了；
* "deepseek-vision" 强制看图；没配 VISION_MODEL 时这条档位不可用（400 /
  页面隐藏），绝不静默退回文本；
* 请求里显式 vision=true/false 覆盖档位（纯文本档想临时看图可以显式发）。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import make_png, parse_frames
from imagesmith.adapters.compat import parse_config
from imagesmith.config import Config
from imagesmith.translators import registry
from imagesmith.translators.base import UnsupportedVision, get_translator, resolve_vision
from imagesmith.translators.openai import OpenAICompatTranslator

_VISION_ENVS = (
    "IMAGESMITH_DEEPSEEK_VISION_MODEL", "DEEPSEEK_VISION_MODEL",
    "IMAGESMITH_CHATGPT_VISION_MODEL", "OPENAI_VISION_MODEL",
    "IMAGESMITH_VISION_MAX_EDGE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _VISION_ENVS:
        monkeypatch.delenv(key, raising=False)


class FakeVision(OpenAICompatTranslator):
    """只替换 HTTP 层：视觉批与文本批都记下来，方便断言请求体。"""

    def __init__(self, reply=None):
        super().__init__("deepseek", api_key="k", base_url="http://example.test/v1",
                         model="text-model", vision_model="vision-model", vision=True)
        self.bodies: list[dict] = []
        self.reply = reply or (lambda payload: "1|你好")

    def _post(self, payload):
        self.bodies.append(payload)
        value = self.reply(payload)
        if value is None:
            return None
        return {"choices": [{"message": {"content": value}}]}


# ---------------------------------------------------------------------------
# resolve_vision：三态
# ---------------------------------------------------------------------------
def test_no_vision_model_means_text_only():
    cfg = Config()
    cfg.translator = "deepseek"
    assert resolve_vision(cfg) is False


def test_explicit_vision_without_model_raises():
    cfg = Config()
    cfg.translator = "deepseek"
    cfg.vision = True
    with pytest.raises(UnsupportedVision) as exc:
        resolve_vision(cfg)
    assert "IMAGESMITH_DEEPSEEK_VISION_MODEL" in str(exc.value)


def test_plain_translator_stays_text_even_with_vision_model(monkeypatch):
    """配了视觉模型也不改变 deepseek 档的默认：纯文本档就该只发文字。"""
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_VISION_MODEL", "vision-x")
    cfg = Config()
    cfg.translator = "deepseek"
    assert resolve_vision(cfg) is False
    cfg.vision = True
    assert resolve_vision(cfg) is True   # 显式要图 → 发图（模型已配）
    cfg.vision = False
    assert resolve_vision(cfg) is False


def test_vision_variant_forces_vision(monkeypatch):
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_VISION_MODEL", "vision-x")
    cfg = Config()
    cfg.translator = "deepseek-vision"
    assert resolve_vision(cfg) is True
    cfg.vision = False                    # 显式关视觉 → 关（档位不劫持用户意图）
    assert resolve_vision(cfg) is False


def test_vision_variant_without_model_is_not_a_silent_fallback():
    cfg = Config()
    cfg.translator = "deepseek-vision"
    with pytest.raises(UnsupportedVision) as exc:
        resolve_vision(cfg)
    assert "IMAGESMITH_DEEPSEEK_VISION_MODEL" in str(exc.value)
    with pytest.raises(UnsupportedVision):
        get_translator("deepseek-vision", vision=True)


def test_unprefixed_alias_also_works(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_VISION_MODEL", "vision-x")
    assert registry.vision_model(registry.BY_ID["deepseek"]) == "vision-x"


def test_vision_is_rejected_for_non_openai_translators(monkeypatch):
    monkeypatch.setenv("IMAGESMITH_BAIDU_APPID", "a")
    cfg = Config()
    cfg.translator = "baidu"
    cfg.vision = True
    with pytest.raises(UnsupportedVision):
        resolve_vision(cfg)
    with pytest.raises(UnsupportedVision):
        get_translator("baidu", vision=True)


def test_vision_edge_is_clamped(monkeypatch):
    monkeypatch.setenv("IMAGESMITH_VISION_MAX_EDGE", "99999")
    assert registry.vision_edge() == 2048
    monkeypatch.setenv("IMAGESMITH_VISION_MAX_EDGE", "not-a-number")
    assert registry.vision_edge() == 1024


# ---------------------------------------------------------------------------
# capabilities
# ---------------------------------------------------------------------------
def test_capabilities_expose_two_deepseek_variants(client, monkeypatch):
    by_id = {t["id"]: t for t in client.get("/v1/capabilities").json()["translators"]}
    # 两条档位始终在（页面按 available 隐藏），结构不随环境变量变化
    assert by_id["deepseek"]["vision_forced"] is False
    assert by_id["deepseek-vision"]["vision_forced"] is True
    assert by_id["deepseek-vision"]["available"] is False
    assert "IMAGESMITH_DEEPSEEK_VISION_MODEL" in by_id["deepseek-vision"]["reason"]

    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_VISION_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    by_id = {t["id"]: t for t in client.get("/v1/capabilities").json()["translators"]}
    assert by_id["deepseek"]["vision"] is True
    assert by_id["deepseek"]["vision_model"] == "deepseek-flash"
    assert by_id["deepseek-vision"]["available"] is True
    assert by_id["deepseek-vision"]["vision_model"] == "deepseek-flash"


# ---------------------------------------------------------------------------
# 请求边界：400 / 流式错误帧
# ---------------------------------------------------------------------------
def test_once_returns_400_when_vision_requested_without_model(client):
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "deepseek", "vision": True})},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["error"]["code"] == "unsupported_vision"
    assert "IMAGESMITH_DEEPSEEK_VISION_MODEL" in body["error"]["message"]


def test_stream_reports_unsupported_vision_as_error_frame(client):
    r = client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "deepseek", "vision": True})},
    )
    assert r.status_code == 200
    frames = parse_frames(r.content)
    assert frames[0][0] == 2
    assert b"vision" in frames[0][1]


def test_vision_config_is_accepted_when_model_exists(client, monkeypatch):
    """配了模型后同一请求不再 400（FakePipeline 不需要真的翻译）。"""
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_VISION_MODEL", "deepseek-flash")
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "deepseek", "vision": True})},
    )
    assert r.status_code == 200
    # 视觉档本身在没配模型时就是 400，配了就 200
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "deepseek-vision"})},
    )
    assert r.status_code == 200


def test_vision_variant_without_model_returns_400(client):
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"translator": "deepseek-vision"})},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_vision"


# ---------------------------------------------------------------------------
# 请求体：带上图片与视觉模型 id
# ---------------------------------------------------------------------------
def test_vision_request_carries_image_and_model():
    tr = FakeVision(lambda payload: "1|你好\n2|世界")
    image = np.full((60, 40, 3), 200, np.uint8)
    got = tr.translate(["hello", "world"], "auto", "zh", context={"image": image})
    assert got == ["你好", "世界"]
    vision = tr.bodies[0]
    assert vision["model"] == "vision-model"
    # few-shot 样本对（zh 档）在前面；多模态消息是最后一条 user
    parts = [m for m in vision["messages"] if m["role"] == "user"][-1]["content"]
    assert parts[0]["type"] == "text" and "1|hello" in parts[0]["text"]
    assert "恥ずかしい" in vision["messages"][1]["content"]   # few-shot 样本对就位
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_vision_terms_injected_and_harvested():
    """术语提示注入 system；响应里的 TERMS| 行收割进 drain，不进译文。"""
    tr = FakeVision(lambda payload: "1|你好\n2|世界\nTERMS|차태경|车太贤")
    image = np.full((60, 40, 3), 200, np.uint8)
    got = tr.translate(["hello", "world"], "auto", "zh",
                       context={"image": image,
                                "terms": "术语参考（仅供判断，非强制）：\n- 차태경 → 车太贤"})
    assert got == ["你好", "世界"]
    assert tr.drain_terms() == [("차태경", "车太贤")]
    sysc = tr.bodies[0]["messages"][0]["content"]
    assert "术语参考" in sysc and "차태경 → 车太贤" in sysc


def test_vision_parses_numbered_reply():
    tr = FakeVision(lambda payload: "1|第一行")
    got = tr.translate(["hello"], "auto", "zh",
                       context={"image": np.zeros((20, 20, 3), np.uint8)})
    assert got == ["第一行"]
    assert len(tr.bodies) == 1  # 一次视觉请求解决，不退回文本


def test_vision_falls_back_to_text_on_numbering_mismatch():
    tr = FakeVision(lambda payload: "没有编号的回复")
    got = tr.translate(["hello"], "auto", "zh",
                       context={"image": np.zeros((20, 20, 3), np.uint8)})
    assert got == ["没有编号的回复"]  # 退回文本，仍保住这一行
    assert len(tr.bodies) == 2
    assert "image_url" not in json.dumps(tr.bodies[1])


def test_text_mode_has_no_image():
    tr = FakeVision()
    tr.vision = False
    tr.translate(["hello"], "auto", "zh", context={"image": np.zeros((20, 20, 3), np.uint8)})
    assert "image_url" not in json.dumps(tr.bodies[0])


# ---------------------------------------------------------------------------
# 兼容层：区分「没发」与「发 false」
# ---------------------------------------------------------------------------
def test_compat_reads_vision_tri_state():
    overrides, _ = parse_config({"translator": "deepseek", "vision": True})
    assert overrides["vision"] is True
    overrides, _ = parse_config({"translator": "deepseek", "vision": "false"})
    assert overrides["vision"] is False
    overrides, _ = parse_config({"translator": "deepseek", "use_vision": 0})
    assert overrides["vision"] is False
    overrides, _ = parse_config({"translator": {"translator": "deepseek", "vision": True}})
    assert overrides["vision"] is True
    overrides, _ = parse_config({"translator": "deepseek"})
    assert "vision" not in overrides


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# EXTRA_JSON: vendor-specific request fields
# ---------------------------------------------------------------------------
def test_thinking_is_off_by_default_for_every_vendor(monkeypatch):
    """思考默认关闭：所有 OpenAI 兼容厂商统一发 thinking disabled。

    不做厂商表——DeepSeek 的 deepseek-flash 默认 high（一页多 4–7s），
    但代码里只有一处默认值，配置层（registry.extra）不掺和。
    """
    monkeypatch.delenv("IMAGESMITH_DEEPSEEK_EXTRA_JSON", raising=False)
    monkeypatch.delenv("IMAGESMITH_TRANSLATOR_EXTRA_JSON", raising=False)
    for tid in ("deepseek", "groq", "openai", "custom_openai"):
        conf = registry.configure(registry.spec(tid))
        assert conf["extra"] == {}
        tr = OpenAICompatTranslator(tid, api_key="k", base_url="http://x/v1",
                                    model="m", extra=conf["extra"])
        body = tr._payload({"model": "m", "temperature": 0.2})
        assert body["thinking"] == {"type": "disabled"}
        assert body["temperature"] == 0.2


def test_payload_can_drop_thinking_with_null(monkeypatch):
    """EXTRA_JSON 里写 null = 从请求体删掉这个键（给不认 thinking 的网关用）。"""
    monkeypatch.setenv("IMAGESMITH_GROQ_EXTRA_JSON", '{"thinking": null}')
    conf = registry.configure(registry.spec("groq"))
    tr = OpenAICompatTranslator("groq", api_key="k", base_url="http://x/v1",
                                model="m", extra=conf["extra"])
    body = tr._payload({"model": "m"})
    assert "thinking" not in body


def test_extra_json_can_turn_thinking_back_on(monkeypatch):
    """默认关 != 不给开；EXTRA_JSON 覆盖同名键就能开回来。"""
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_EXTRA_JSON",
                       '{"thinking": {"type": "enabled"}, "top_p": 0.9}')
    conf = registry.configure(registry.spec("deepseek"))
    assert conf["extra"] == {"thinking": {"type": "enabled"}, "top_p": 0.9}


def test_extra_json_is_merged_into_request_body(monkeypatch):
    monkeypatch.setenv("IMAGESMITH_DEEPSEEK_EXTRA_JSON",
                       '{"thinking": {"type": "disabled"}}')
    conf = registry.configure(registry.spec("deepseek"))
    assert conf["extra"] == {"thinking": {"type": "disabled"}}
    tr = OpenAICompatTranslator("deepseek", api_key="k",
                                base_url="http://example.test/v1",
                                model="text-model", extra=conf["extra"])
    body = tr._payload({"model": "text-model", "temperature": 0.2})
    assert body["thinking"] == {"type": "disabled"}
    assert body["model"] == "text-model"      # 我们的默认字段还在
    assert body["temperature"] == 0.2


def test_gateway_rejecting_thinking_is_retried_without_it(monkeypatch):
    """有的网关不认 thinking（OpenAI 官方就报 Unrecognized argument）。

    这时不该整页保留原文：去掉字段当场重发一次，并记住别再带。
    """
    import io
    import json
    import urllib.error
    import urllib.request

    seen: list[bool] = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data)
        seen.append("thinking" in body)
        if "thinking" in body:
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {},
                io.BytesIO(b'{"error":{"message":"Unrecognized request argument '
                           b'supplied: thinking"}}'))
        return _Resp(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    tr = OpenAICompatTranslator("openai", api_key="k",
                                base_url="http://x/v1", model="m")
    assert tr._post({"model": "m"}) is not None
    assert seen == [True, False]          # 第二次请求没带 thinking
    assert tr._no_thinking is True
    assert tr._post({"model": "m"}) is not None
    assert seen == [True, False, False]   # 后续请求也不带


def test_extra_json_falls_back_to_global_and_ignores_garbage(monkeypatch):
    monkeypatch.setenv("IMAGESMITH_TRANSLATOR_EXTRA_JSON", '{"temperature": 0}')
    assert registry.configure(registry.spec("groq"))["extra"] == {"temperature": 0}

    monkeypatch.setenv("IMAGESMITH_GROQ_EXTRA_JSON", "not json")
    assert registry.configure(registry.spec("groq"))["extra"] == {}

    monkeypatch.setenv("IMAGESMITH_GROQ_EXTRA_JSON", "[1, 2]")
    assert registry.configure(registry.spec("groq"))["extra"] == {}
