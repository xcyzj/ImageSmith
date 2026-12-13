"""默认配置就安全：只听本机、/debug 不注册、排队有上限；CORS 默认放开（兼容 ComicRead）。

对应 DESIGN §19「安全模型」的第一层（默认值即安全），不涉及鉴权与 TLS——
那些是"决定对外暴露时"才需要的第二层，不写进单元测试。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from conftest import make_png


def test_host_defaults_to_loopback():
    from imagesmith.config import Config
    from imagesmith.adapters.http.app import serve

    assert Config().host == "127.0.0.1"
    assert inspect.signature(serve).parameters["host"].default == "127.0.0.1"


def test_cors_defaults_to_allow_any_origin(client):
    # 默认 *：ComicRead 这类跑在漫画站页面里的客户端开箱可用，不需要配白名单。
    r = client.get("/healthz", headers={"Origin": "https://manga.example"})
    assert r.headers.get("access-control-allow-origin") == "*"


def test_cors_whitelist_is_exact(make_client):
    # 想收紧时填白名单：只放行列出的 origin，其余不回 ACAO 头。
    c = make_client(cors_origins="http://a.example")
    ok = c.get("/healthz", headers={"Origin": "http://a.example"})
    assert ok.headers.get("access-control-allow-origin") == "http://a.example"
    bad = c.get("/healthz", headers={"Origin": "http://evil.example"})
    assert bad.headers.get("access-control-allow-origin") is None


def test_debug_routes_absent_by_default(client):
    for path in ["/debug/list", "/debug/in/x", "/debug/out/x", "/debug/meta/x"]:
        assert client.get(path).status_code == 404


def test_healthz_reports_security_posture(client):
    body = client.get("/healthz").json()
    assert body["max_queue"] >= 1
    assert body["debug_endpoints"] is False
    assert body["cors_origins"] == ["*"]


def test_queue_cap_rejects_with_503(appmod, make_client):
    from imagesmith.config import Config

    c = make_client(max_queue=1)
    gate = c.app.state.gate
    cfg = Config()
    assert gate.enqueue(appmod._Job(np.zeros((8, 8, 3), np.uint8), cfg)) is True
    # 第二个直接拒绝，而不是无限排队
    assert gate.enqueue(appmod._Job(np.zeros((8, 8, 3), np.uint8), cfg)) is False
    r = c.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": "{}"},
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "queue_full"
