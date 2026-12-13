"""错误语义：流式永远 200 + 状态 2；参数错 400；内部失败 500。"""
from __future__ import annotations

import json

import pytest

from conftest import FakePipeline, make_png, parse_frames


def _frames(r):
    assert r.status_code == 200
    return parse_frames(r.content)


def test_stream_bad_image_is_error_frame(client):
    frames = _frames(client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", b"not an image", "image/png")},
    ))
    assert frames == [(2, b"cannot decode image")]


def test_once_bad_image_is_400(client):
    r = client.post("/translate/with-form/image",
                    files={"image": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "invalid_image"
    assert err["type"] == "invalid_request_error"


def test_stream_pipeline_error_is_error_frame(client):
    FakePipeline.fail = RuntimeError("boom")
    frames = _frames(client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
    ))
    assert frames[-1] == (2, b"boom")


def test_once_pipeline_error_is_500(client):
    FakePipeline.fail = RuntimeError("boom")
    r = client.post("/translate/with-form/image",
                    files={"image": ("a.png", make_png(), "image/png")})
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["code"] == "translation_failed"
    assert err["type"] == "server_error"


def test_upload_limit_once(client, monkeypatch):
    from imagesmith.adapters.http import app as appmod

    monkeypatch.setattr(appmod, "MAX_UPLOAD_BYTES", 1024)
    r = client.post("/translate/with-form/image",
                    files={"image": ("a.png", b"x" * 2048, "image/png")})
    assert r.status_code == 400
    assert "too large" in r.json()["error"]["message"]


def test_upload_limit_stream_keeps_200(client, monkeypatch):
    from imagesmith.adapters.http import app as appmod

    monkeypatch.setattr(appmod, "MAX_UPLOAD_BYTES", 1024)
    frames = _frames(client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", b"x" * 2048, "image/png")},
    ))
    assert frames[0][0] == 2 and b"too large" in frames[0][1]


def test_pixel_limit(client, monkeypatch):
    from imagesmith.adapters.http import app as appmod

    monkeypatch.setattr(appmod, "MAX_PIXELS", 10)
    r = client.post("/translate/with-form/image",
                    files={"image": ("a.png", make_png(32, 24), "image/png")})
    assert r.status_code == 400
    assert "too large" in r.json()["error"]["message"]


def test_generations_is_registered_but_unsupported(client):
    r = client.post("/v1/images/generations", json={"prompt": "cat"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_capability"


def test_unknown_config_keys_never_fail(client):
    r = client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps({"who_knows": 1, "translator": "nope"})},
    )
    assert r.status_code == 200
