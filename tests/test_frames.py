"""帧流 / 一次性 / OpenAI 三个入口的协议形状。"""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest

from conftest import FakePipeline, make_png, parse_frames

REAL_CONFIG = {
    "translator": {"translator": "baidu", "target_lang": "CHS"},
    "detector": {"detector": "default", "detection_size": 1024},
    "ocr": {"ocr": "48px"},
    "inpainter": {"inpainter": "default", "inpainting_size": 1024},
    "kernel_size": 3,
    "mask_dilation_offset": 20,
    "box_threshold": 0.8,
    "unclip_ratio": 2.3,
}


def test_stream_emits_all_stages_then_result(client):
    r = client.post(
        "/translate/with-image/image/stream" if False else "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps(REAL_CONFIG)},
    )
    assert r.status_code == 200
    frames = parse_frames(r.content)

    # 第一帧固定是 detection（前端拿它决定显示哪一步）
    assert frames[0] == (1, b"detection")
    stages = [p.decode() for s, p in frames if s == 1]
    assert stages == list(FakePipeline.stages)
    assert frames[-1][0] == 0
    out = cv2.imdecode(np.frombuffer(frames[-1][1], np.uint8), cv2.IMREAD_COLOR)
    assert out is not None and out.shape[:2] == (24, 32)


def test_stream_result_is_png(client):
    r = client.post(
        "/translate/with-form/image/stream",
        files={"image": ("a.png", make_png(), "image/png")},
    )
    frames = parse_frames(r.content)
    assert frames[-1][0] == 0
    assert frames[-1][1][:8] == b"\x89PNG\r\n\x1a\n"


def test_once_returns_png(client):
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"config": json.dumps(REAL_CONFIG)},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/png")
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert out is not None


def test_openai_edits_b64(client):
    r = client.post(
        "/v1/images/edits",
        files={"image": ("a.png", make_png(), "image/png")},
        data={"prompt": "translate to English", "response_format": "b64_json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["data"] and "b64_json" in body["data"][0]
    raw = base64.b64decode(body["data"][0]["b64_json"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_openai_prompt_language_hint(make_client):
    c = make_client()
    c.post("/v1/images/edits",
           files={"image": ("a.png", make_png(), "image/png")},
           data={"prompt": "please translate to Japanese"})
    assert FakePipeline.calls[-1].target_lang == "ja"


def test_healthz_reports_queue(client):
    body = client.get("/healthz").json()
    assert body["ok"] is True
    assert body["queue"] == {"active": 0, "waiting": 0, "limit": 1}
    assert "uptime_s" in body
