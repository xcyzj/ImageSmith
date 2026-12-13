"""测试夹具：全部离线跑，不加载模型、不访问百度。

用 FakePipeline 替换内核管线，只验证"服务端协议 + 执行路径 + 兼容层"这三层。
真实的检测/OCR/擦字质量由 out/ 下的端到端跑图负责，不进单元测试（模型太大）。
"""
from __future__ import annotations

import json
import struct
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_png(w: int = 32, h: int = 24, value: int = 255) -> bytes:
    img = np.full((h, w, 3), value, np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def parse_frames(data: bytes) -> list[tuple[int, bytes]]:
    """1 字节状态 + 4 字节大端长度 + 载荷。"""
    out: list[tuple[int, bytes]] = []
    i = 0
    while i < len(data):
        assert i + 5 <= len(data), f"truncated frame header at {i}"
        status = data[i]
        (n,) = struct.unpack(">I", data[i + 1:i + 5])
        assert i + 5 + n <= len(data), f"truncated frame payload at {i}"
        out.append((status, data[i + 5:i + 5 + n]))
        i += 5 + n
    return out


class FakePipeline:
    """内核替身：按真实顺序发 7 个阶段事件，然后原图返回。"""

    stages = ("detection", "ocr", "textline_merge", "translating",
              "mask-generation", "inpainting", "rendering")
    delay = 0.0
    fail: Exception | None = None
    on_stage = None  # callable(stage) -> None，用于中途取消/观测

    def __init__(self, cfg, bus):
        self.cfg = cfg
        self.bus = bus
        self.calls = FakePipeline.calls
        self.calls.append(cfg)

    calls: list = []

    def run(self, page):
        for stage in self.stages:
            if FakePipeline.on_stage is not None:
                FakePipeline.on_stage(stage)
            self.bus.stage(stage)
            if FakePipeline.delay:
                time.sleep(FakePipeline.delay)
        if FakePipeline.fail is not None:
            raise FakePipeline.fail
        page.regions = []


@pytest.fixture(autouse=True)
def _reset_fake():
    FakePipeline.delay = 0.0
    FakePipeline.fail = None
    FakePipeline.on_stage = None
    FakePipeline.calls = []
    yield


@pytest.fixture
def appmod(monkeypatch):
    from imagesmith.adapters.http import app as module

    monkeypatch.setattr(module, "Pipeline", FakePipeline)
    return module


@pytest.fixture
def make_client(appmod):
    from fastapi.testclient import TestClient
    from imagesmith.config import Config

    def _make(**overrides):
        cfg = Config()
        cfg.save_debug = False
        for k, v in overrides.items():
            setattr(cfg, k, v)
        application = appmod.create_app(cfg)
        client = TestClient(application)
        client.app = application  # type: ignore[attr-defined]
        return client

    return _make


@pytest.fixture
def client(make_client):
    return make_client()


def job(appmod, cfg=None, cancel_after: float | None = None):
    from imagesmith.config import Config

    img = np.full((24, 32, 3), 255, np.uint8)
    return appmod._Job(img, cfg or Config())
