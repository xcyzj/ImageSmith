"""diff 契约：页面只下发改过的项，未改的键走服务端默认值。

页面侧是纯 JS（无构建、无 Node 依赖），这里验证它依赖的服务端契约：
1. 不发的键 = 服务端默认值（空 config 与不发 config 等价）；
2. 只发一个键时，其余键保持服务端默认，不被页面"顺手带上"；
3. 服务端默认值改变后，只发 diff 的请求自动跟随新默认。
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from imagesmith.config import Config


def _png() -> bytes:
    img = np.full((24, 32, 3), 255, np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _translate(client, cfg: dict) -> None:
    r = client.post(
        "/translate/with-form/image",
        files={"image": ("a.png", _png(), "image/png")},
        data={"config": json.dumps(cfg)},
    )
    assert r.status_code == 200


def test_empty_diff_uses_server_defaults(client):
    from conftest import FakePipeline  # type: ignore

    _translate(client, {})
    cfg = FakePipeline.calls[-1]
    base = Config()
    assert cfg.box_threshold == base.box_threshold
    assert cfg.detection_limit == base.detection_limit
    assert cfg.target_lang == base.target_lang
    assert cfg.inpaint_max_edge == base.inpaint_max_edge


def test_only_changed_key_is_overridden(client):
    from conftest import FakePipeline  # type: ignore

    _translate(client, {"box_threshold": 0.9})
    cfg = FakePipeline.calls[-1]
    base = Config()
    assert cfg.box_threshold == 0.9
    assert cfg.detection_limit == base.detection_limit
    assert cfg.inpaint_max_edge == base.inpaint_max_edge
    assert cfg.target_lang == base.target_lang


def test_changed_server_default_is_followed(make_client):
    """服务端默认值改成 0.35 后，只发 diff 的请求必须拿到 0.35。"""
    from conftest import FakePipeline  # type: ignore

    client = make_client(box_threshold=0.35)
    _translate(client, {"detection_limit": 1024})
    cfg = FakePipeline.calls[-1]
    assert cfg.box_threshold == 0.35
    assert cfg.detection_limit == 1024
