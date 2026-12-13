"""并发闸门与取消：三个入口共用一条路，取消必须释放并发位。"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from conftest import FakePipeline, make_png, parse_frames


def _new_job(appmod, cfg):
    return appmod._Job(np.zeros((8, 8, 3), np.uint8), cfg)


def test_gate_fifo(appmod):
    from imagesmith.config import Config

    cfg = Config()
    gate = appmod._Gate(1)
    order: list[int] = []
    started = threading.Event()

    def work(n):
        j = _new_job(appmod, cfg)
        gate.enter(j)
        order.append(n)
        started.set()
        time.sleep(0.15)
        gate.leave()

    ts = [threading.Thread(target=work, args=(n,)) for n in (1, 2, 3)]
    ts[0].start()
    started.wait(1)
    for t in ts[1:]:
        t.start()
    time.sleep(0.05)
    # 后两个应该在队列里排队，并收到自己的位置帧
    assert gate.stats()["waiting"] >= 1
    for t in ts:
        t.join(3)
    assert order == [1, 2, 3]


def test_gate_cancel_while_waiting(appmod):
    from imagesmith.config import Config

    cfg = Config()
    gate = appmod._Gate(1)
    active = _new_job(appmod, cfg)
    gate.enter(active)

    waiting = _new_job(appmod, cfg)
    box: dict = {}

    def wait():
        try:
            gate.enter(waiting)
            box["entered"] = True
        except Exception as exc:  # Aborted
            box["error"] = exc
        finally:
            if box.get("entered"):
                gate.leave()

    t = threading.Thread(target=wait)
    t.start()
    time.sleep(0.2)
    assert gate.stats()["waiting"] == 1
    waiting.cancel.set()
    t.join(2)
    assert isinstance(box.get("error"), appmod.Aborted)
    gate.leave()
    assert gate.stats() == {"active": 0, "waiting": 0, "limit": 1}


def test_execute_cancel_stops_at_stage_boundary(appmod):
    from imagesmith.config import Config

    cfg = Config()
    gate = appmod._Gate(1)
    j = _new_job(appmod, cfg)
    FakePipeline.delay = 0.05

    def on_stage(stage):
        if stage == "ocr":
            j.cancel.set()

    FakePipeline.on_stage = on_stage
    appmod._execute(j, gate)
    assert j.cancelled is True
    assert j.page is None
    assert gate.stats()["active"] == 0
    assert j.done.is_set()


def test_execute_uses_gate_for_all_entries(client):
    FakePipeline.delay = 0.02
    r1 = client.post("/translate/with-form/image",
                     files={"image": ("a.png", make_png(), "image/png")})
    r2 = client.post("/v1/images/edits",
                     files={"image": ("a.png", make_png(), "image/png")})
    assert r1.status_code == 200 and r2.status_code == 200
    assert client.app.state.gate.stats() == {"active": 0, "waiting": 0, "limit": 1}


def test_stream_disconnect_marks_cancel(client):
    """直接关闭流式响应体，任务应被取消并在阶段边界退出。"""
    FakePipeline.delay = 0.08
    with client.stream("POST", "/translate/with-form/image/stream",
                       files={"image": ("a.png", make_png(), "image/png")}) as r:
        assert r.status_code == 200
        it = r.iter_bytes()
        next(it)
        r.close() if hasattr(r, "close") else None
    # 给工作线程一点时间走到阶段边界
    for _ in range(20):
        if client.get("/healthz").json()["queue"]["active"] == 0:
            break
        time.sleep(0.1)
    assert client.get("/healthz").json()["queue"]["active"] == 0
