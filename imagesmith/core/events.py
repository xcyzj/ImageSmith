"""内核事件流。

适配器把 Event 序列化成自己的协议（ComicRead 的帧、SSE、WebSocket…）。
阶段名必须与外部协议逐字一致，因此 Stage 是唯一权威来源。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

Stage = Literal[
    "detection",
    "ocr",
    "textline_merge",
    "translating",
    "mask-generation",
    "inpainting",
    "rendering",
]

STAGES: tuple[str, ...] = (
    "detection",
    "ocr",
    "textline_merge",
    "translating",
    "mask-generation",
    "inpainting",
    "rendering",
)

EventKind = Literal["stage", "progress", "result", "error", "queue"]


class Aborted(Exception):
    """订阅者要求中止管线（客户端断开 / 翻页取消）。

    由接入层在事件回调里抛出，管线不捕获，于是任务停在阶段边界。
    放在这里而不是适配器里，是因为 EventBus 必须知道"这个异常不能吞"。
    """


@dataclass
class Event:
    kind: EventKind
    stage: str | None = None
    progress: float = 0.0           # 0..1
    message: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "message": self.message,
            **self.payload,
        }


class EventBus:
    """极简同步事件总线；订阅者异常不会打断管线。"""

    def __init__(self, sink: Callable[[Event], None] | None = None):
        self._sink = sink
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)
        if self._sink is not None:
            try:
                self._sink(event)
            except Aborted:
                raise
            except Exception:  # noqa: BLE001 - 适配器出错不影响翻译
                pass

    def stage(self, stage: str, progress: float = 0.0, message: str = "") -> None:
        self.emit(Event(kind="stage", stage=stage, progress=progress, message=message))
