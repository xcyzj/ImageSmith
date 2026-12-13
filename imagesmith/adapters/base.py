"""适配器契约。

一个适配器只做两件事：
1. parse: 外部请求 → Job（IR + 配置）
2. emit:  内核事件 → 外部协议要的字节

它不做检测、不做翻译、不做排版，也不改变管线顺序。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from ..core.events import Event
from ..core.ir import Job


@dataclass
class Capabilities:
    stream: bool = False        # 能否边算边发
    batch: bool = False         # 能否一次多图
    progress: bool = True       # 是否需要进度事件
    auth: bool = False          # 是否需要鉴权
    mask: bool = False          # 是否接受外部 mask
    text: bool = False          # 能否返回结构化文本


@dataclass
class AdapterInfo:
    name: str
    version: str = "0.1"
    capabilities: Capabilities = field(default_factory=Capabilities)
    endpoints: list[str] = field(default_factory=list)


class Adapter(Protocol):
    name: str
    capabilities: Capabilities

    async def parse(self, request: Any) -> Job: ...
    async def emit(self, events: AsyncIterator[Event]) -> AsyncIterator[bytes]: ...
