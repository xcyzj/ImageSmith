"""ONNX Runtime 会话的统一构造入口。

只做一件事：把"线程数、内存 arena、日志级别"这类与模型无关的运行时策略
收在一处。单独开文件是因为三个模型（检测/识别、擦字、气泡）都要用同一套
策略——内存行为不一致时，排查起来要翻三个文件。
"""
from __future__ import annotations

from pathlib import Path


def session_options(threads: int = 0, arena: bool = True):
    """构造 SessionOptions。

    arena=False 时 ONNX Runtime 不会缓存中间张量，跑完即还给系统。实测在
    1280×1907 的漫画页上，擦字阶段的历史峰值会一直挂着不释放（高水位线），
    关掉 arena 后 RSS 能回到稳态；代价是每次运行多一点分配开销。
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = max(1, int(threads))
    so.enable_cpu_mem_arena = bool(arena)
    return so


def make_session(path: str | Path, threads: int = 0, arena: bool = True):
    import onnxruntime as ort

    so = session_options(threads=threads, arena=arena)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
