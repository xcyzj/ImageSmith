"""把堆内存还给操作系统。

CPython 释放 numpy/cv2 的大缓冲后，glibc 往往只在进程内复用而不归还，进程 RSS
就停在历史峰值——"跑完几页不落"的真正原因不是模型，而是这条水位线。
每页处理完调一次 malloc_trim(0)（Linux；几毫秒）就能把 RSS 拉回基线，
比关掉 ONNX 的 arena 划算得多（后者要付出 5~10% 的速度）。
"""
from __future__ import annotations

import ctypes
import logging
import sys

log = logging.getLogger("imagesmith.mem")
_libc = None
_tried = False


def trim() -> bool:
    """归还空闲堆页。返回是否真的执行了（非 Linux 返回 False）。"""
    global _libc, _tried
    if not _tried:
        _tried = True
        if sys.platform.startswith("linux"):
            try:
                _libc = ctypes.CDLL("libc.so.6")
                _libc.malloc_trim.argtypes = [ctypes.c_size_t]
                _libc.malloc_trim.restype = ctypes.c_int
            except Exception as exc:  # 极端精简的镜像可能没有 libc.so.6
                log.debug("malloc_trim unavailable: %s", exc)
                _libc = None
    if _libc is None:
        return False
    try:
        _libc.malloc_trim(0)
        return True
    except Exception:
        return False
