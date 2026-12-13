"""零依赖的小工具：配置解析与路径取值。

`config` / `params` / `adapters.compat` 都要用，放在这里避免互相导入。
"""
from __future__ import annotations

from typing import Any


def to_bool(v: Any) -> bool:
    """环境变量永远是字符串，"false" / "0" / "no" / "off" 都要当 False。"""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def get_path(d: Any, path: str) -> Any:
    """按 "a.b.c" 取值；任一层不是 dict 或缺失就返回 None。"""
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
        if cur is None:
            return None
    return cur


def env_flag(name: str) -> bool:
    """读布尔开关：`IMAGESMITH_<name>` 优先，旧名 `HY_<name>` 兼容。"""
    import os

    for prefix in ("IMAGESMITH_", "HY_"):
        v = os.environ.get(prefix + name)
        if v is not None:
            return to_bool(v)
    return False


def env_str(name: str) -> str:
    """读字符串开关：`IMAGESMITH_<name>` 优先，旧名 `HY_<name>` 兼容。"""
    import os

    for prefix in ("IMAGESMITH_", "HY_"):
        v = os.environ.get(prefix + name)
        if v is not None:
            return v
    return ""
