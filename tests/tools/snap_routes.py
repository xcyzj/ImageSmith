"""36 页「分区快照」：改合并/几何判据前后，一条命令确认有没有漂。

为什么要它
----------
`test_merge_regression.py` 只覆盖 8 页（够快、够准），但改 `merge` 的公共判据时
（比如把 `_aligned` / `_aligned_groups` 合并成一处），想确认**全部 36 页**都没变。
以前的做法是现写一段 heredoc：跑一遍存 JSON、改完再跑一遍、手写 diff —— 每次 10 分钟，
最后全丢了。这个脚本就是那件事的固化版本（用户 2026-11-18：复用优先，不写一次性脚本）。

它做什么
--------
跑全 36 页，但**跳过擦除与渲染**（只关心分区与路由），固定伪译文（不联网），
把每区的 `rect / erase_mode / kind / font_size / angle / source_text` 存成 JSON。

用法
----
    # 改动前
    .venv/Scripts/python tests/tools/snap_routes.py snap --out before.json
    # 改动后，直接和基线比
    .venv/Scripts/python tests/tools/snap_routes.py diff before.json after.json

设计取舍
--------
- 关掉重叠（`IMAGESMITH_NO_OVERLAP=1`）：重叠路径会预计算擦除掩码，15 号要多花 4s，
  而这里不关心擦除；
- 8 页跳过擦除+渲染后约 3.9s/页，36 页约 2.5 分钟（模型加载另算）；
- 伪译文用 `"译"*len`：返回原文会被「译文≈原文 ≥0.9 → 保持原文」拦掉，
  导致没有任何区进入擦除（踩过，计时全 0）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _sources() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for d in sorted((ROOT / "test_images").iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                out.setdefault(p.name[:2], p)
    return out


def snap(out_path: Path) -> int:
    import cv2
    import numpy as np

    _load_env()
    os.environ["IMAGESMITH_NO_OVERLAP"] = "1"

    import imagesmith.core.pipeline as P
    import imagesmith.models.inpaint as IP
    from imagesmith.config import Config
    from imagesmith.core.ir import Page
    from imagesmith.core.pipeline import Pipeline

    # 跳过擦除与渲染：本工具只看分区/路由，这两步既慢又与本工具无关
    P.render_page = lambda page, cfg: page
    IP.Eraser.erase = lambda self, img, regions, cfg, **kw: (
        img, np.zeros(img.shape[:2], np.uint8))

    pipe = Pipeline(Config.from_dict({"translator": "baidu"}))
    pipe.translator.translate = lambda ts, *a, **k: ["译" * max(1, len(x)) for x in ts]

    result = {}
    for pid, src in sorted(_sources().items()):
        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
        page = pipe.run(Page(img))
        result[pid] = [
            [list(map(int, r.rect)), r.erase_mode, r.kind, int(r.font_size),
             round(float(getattr(r, "angle", 0) or 0), 2), r.source_text or ""]
            for r in page.regions
        ]
    out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"已写入 {out_path}：{len(result)} 页 / "
          f"{sum(len(v) for v in result.values())} 区")
    return 0


def diff(a_path: Path, b_path: Path) -> int:
    a = json.loads(a_path.read_text(encoding="utf-8"))
    b = json.loads(b_path.read_text(encoding="utf-8"))
    bad = 0
    for pid in sorted(set(a) | set(b)):
        x, y = a.get(pid), b.get(pid)
        if x == y:
            continue
        bad += 1
        print(f"[{pid}] 分区变化：{len(x or [])} → {len(y or [])}")
        for i, (p, q) in enumerate(zip(x or [], y or [])):
            if p != q:
                print(f"   区 {i}:\n     旧 {p}\n     新 {q}")
                break
    if bad:
        print(f"\n{bad} 页有差异")
        return 1
    print(f"完全一致：{len(a)} 页 / {sum(len(v) for v in a.values())} 区")
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "snap":
        args = [a for a in argv[1:] if a != "--out"]      # 兼容 `snap --out x.json`
        if len(args) == 1:
            return snap(Path(args[0]))
    if len(argv) == 3 and argv[0] == "diff":
        return diff(Path(argv[1]), Path(argv[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
