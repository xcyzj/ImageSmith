"""渲染「绘制调用快照」：把每页的 draw.text 调用序列录下来，改排版前后逐条比对。

为什么需要它
------------
`snap_routes.py` 只覆盖合并（它跳过渲染）。渲染层此前只有"跑完看图"这一种验证，
拆 `render_page`（333 行）时没有安全网 —— 字号算错 1px、锚点偏 2px，肉眼看不出来。

不拆函数也能先有网：把 `PIL.ImageDraw.ImageDraw.text` 打桩，记录每次画的
「字 + 坐标 + 字号 + 颜色 + 描边宽 + 锚点」。这串东西就是**排版决策的结果**
（字号怎么选、断行怎么断、逐字怎么摆、描边多粗），而且与字体渲染/抗锯齿无关，
所以不会因为换机器、换 PIL 版本而误报。

用法
----
    # 改 render 前
    .venv/Scripts/python tests/tools/snap_draw.py snap tests/fixtures/draw_calls
    # 改完
    .venv/Scripts/python tests/tools/snap_draw.py diff tests/fixtures/draw_calls /tmp/after

覆盖范围
--------
- 覆盖：字号、断行、竖排/横排、逐字位置、墨迹居中偏移、描边宽度与颜色、旋转区的局部绘制；
- 不覆盖：抗锯齿/字形像素（那属于字体渲染，改了也不该影响观感判断）。

⚠️ 记录里包含 `_ink_offset` 的**测量**调用（往 1×1 灰度图里画一次量墨迹），
它们是按字形缓存的常量，不随排版变化，属于稳定噪音。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAGES = ("03", "12", "15", "16", "19", "24", "30", "35")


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


class _Recorder:
    """把 draw.text 换成"先记一笔再画"。"""

    def __init__(self) -> None:
        self.calls: list[list] = []
        self._orig = None

    def __enter__(self):
        from PIL import ImageDraw

        self._orig = ImageDraw.ImageDraw.text

        def _text(draw_self, xy, text, *args, **kw):
            font = kw.get("font")
            fill = kw.get("fill")
            self.calls.append([
                str(text),
                round(float(xy[0]), 2),
                round(float(xy[1]), 2),
                int(getattr(font, "size", 0) or 0),
                list(fill) if isinstance(fill, (tuple, list)) else fill,
                int(kw.get("stroke_width") or 0),
                str(kw.get("anchor") or ""),
                # 画布尺寸/模式：用来区分"往页面上画"与"往测量小图画"
                f"{draw_self._image.mode}{draw_self._image.size[0]}x{draw_self._image.size[1]}",
            ])
            return self._orig(draw_self, xy, text, *args, **kw)

        ImageDraw.ImageDraw.text = _text
        return self

    def __exit__(self, *exc):
        from PIL import ImageDraw

        if self._orig is not None:
            ImageDraw.ImageDraw.text = self._orig
        return False


def snap(out_dir: Path) -> int:
    import cv2
    import numpy as np

    _load_env()
    from imagesmith.config import Config
    from imagesmith.core.ir import Page
    from imagesmith.core.pipeline import Pipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(Config.from_dict({"translator": "baidu"}))
    # 固定伪译文：不能用"返回原文"，会被「译文≈原文 → 保持原文」拦掉
    pipe.translator.translate = lambda ts, *a, **k: ["译" * max(1, len(x)) for x in ts]

    srcs = _sources()
    total = 0
    for pid in PAGES:
        src = srcs[pid]
        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
        with _Recorder() as rec:
            pipe.run(Page(img))
        (out_dir / f"{pid}.json").write_text(
            json.dumps(rec.calls, ensure_ascii=False), encoding="utf-8")
        total += len(rec.calls)
        print(f"  {pid}: {len(rec.calls)} 次 draw.text")
    print(f"共 {len(PAGES)} 页 / {total} 次调用 → {out_dir}")
    return 0


def diff(a_dir: Path, b_dir: Path) -> int:
    bad = 0
    for f in sorted(a_dir.glob("*.json")):
        g = b_dir / f.name
        if not g.exists():
            print(f"[{f.stem}] 缺少对照文件 {g}")
            bad += 1
            continue
        a = json.loads(f.read_text(encoding="utf-8"))
        b = json.loads(g.read_text(encoding="utf-8"))
        if a == b:
            continue
        bad += 1
        print(f"[{f.stem}] {len(a)} → {len(b)} 次调用")
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"   第 {i} 条:\n     旧 {x}\n     新 {y}")
                break
        else:
            print(f"   前 {min(len(a), len(b))} 条相同，长度不同")
    if bad:
        print(f"\n{bad} 页有差异")
        return 1
    print(f"完全一致：{len(list(a_dir.glob('*.json')))} 页，绘制调用逐条相同")
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "snap":
        args = [a for a in argv[1:] if a != "--out"]
        if len(args) == 1:
            return snap(Path(args[0]))
    if len(argv) == 3 and argv[0] == "diff":
        return diff(Path(argv[1]), Path(argv[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
