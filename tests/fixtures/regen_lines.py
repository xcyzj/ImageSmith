"""生成 merge 阶段的「真实几何快照」，供 `tests/test_merge_regression.py` 离线比对。

为什么需要它
------------
`merge_lines` 的对齐闸门 / 行级去重 / 角度估计，全是**几何判据**。
手搓坐标写断言不可行：容差按「行高中位数」算，坐标编得稍微粗一点，
`1.5×char` 就能撑到 180px，什么都能对齐（实测：手搓的并列泡被判成同列）。

所以这里从**真实页面**把合并前的输入 dump 下来（每页只有几 KB，不含图），
测试时离线重放 `merge_lines`，断言分区结果与当时一致。
模型只在**生成本文件产物**时用一次，测试本身不需要任何模型。

用法
----
    .venv/Scripts/python tests/fixtures/regen_lines.py            # 全部 8 页
    .venv/Scripts/python tests/fixtures/regen_lines.py 12 24      # 指定页

什么时候该重跑
--------------
**只在有意改变合并/对齐/去重行为时**。重跑后请把 diff 贴进 `HY/CURRENT.md` 并说明理由；
如果只是模型换了（换了 det/rec onnx），也要重跑，因为输入行本身会变。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAGES = ("03", "12", "15", "17", "19", "24", "30", "35")
OUT_DIR = Path(__file__).resolve().parent / "layout_lines"


def _load_env() -> None:
    """读取 .env（模型路径等）。测试本身不需要，只有生成时需要。"""
    import os

    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _find_sources() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for d in sorted((ROOT / "test_images").iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                out.setdefault(p.name[:2], p)
    return out


def _fingerprint(paths: list[Path]) -> dict[str, str]:
    """模型指纹：换 onnx 会导致整批快照漂移，必须能查出来。"""
    fp = {}
    for p in paths:
        if p.exists():
            h = hashlib.sha1(p.read_bytes()).hexdigest()[:12]
            fp[p.name] = f"{p.stat().st_size}:{h}"
    return fp


def build(pid: str, src: Path, pipe) -> dict:
    from imagesmith.core.merge import assign_bubbles, label_bubbles, merge_lines
    from imagesmith.core.pipeline import _sanitize

    cfg = pipe.cfg
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)

    quads, dprob = pipe.ocr.detect_with_prob(img, cfg)
    lines = pipe.ocr.recognize(img, quads, cfg, prob=dprob)
    body = float(np.median([l.height for l in lines])) if lines else 1.0
    for l in lines:
        l.sig["line_ratio"] = l.height / max(body, 1.0)
    boxes, _labels = pipe.bubble.detect_raw(img, cfg.bubble_threshold)
    # 与 pipeline 第 3 阶段一致：检测到气泡框就按框归属，否则退回白色连通域打标
    found = (assign_bubbles(lines, boxes, img)
             if boxes is not None and len(boxes) else label_bubbles(img, lines))

    # 与 pipeline 一致：**没有气泡框时 labels 全传 -1**（白底连通域只供 bubbles，
    # 不当"合并许可"）。这一条 2026-11-20 改过，regen 没跟上，导致 30 号基线与
    # 真实管线差 8 个区（旧基线 10 区、真实 18 区），回归测试等于没覆盖。
    labels = [f[2] for f in found] if boxes else [-1] * len(lines)
    bubbles = [f[0] for f in found]
    fills = [float(f[1]) for f in found]

    merged = _sanitize(merge_lines(lines, cfg, labels=labels, bubbles=bubbles, fills=fills))

    return {
        "page": pid,
        "src": src.relative_to(ROOT).as_posix(),
        "image_size": [int(img.shape[1]), int(img.shape[0])],
        "merge_cfg": {
            "merge_gap_ratio": float(cfg.merge_gap_ratio),
            "merge_overlap_ratio": float(cfg.merge_overlap_ratio),
        },
        # 合并前的输入（真实几何）
        "lines": [
            {
                "quad": [[float(x), float(y)] for x, y in l.quad],
                "text": l.source_text or "",
                "prob": round(float(l.prob), 4),
                "dir": l.direction,
                "fg": list(l.fg_color) if l.fg_color is not None else None,
                "bg": list(l.bg_color) if l.bg_color is not None else None,
                "in_bubble": bool(l.in_bubble),
                # 行级字号倍数（pipeline 在 OCR 后写的 line_ratio 同口径）：
                # merge_lines 的"大字行不与正文行合并"闸门要靠它，不存下来
                # 回归测试就覆盖不到那条逻辑（2026-11-21 补）
                "ratio": round(float(l.height) / body, 3),
            }
            for l in lines
        ],
        # assign_bubbles 的结果（每行一个）
        "labels": [int(v) for v in labels],
        "bubbles": [list(map(int, b)) if b is not None else None for b in bubbles],
        "fills": [round(float(v), 4) for v in fills],
        # 期望输出（当时的分区结果）
        "expect": [
            {
                "rect": list(map(int, r.rect)),
                "text": r.source_text or "",
                "dir": r.direction,
            }
            for r in merged
        ],
    }


def main(argv: list[str]) -> int:
    _load_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    srcs = _find_sources()
    want = [a for a in argv if a in srcs] or list(PAGES)
    missing = [p for p in want if p not in srcs]
    if missing:
        print(f"!! 缺页面: {missing}")
        return 2

    models = _fingerprint([
        ROOT / "assets/.ocr_models/PP-OCRv6_det_small.onnx",
        ROOT / "assets/.ocr_models/PP-OCRv6_rec_small.onnx",
        ROOT / "assets/.bubble_models/detector.onnx",
    ])

    from imagesmith.config import Config
    from imagesmith.core.pipeline import Pipeline

    pipe = Pipeline(Config())

    for pid in want:
        data = build(pid, srcs[pid], pipe)
        data["models"] = models
        out = OUT_DIR / f"{pid}.json"
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        n_lines = len(data["lines"])
        n_reg = len(data["expect"])
        print(f"  {pid}: {n_lines} 行 → {n_reg} 区  ({out.stat().st_size / 1024:.1f} KB)")

    print(f"\n模型指纹: {models}")
    print(f"产物目录: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
