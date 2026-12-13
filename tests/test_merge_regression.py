"""merge 阶段的回归：用真实页面的「行级快照」离线重放，断言分区不变。

为什么这么设计
-------------
`merge_lines` 的判据全是几何的（对齐闸门 / 行级去重 / 角度 / 稀疏比），
手搓坐标写断言会自欺：容差按行高中位数算，编得粗糙一点就能“对齐”，
实测手搓的并列泡会被判成同列。所以这里用 `tests/fixtures/layout_lines/*.json`
（由 `regen_lines.py` 从真实页面导出，每页 6–29KB，不含图）离线重放，
**不需要模型、不需要图片、毫秒级**。

覆盖的真实事故（都是 2026-11 修过的）
------------------------------------
- 12 号：两个气泡共用一个检测框、只斜着贴住 4px → 曾被并成一段（对齐闸门）
- 12 号：黑底白字被检成 6 段、三对重复 → 曾拼出 `KNC KNOCKS ME O…`（行级去重）
- 16/07：斜排 −17° → 角度必须从 `lines[].quad` 恢复，且不能被正方框带偏

什么时候会红
------------
1. 合并/对齐/去重/角度的**判据改了**（有意改：重跑 regen_lines.py 并把 diff 写进 CURRENT.md）；
2. 换了 det/rec 模型（输入行变了：先看 fixture 里的 `models` 指纹是否变化）。

⚠️ 边界：本文件只覆盖到 `merge_lines + _sanitize`，**不覆盖** `signals.assign`（erase_mode /
sig）与渲染。不要以为这里绿了就等于整页对。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from imagesmith.config import Config
from imagesmith.core.ir import Region
from imagesmith.core.merge import merge_lines
from imagesmith.core.pipeline import _sanitize

FIX = Path(__file__).resolve().parent / "fixtures" / "layout_lines"
CASES = sorted(FIX.glob("*.json"))


def _restore(d: dict) -> Region:
    fg = d.get("fg")
    bg = d.get("bg")
    return Region(
        quad=np.array(d["quad"], np.float32),
        source_text=d.get("text", ""),
        prob=float(d.get("prob", 1.0)),
        direction=d.get("dir", "h"),
        fg_color=tuple(int(v) for v in fg) if fg else None,
        bg_color=tuple(int(v) for v in bg) if bg else None,
        in_bubble=bool(d.get("in_bubble", True)),
        # 行级字号倍数（旧快照没这个字段 → 0.0 = 正文行，闸门不触发）
        sig={"line_ratio": float(d.get("ratio", 0.0))},
    )


@pytest.mark.skipif(not CASES, reason="缺少 tests/fixtures/layout_lines/*.json，先跑 regen_lines.py")
@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_merge_分区与快照一致(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = Config()
    # 快照里记录了当时的两个合并参数；若有人改了默认值，这里先报出来，
    # 免得把“参数变了”误当成“逻辑坏了”。
    for k, v in (data.get("merge_cfg") or {}).items():
        assert abs(float(getattr(cfg, k)) - float(v)) < 1e-9, (
            f"{k} 默认值从 {v} 改成了 {getattr(cfg, k)}；"
            f"这会改变合并行为，请重跑 regen_lines.py 并说明理由"
        )

    lines = [_restore(d) for d in data["lines"]]
    assert len(lines) == len(data["labels"]), "快照里行数与 label 数不一致（文件被手工改过？）"

    merged = _sanitize(merge_lines(
        lines, cfg,
        labels=list(data["labels"]),
        bubbles=[tuple(b) if b is not None else None for b in data["bubbles"]],
        fills=[float(v) for v in data["fills"]],
    ))

    got = [
        {"rect": list(map(int, r.rect)), "text": r.source_text or "", "dir": r.direction}
        for r in merged
    ]
    want = data["expect"]

    # 逐区比对，失败时指出第一处差异（比一句 assert 全等好用得多）
    for i, (g, w) in enumerate(zip(got, want)):
        assert g == w, (
            f"{path.stem} 第 {i} 区变了：\n  期望 {w}\n  实际 {g}\n"
            f"（若这是有意的行为改动，重跑 tests/fixtures/regen_lines.py 并记录理由）"
        )
    assert len(got) == len(want), (
        f"{path.stem} 区数 {len(want)} → {len(got)}；"
        f"期望 {[w['rect'] for w in want]}\n实际 {[g['rect'] for g in got]}"
    )
