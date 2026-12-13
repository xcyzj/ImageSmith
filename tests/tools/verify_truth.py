# -*- coding: utf-8 -*-
"""真值验收（唯一权威版）：用户确认真值 CSV × 当前管线路由，rect 重叠匹配。

判据与实现来自 HY/验证/verify_truth_rect.py（Hy，2026-11-21）；2026-11-21
合并入库为唯一版本，取代两处旧脚本：
- ZS/验证/verify_truth.py（按 idx 序号匹配——代码几轮合并/拆分后序号漂移，
  41/47 是系统性低估）；
- HY/验证/verify_truth_rect.py（本体，未入库，换机器会丢）。

真值 CSV 入库到 tests/fixtures/（8KB 纯文本：坐标+标签+用户复核批注，
不含版权图像内容；图片类仍不入库，与 test_images 同规则）。

跑法：.venv/Scripts/python tests/tools/verify_truth.py
红线：transparent 标注的区绝不允许 erase_mode=flat（毁图方向）。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # tests/tools
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ZS" / "out"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from harness import MockTranslator  # noqa: E402
from imagesmith.config import Config  # noqa: E402
from imagesmith.core.ir import Page  # noqa: E402
from imagesmith.core.pipeline import Pipeline  # noqa: E402

TRUTH = ROOT / "tests" / "fixtures" / "用户确认真值.csv"
EXPECT = {"transparent": "lama", "lama_nontransparent": "lama", "solid": "flat"}
IOU_MIN = 0.30          # 低于此值视为"没匹配上"，单独统计，不硬凑


def parse_rect(s: str):
    try:
        v = [int(float(x)) for x in str(s).replace("，", ",").split(",")]
        return tuple(v[:4]) if len(v) >= 4 else None
    except Exception:
        return None


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def find_page(pid: str) -> Path | None:
    hits = [h for h in (ROOT / "test_images").glob(f"*/{pid}_*")
            if h.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    return hits[0] if hits else None


pipe = Pipeline(Config.from_dict({"translator": "none"}))
pipe._translator = MockTranslator()

rows: list[dict] = []
with open(TRUTH, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if (row.get("page") or "").strip():
            rows.append(row)

by_page: dict[str, list[dict]] = {}
def norm_pid(v: str) -> str:
    """CSV 里有把 03 写成 "3." 的行，统一成两位零填充。"""
    t = (v or "").strip().rstrip(".").strip()
    return t.zfill(2) if t.isdigit() else t


for r in rows:
    by_page.setdefault(norm_pid(r["page"]), []).append(r)

n_cnt = ok_rect = ok_idx = 0
unmatched: list[str] = []
flip: list[str] = []
key_cnt: dict[str, int] = {}
red_line = 0

for pid, items in sorted(by_page.items(), key=lambda kv: kv[0]):
    path = find_page(pid)
    if path is None:
        print(f"!! 找不到页面: {pid!r}（{len(items)} 行）")
        continue
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    page = pipe.run(Page(img))
    regions = page.regions
    for it in items:
        label = (it.get("after_review") or it.get("label") or "").strip()
        exp = EXPECT.get(label)
        if exp is None:
            continue
        tr = parse_rect(it.get("rect", ""))
        idx = int(it["idx"]) if str(it.get("idx", "")).strip().lstrip("-").isdigit() else 0

        # ① 按 rect 匹配
        best, biou = None, 0.0
        if tr is not None:
            for r in regions:
                v = iou(tr, tuple(int(x) for x in r.rect))
                if v > biou:
                    best, biou = r, v
        if best is None or biou < IOU_MIN:
            unmatched.append(f"{pid} idx{idx} rect={tr} 最高IoU={biou:.2f}")
            continue
        n_cnt += 1
        mode = best.erase_mode
        key_cnt[f"{label}→{mode}"] = key_cnt.get(f"{label}→{mode}", 0) + 1
        if label == "transparent" and mode == "flat":
            red_line += 1
            print(f"  ⚠ 红线 transparent→flat: {pid} rect={tr} → 区{tuple(int(x) for x in best.rect)} "
                  f"IoU={biou:.2f} kind={best.kind} sig={best.sig}")
        if mode == exp:
            ok_rect += 1

        # ② 序号匹配（旧口径）对照——保留它是为了让"序号为什么不可信"永远有实证
        if 1 <= idx <= len(regions):
            m2 = regions[idx - 1].erase_mode
            if m2 == exp:
                ok_idx += 1
            if m2 != mode:
                flip.append(f"{pid} idx{idx} 序号取到({regions[idx-1].rect})→{m2}  "
                            f"rect匹配到({tuple(int(x) for x in best.rect)})→{mode} 标签{label}")

print(f"\n=== rect 匹配口径：计分 {n_cnt} 区，符合 {ok_rect} ({100*ok_rect/max(1,n_cnt):.1f}%) ===")
print(f"=== 序号匹配口径（旧）：符合 {ok_idx} ===")
print(f"质量红线 transparent→flat = {red_line}（必须为 0）")
for k, v in sorted(key_cnt.items()):
    print(f"  {k}: {v}")
if unmatched:
    print(f"\n未匹配（IoU<{IOU_MIN}）{len(unmatched)} 行：")
    for u in unmatched[:10]:
        print("  ", u)
if flip:
    print(f"\n两种口径取到不同区的行 {len(flip)} 条（前 10）：")
    for f_ in flip[:10]:
        print("  ", f_)
