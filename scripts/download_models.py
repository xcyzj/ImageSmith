#!/usr/bin/env python3
"""下载 ImageSmith 模型权重到模型目录。

用法：
    python scripts/download_models.py                  # 下载到 ./models
    python scripts/download_models.py --dest /app/assets  # Docker 构建时用

默认从 GitHub Release 拉模型包（见 DESIGN.md §12 借物表）：
    https://github.com/xcyzj/ImageSmith/releases/download/models-v2/models.tar.gz

模型约 470MB，不进 git；二进制结构、来源、许可见 DESIGN.md §12.2。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# 建仓库后确认 owner/仓库名（Release 附件挂在仓库下）
REPO = "xcyzj/ImageSmith"
MODELS_TAG = "models-v2"
MODELS_ASSET = "models.tar.gz"
MODELS_SHA256 = "e21c8f00c3eaf5cb53d2d0cd5c572049b427d1fa8509e1e3b917094a6d6b736a"
MODELS_URL = f"https://github.com/{REPO}/releases/download/{MODELS_TAG}/{MODELS_ASSET}"

# 模型包内顶层目录（与 assets/ 结构一致）；缺一不可
EXPECTED_DIRS = (
    ".ocr_models_manga", ".inpaint_models", ".bubble_models",
    ".ctd", ".koharu", "fonts",
)


def _progress(done: int, total: int) -> None:
    pct = f"{done * 100 // total}%" if total else "?"
    print(f"\r  {done / 1048576:.1f} MB / {total / 1048576:.1f} MB ({pct})", end="")


def download(url: str, dest: Path, sha256: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 {url}")
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            _progress(got, total)
    print()
    if sha256:
        h = hashlib.sha256()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha256:
            raise SystemExit(f"SHA256 不匹配: {h.hexdigest()} != {sha256}")


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 ImageSmith 模型权重")
    ap.add_argument("--dest", default="models", help="模型目录（默认 ./models，容器内是 /app/assets）")
    ap.add_argument("--url", default=MODELS_URL, help="模型包 URL（默认 GitHub Release）")
    ap.add_argument("--force", action="store_true", help="已存在也重新下载")
    ap.add_argument("--sha256", default=MODELS_SHA256, help="可选：校验模型包 SHA256（默认内置发布包哈希）")
    args = ap.parse_args()

    dest = Path(args.dest)
    if all((dest / d).is_dir() for d in EXPECTED_DIRS) and not args.force:
        print(f"模型已在 {dest}（{len(EXPECTED_DIRS)} 项齐全），跳过。--force 强制重下。")
        return

    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / MODELS_ASSET
        download(args.url, pkg, args.sha256)
        print(f"解压到 {dest} ...")
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(pkg, "r:*") as tf:
            tf.extractall(dest)

    missing = [d for d in EXPECTED_DIRS if not (dest / d).is_dir()]
    if missing:
        raise SystemExit(f"缺目录: {missing}")
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) // 1048576
    print(f"完成。模型在 {dest}（{size} MB）")


if __name__ == "__main__":
    sys.exit(main())
