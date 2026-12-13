"""CLI 适配器：`imagesmith translate a.png -o out/`。

这也是 P0 的第一个（也是唯一一个）外壳——先证明内核能出图，再谈 HTTP。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..core.events import Event, EventBus
from ..core.ir import Page
from ..core.pipeline import Pipeline

_IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def imread(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def imwrite(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    buf.tofile(str(path))


def _log_event(ev: Event) -> None:
    if ev.kind == "stage":
        print(f"  [{ev.stage}] {int(ev.progress * 100)}%", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="imagesmith", description="ImageSmith — 图像文字翻译管线")
    p.add_argument("--version", action="version", version="imagesmith 0.0.1")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("translate", help="翻译一张或多张图片")
    t.add_argument("inputs", nargs="*", help="图片文件或目录")
    t.add_argument("-o", "--out", default="out", help="输出目录")
    # 所有参数默认 None：命令行不写就交给配置文件/环境变量，避免把默认值当覆盖
    t.add_argument("--to", dest="target_lang", default=None)
    t.add_argument("--from", dest="source_lang", default=None)
    t.add_argument("--translator", default=None, help="baidu / none / original")
    t.add_argument("--inpainter", default=None, help="auto / flat / aot / lama / none")
    t.add_argument("--detection-limit", type=int, default=None)
    t.add_argument("--direction", default=None, choices=["auto", "horizontal", "vertical"])
    t.add_argument("--font", default=None, help="字体路径")
    t.add_argument("--threads", type=int, default=None)
    t.add_argument("--translate-sfx", action="store_true", default=None, help="连拟声词一起翻译（默认保持原文）")
    t.add_argument("--config", default=None, help="配置文件路径（YAML/JSON）")
    t.add_argument("--print-config", action="store_true", help="打印最终生效配置后退出")
    t.add_argument("--json", action="store_true", help="把每页结果写成 result.json")
    t.add_argument("--quiet", action="store_true")

    s = sub.add_parser("serve", help="启动 HTTP 服务（ComicRead 帧流 + OpenAI Images）")
    s.add_argument("--host", default=None,
                   help="默认 127.0.0.1（只听本机）；要对外暴露显式写 0.0.0.0")
    s.add_argument("--port", type=int, default=None, help="默认 8000")
    s.add_argument("--debug", action="store_true", default=None,
                   help="注册只读的 /debug/* 端点（抓包查看用，默认关闭）")
    s.add_argument("--config", default=None)
    return p


def expand(inputs: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(q for q in p.iterdir() if q.suffix.lower() in _IMG_EXT))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(raw)
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "serve":
        from .http import serve

        cfg = Config.load(args.config)
        host = args.host or cfg.host
        port = args.port if args.port is not None else cfg.port
        if args.debug:
            cfg.debug_endpoints = True
        serve(host=host, port=port, cfg=cfg)
        return 0
    if args.cmd != "translate":
        return 2

    cfg = Config.load(args.config)
    overrides = {
        "target_lang": args.target_lang,
        "source_lang": args.source_lang,
        "translator": args.translator,
        "inpainter": args.inpainter,
        "detection_limit": args.detection_limit,
        "direction": args.direction,
        "font_path": args.font,
        "threads": args.threads,
        "translate_onomatopoeia": args.translate_sfx,
    }
    cfg = cfg.merged({k: v for k, v in overrides.items() if v is not None})
    if args.print_config:
        print(cfg.to_yaml())
        return 0

    files = expand(args.inputs) if args.inputs else []
    if not files:
        print("no images found", file=sys.stderr)
        return 1

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    bus = EventBus(None if args.quiet else _log_event)
    pipe = Pipeline(cfg, bus)
    results = []

    for f in files:
        print(f"== {f.name}", file=sys.stderr, flush=True)
        page = Page(image=imread(f))
        page = pipe.run(page)
        dst = outdir / f"{f.stem}.png"
        imwrite(dst, page.image)
        results.append(
            {
                "file": str(f),
                "out": str(dst),
                "timing": page.meta.get("timing", {}),
                "n_lines": page.meta.get("n_lines"),
                "n_regions": page.meta.get("n_regions"),
                "regions": [
                    {
                        "rect": list(r.rect),
                        "direction": r.direction,
                        "source": r.source_text,
                        "target": r.target_text,
                        "prob": round(r.prob, 3),
                        "font_size": r.font_size,
                        "kind": r.kind,
                        "bubble": list(r.bubble) if r.bubble else None,
                        "bubble_fill": round(r.bubble_fill, 3),
                    }
                    for r in page.regions
                ],
            }
        )
        t = results[-1]["timing"]
        print(
            f"   -> {dst}  det {t.get('detection')}s ocr {t.get('ocr')}s "
            f"merge {t.get('textline_merge')}s tr {t.get('translating')}s "
            f"inp {t.get('inpainting')}s render {t.get('rendering')}s | total {t.get('total')}s",
            file=sys.stderr,
            flush=True,
        )

    if args.json:
        (outdir / "result.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return 0
