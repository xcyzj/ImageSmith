"""HTTP 服务层。

两个入口，共用同一条内核管线（DESIGN §5.2：同一次翻译派生多种出口）：

1. `POST /translate/with-form/image/stream` —— ComicRead / MMT 生态的帧流协议
2. `POST /v1/images/edits` / `GET /v1/models` —— OpenAI Images 协议（伪装的图片 AI）

协议细节只活在这个文件里；内核（core/、models/、layout/）不知道调用者是谁。

三条服务端约定（2026-11-09 统一，见 DESIGN §13.4）：

* **所有入口共用一条执行路径**：先过 `_Gate` 并发闸门，再在**线程池**里跑同步管线。
  早先 `translate_once` / `openai_edits` 在 async 函数里直接调用 `Pipeline.run`，
  一次翻译 5–10 秒会把整个事件循环卡住，`/healthz` 和正在流式的请求一起排队。
* **错误按协议分头处理**：流式永远 200 + 状态 2 错误帧（ComicRead 只认帧）；
  参数错（图解不出来、超限、config 不合法）返回 400；管线内部失败返回 500。
  不认识的配置键**从不报错**（DESIGN §5.0 规则 3），只记日志。
* **客户端断开要释放闸门**：翻页比翻译快时，旧页不能继续占着唯一的并发位。
"""
from __future__ import annotations

import base64
import json
import logging
import os
import queue
import re
import struct
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from ...config import Config
from ...core.events import Aborted, EventBus
from ...params import MAX_PIXELS, MAX_UPLOAD_BYTES, describe as describe_capabilities
from ...core.ir import Page
from ...core.pipeline import Pipeline
from ...translators import registry
from ...translators.base import UnknownTranslator, UnsupportedVision, resolve_vision
from ..compat import parse_config, requested_translator

log = logging.getLogger("imagesmith.http")

# ComicRead 帧协议：1 字节状态 + 4 字节大端长度 + 载荷
ST_RESULT, ST_PROGRESS, ST_ERROR, ST_QUEUE, ST_WAIT = 0, 1, 2, 3, 4

# 输入上限定义在 params.py（capabilities 也要报同一组数字，避免两处各写一份）

_START = time.time()

# 调试文件名的白名单：`name` 来自 URL，直接拼路径会被 `..` 穿越
_DEBUG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _frame(status: int, payload: bytes) -> bytes:
    return struct.pack(">BI", status, len(payload)) + payload


def _rss_mb() -> float | None:
    """当前进程常驻内存（MB）。读 /proc 而不是 psutil，省一个依赖。"""
    try:
        with open("/proc/self/statm", "r") as f:
            pages = int(f.read().split()[1])
        return round(pages * 4096 / (1024 * 1024), 1)
    except Exception:  # 非 Linux / 权限异常都别影响健康检查
        return None


class _BadRequest(Exception):
    """客户端侧错误：图解不出来、超过上限、config 太离谱。"""


def _read_limited(upload: UploadFile, limit: int | None = None) -> bytes:
    """分块读上传体并设上限，避免 `await upload.read()` 把 1GB 图整个吃进内存。"""
    limit = MAX_UPLOAD_BYTES if limit is None else limit
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(1 << 20)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise _BadRequest(f"image too large: > {limit // (1024 * 1024)} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise _BadRequest("cannot decode image")
    h, w = img.shape[:2]
    if h * w > MAX_PIXELS:
        raise _BadRequest(f"image too large: {w}x{h} > {MAX_PIXELS // 1_000_000} MP")
    return img


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def _busy() -> JSONResponse:
    return _error_body("服务忙：排队已满，请稍后重试", 503, "queue_full")


def _error_body(message: str, status: int, code: str | None = None) -> JSONResponse:
    """统一错误体：OpenAI 形状 `{"error": {...}}`，翻译类客户端和 OpenAI 客户端都认。"""
    body = {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status < 500 else "server_error",
            "param": None,
            "code": code,
        }
    }
    return JSONResponse(body, status_code=status)


class _Job:
    def __init__(self, image: np.ndarray, cfg: Config, raw: bytes | None = None,
                 request_cfg: str | None = None,
                 ignored: list[dict[str, str]] | None = None):
        self.image = image
        self.cfg = cfg
        self.raw = raw                    # 客户端送来的原始字节（用于前后对比）
        self.request_cfg = request_cfg    # 客户端送来的 config JSON 原文
        self.ignored = ignored or []      # 发了但没生效的键 + 原因（compat 已算好）
        self.q: queue.Queue = queue.Queue()
        self.queued = False               # 是否已占用 gate 的排队位
        self.done = threading.Event()
        self.cancel = threading.Event()
        self.cancelled = False
        self.error: str | None = None
        self.page: Page | None = None
        self.t0 = time.time()


class _QueueFull(Exception):
    """排队已满（只在绕过 enqueue 的路径上出现）。"""


class _Gate:
    """并发闸门 + FIFO 排队。

    max_concurrent=1 时行为与 MMT 一致（串行）；核多时可以调大。排队中的任务会
    把位置发成状态帧（ST_QUEUE），前端可以显示"队列第 N 位"。

    **所有入口都要经过这里**（流式 / 一次性 / OpenAI），否则 `max_concurrent`
    只约束了其中一条路径，三路并发照样能把内存峰值叠起来。
    """

    def __init__(self, limit: int, max_waiting: int = 32):
        self.limit = max(1, int(limit))
        self.max_waiting = max(1, int(max_waiting))
        self._cond = threading.Condition()
        self._waiting: list[_Job] = []
        self._active = 0

    def enqueue(self, job: "_Job") -> bool:
        """同步占一个排队位（在 async 端点里调用，满了直接 503）。

        单独拆出来是为了让"拒绝"发生在 HTTP 层：如果等进了工作线程才发现队列满，
        流式入口只能回错误帧，客户端看到的就不是明确的 503。
        """
        with self._cond:
            if len(self._waiting) >= self.max_waiting:
                return False
            self._waiting.append(job)
            job.queued = True
            return True

    def enter(self, job: "_Job") -> None:
        # 严格 FIFO：位置就是 index+1，只有队首且有空位才进。
        # 早先的 Semaphore(timeout) 写法会让后到的任务把前面插队的空位抢走
        # （实测 N=4 时"第 3 位"先于"第 2 位"完成），所以改成显式队列。
        with self._cond:
            if job.cancel.is_set():
                raise Aborted()
            if not job.queued:
                # 兜底：绕过 enqueue() 直接起的任务也要受上限约束
                if len(self._waiting) >= self.max_waiting:
                    raise _QueueFull()
                self._waiting.append(job)
                job.queued = True
            last: int | None = None
            try:
                while True:
                    if job.cancel.is_set():
                        raise Aborted()
                    pos = self._waiting.index(job) + 1
                    if pos == 1 and self._active < self.limit:
                        self._waiting.pop(0)
                        self._active += 1
                        return
                    if pos != last:                 # 位置变了才发帧，别刷屏
                        last = pos
                        job.q.put(("queue", pos))
                    self._cond.wait(0.4)
            except Aborted:
                # 排队中被取消（客户端翻页）：从队列里摘掉，通知后面的人前移
                if job in self._waiting:
                    self._waiting.remove(job)
                self._cond.notify_all()
                raise

    def leave(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()

    def stats(self) -> dict:
        with self._cond:
            return {"active": self._active, "waiting": len(self._waiting), "limit": self.limit}


def _dump(job: _Job, page: Page) -> None:
    """调试抓包：原图 / 译图 / 识别结果，一次翻译一套，落盘后可用 HTTP 取回。

    为什么需要：ComicRead 真机联调时客户端不会把图给我，只有服务端看得到
    "送进来什么、出去什么、中间认出了什么"。这也是召回率统计的唯一数据源。
    """
    try:
        cfg = job.cfg
        d = Path(cfg.debug_dir or "debug")
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{int(job.t0 * 1000) % 1000:03d}"
        if job.raw:
            (d / f"{name}_in.bin").write_bytes(job.raw)
        ok, buf = cv2.imencode(".png", page.image)
        if ok:
            (d / f"{name}_out.png").write_bytes(buf.tobytes())
        regions = []
        for r in getattr(page, "regions", []) or []:
            regions.append({
                "rect": [int(v) for v in getattr(r, "rect", (0, 0, 0, 0))],
                "direction": getattr(r, "direction", ""),
                "source": getattr(r, "source_text", ""),
                "target": getattr(r, "target_text", ""),
                "prob": round(float(getattr(r, "prob", 0.0)), 4),
                "kind": getattr(r, "kind", ""),
                "font_size": getattr(r, "font_size", 0),
            })
        meta = {
            "name": name,
            "at": stamp,
            "elapsed": round(time.time() - job.t0, 3),
            "size": [int(page.image.shape[1]), int(page.image.shape[0])],
            "request_config": job.request_cfg,
            "effective_config": cfg.to_dict(),
            "ignored_config_keys": job.ignored,
            "regions": regions,
            "page_meta": dict(getattr(page, "meta", {}) or {}),
        }
        (d / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info("debug dump %s (%d regions)", name, len(regions))
    except Exception:
        log.exception("debug dump failed")


def _sink(job: _Job, ev) -> None:
    """内核事件 → 队列；被取消时在阶段边界抛出，管线自然停在两步之间。"""
    if job.cancel.is_set():
        raise Aborted()
    job.q.put(("event", ev))


def _execute(job: _Job, gate: _Gate) -> None:
    """同步执行体：进闸门 → 跑管线 → 结果/错误放进 job。三个入口共用。"""
    bus = EventBus(sink=lambda ev: _sink(job, ev))
    try:
        try:
            gate.enter(job)
        except Aborted:
            job.cancelled = True
            return
        except _QueueFull:
            # 只有绕过 enqueue() 的路径会到这里；按"忙"回报，不抛穿线程
            job.error = "服务忙：排队已满"
            job.q.put(("error", job.error))
            return
        try:
            if job.cancel.is_set():
                raise Aborted()
            page = Page(image=job.image)
            Pipeline(job.cfg, bus).run(page)
            job.page = page
            if job.cfg.save_debug:
                _dump(job, page)
            job.q.put(("result", page.image))
        except Aborted:
            # 客户端已断开：不产生结果，闸门马上释放给下一页
            job.cancelled = True
            log.info("job cancelled after %.2fs", time.time() - job.t0)
        except Exception as exc:                  # 任何失败都以错误帧返回，不 5xx 给流式
            log.exception("pipeline failed")
            job.error = str(exc)
            job.q.put(("error", job.error))
        finally:
            gate.leave()
    finally:
        job.done.set()


def _stream(job: _Job) -> Iterator[bytes]:
    """把内核事件翻译成 ComicRead 帧。阶段名必须逐字一致，前端是字符串匹配。"""
    try:
        yield _frame(ST_PROGRESS, b"detection")
        last = "detection"
        while True:
            try:
                kind, payload = job.q.get(timeout=0.5)
            except queue.Empty:
                if job.done.is_set():
                    break
                continue
            if kind == "queue":
                yield _frame(ST_QUEUE, str(payload).encode("utf-8"))
            elif kind == "event":
                stage = getattr(payload, "stage", None)
                if stage and stage != last:
                    last = stage
                    yield _frame(ST_PROGRESS, stage.encode("utf-8"))
            elif kind == "result":
                yield _frame(ST_RESULT, _encode_png(payload))
                return
            elif kind == "error":
                yield _frame(ST_ERROR, str(payload).encode("utf-8"))
                return
            elif kind == "cancelled":
                return
        yield _frame(ST_ERROR, b"internal error: pipeline produced no result")
    finally:
        # 生成器被关闭（客户端断开 / 浏览器翻页）→ 让工作线程在下一个阶段边界退出
        if not job.done.is_set():
            job.cancel.set()


_WEB_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

# MMT 页面约定：ComicRead 从根路径源码里正则抠这个数组来填「翻译服务」下拉。
# 正则要求 `]` 后紧跟逗号，所以这里必须是一行 JS 对象字面量，不能换成 JSON 字段。
_MMT_SNIPPET = (
    "<script>const mmtCompat = {{ validTranslators: {}, note: \"mmt-compat\" }};</script>"
)


def _root_html(base: Config) -> str:
    """单页 UI + MMT 兼容数组（只列 available 的翻译器，与网页下拉同口径）。"""
    html = _WEB_INDEX.read_text(encoding="utf-8")
    caps = describe_capabilities(base, version="0.1.0")
    names = [t["id"] for t in caps.get("translators", []) if t.get("available")]
    snippet = _MMT_SNIPPET.format(json.dumps(names, ensure_ascii=False))
    if "</body>" in html:
        return html.replace("</body>", snippet + "\n</body>", 1)
    return html + snippet


def create_app(default_cfg: Config | None = None) -> FastAPI:
    app = FastAPI(title="ImageSmith", version="0.1.0")
    base = default_cfg or Config.load()
    # 跨源默认放行任意来源（"*"）：ComicRead 跑在漫画站页面里，跨源是常态，
    # 收紧成白名单对使用者是纯负担，所以默认值与 MMT 的行为一致。
    # 想收紧就配 cors_origins="https://a.example,https://b.example"；配空串则完全不注册中间件。
    origins = [o.strip() for o in (base.cors_origins or "").split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["*"],
        )
    gate = _Gate(base.max_concurrent, base.max_queue)
    app.state.gate = gate
    app.state.base_config = base

    @app.get("/", include_in_schema=False)
    def index(request: Request):
        """根路径一个地址两种表现，按 Accept 分流：

        * `Accept: application/json` → JSON（客户端把"能不能 GET 到根路径"
          当作连通性检查时，这条是明确的后路）
        * 其它（浏览器、`*/*`、ComicRead 的 GM_xmlhttpRequest）→ 单页 UI 的 HTML

        为什么默认是 HTML：ComicRead 选「Manga Image Translator」时会 GET 根路径，
        用正则从源码里抠 `validTranslators: [...]` 来填「翻译服务」下拉
        （MMT 的页面约定；见 MangaImageTranslator/index.ts 的 updateMitTranslators）。
        只返回 JSON 的话它永远抠不到，菜单恒空。
        """
        accept = request.headers.get("accept", "")
        if "application/json" in accept:
            return {"service": "imagesmith", "version": "0.1.0", "ok": True,
                    "docs": "/docs", "health": "/healthz", "ui": "/ui"}
        if _WEB_INDEX.is_file():
            return Response(_root_html(base), media_type="text/html")
        return {"service": "imagesmith", "version": "0.1.0", "ok": True,
                "docs": "/docs", "health": "/healthz", "ui": "/ui"}

    @app.get("/ui", include_in_schema=False)
    def ui():
        """单页 UI：不依赖 Node、不需要构建；直接读包内静态文件。"""
        return FileResponse(_WEB_INDEX, media_type="text/html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/healthz")
    def healthz():
        """健康检查顺便暴露"能不能真翻译"，省得配错了还以为在跑。

        密钥缺失时管线会一路静默降级（译文为空 → 输出等于原图），
        这是最坑的故障模式，所以这里直接报出来。
        """
        spec = registry.spec(base.translator)
        if spec is None:
            creds, degraded = False, True
        else:
            creds, reason, _ = registry.available(spec)
            degraded = not creds
        vision_on = False
        try:
            vision_on = resolve_vision(base)
        except (UnknownTranslator, UnsupportedVision):
            vision_on = False
        return {
            "ok": True,
            "service": "imagesmith",
            "translator": base.translator,
            "target_lang": base.target_lang,
            "credentials": creds,
            "degraded": degraded,
            "max_concurrent": base.max_concurrent,
            "max_queue": base.max_queue,
            "queue": gate.stats(),
            "cors_origins": origins,
            "debug_endpoints": bool(base.save_debug or base.debug_endpoints),
            "uptime_s": round(time.time() - _START, 1),
            "threads": base.threads,
            # 常驻内存：没有 docker stats 的机器（fnOS 前端）也能从这里看水位线
            "rss_mb": _rss_mb(),
            "inpainter": base.inpainter,
            "inpaint_max_edge": base.inpaint_max_edge,
            "ort_arena": base.ort_arena,
            # 内置默认值；客户端每次请求可以覆盖（请求永远赢）
            "detection_limit": base.detection_limit,
            "box_threshold": base.box_threshold,
            "unclip_ratio": base.unclip_ratio,
            "translate_onomatopoeia": base.translate_onomatopoeia,
            # 视觉：由翻译器档位决定（deepseek 纯文本 / deepseek-vision 强制看图），请求可显式覆盖
            "vision": vision_on,
            "vision_model": registry.vision_model(spec) if spec else "",
        }

    @app.get("/v1/models")
    def models():
        # 伪模型 id：客户端把它填进 model 字段即可，含义是"翻译这张图的文字"
        data = [
            # 官方名：OpenAI Images 客户端（Flare 等）按这个名字选模型
            {"id": "gpt-image-1", "object": "model", "created": 0, "owned_by": "imagesmith",
             "description": "图片文字翻译（OpenAI Images 兼容名）"},
            # 自定义名：早期接入方（ComicRead 等）还在用，保留兼容
            {"id": "image-translate", "object": "model", "created": 0, "owned_by": "imagesmith"},
            {"id": "image-translate-bubble", "object": "model", "created": 0, "owned_by": "imagesmith",
             "description": "只翻译气泡内文字，保留音效与压图拟声词"},
        ]
        return {"object": "list", "data": data}

    @app.get("/v1/capabilities")
    def capabilities():
        """服务端能力清单：参数声明表 + 可用翻译器/擦字器 + 输入上限。

        网页把它当唯一初始值（服务端默认），只把用户改过的项（diff）随任务下发；
        这样服务端改默认值，页面自动跟随，也不用再在 HTML 里抄一份 <option>。
        """
        return describe_capabilities(base, version="0.1.0")

    # ------------------------------------------------------------------
    # /debug/* 只在显式打开时注册（save_debug 落盘时也开，否则抓到的包没处看）
    if base.save_debug or base.debug_endpoints:
        _register_debug(app, base)

    _register_translate(app, base, gate)
    _register_openai(app, base, gate)

    return app

def _register_debug(app: FastAPI, base: Config) -> None:
    """调试抓包路由；save_debug 落盘时也要开，否则抓到的包没处看。"""
    # 调试抓包（save_debug: true 时才落盘；联调/召回率统计用）
    def _debug_root() -> Path:
        return Path(base.debug_dir or "debug")

    def _debug_file(name: str, suffix: str) -> Path:
        # name 来自 URL：白名单 + resolve 后必须仍在 debug 根目录内
        if ".." in name or not _DEBUG_NAME.match(name):
            raise HTTPException(status_code=404, detail="not found")
        root = _debug_root().resolve()
        p = (root / f"{name}{suffix}").resolve()
        if root != p.parent:
            raise HTTPException(status_code=404, detail="not found")
        return p

    @app.get("/debug/list")
    def debug_list(limit: int = 50):
        d = _debug_root()
        if not d.is_dir():
            return {"enabled": base.save_debug, "count": 0, "items": []}
        names = sorted({p.name.split(".")[0].replace("_in", "").replace("_out", "")
                        for p in d.glob("*_out.png")}, reverse=True)[: max(1, limit)]
        items = []
        for n in names:
            meta_path = d / f"{n}.json"
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            items.append({"name": n, "regions": len(meta.get("regions", [])),
                          "elapsed": meta.get("elapsed"), "size": meta.get("size")})
        return {"enabled": base.save_debug, "count": len(items), "items": items}

    @app.get("/debug/in/{name}")
    def debug_in(name: str):
        p = _debug_file(name, "_in.bin")
        if not p.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        with p.open("rb") as f:
            head = f.read(8)
        media = "image/png" if head.startswith(b"\x89PNG") else "application/octet-stream"
        return FileResponse(p, media_type=media, filename=f"{name}_in.png")

    @app.get("/debug/out/{name}")
    def debug_out(name: str):
        p = _debug_file(name, "_out.png")
        if not p.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p, media_type="image/png", filename=f"{name}_out.png")

    @app.get("/debug/meta/{name}")
    def debug_meta(name: str):
        p = _debug_file(name, ".json")
        if not p.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        return json.loads(p.read_text(encoding="utf-8"))


def _register_translate(app: FastAPI, base: Config, gate: _Gate) -> None:
    """图片翻译入口：帧流（ComicRead 用）与一次性返回整图。"""
        # ------------------------------------------------------------------
    # 1) ComicRead / MMT 帧流
    @app.post("/translate/with-form/image/stream")
    async def translate_stream(image: UploadFile = File(...), config: str = Form("{}")):
        try:
            requested_translator(config)
        except UnknownTranslator as exc:
            # 流式入口仍返回 200 + 错误帧：ComicRead 只解析帧，HTTP 400 会被显示成"连接失败"
            return StreamingResponse(
                iter([_frame(ST_ERROR, str(exc).encode("utf-8"))]),
                media_type="application/octet-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        overrides, ignored = parse_config(config)
        cfg = base.merged(overrides)
        try:
            resolve_vision(cfg)      # 没配视觉模型却要发图 → 明确报错帧，不猜
        except (UnknownTranslator, UnsupportedVision) as exc:
            return StreamingResponse(
                iter([_frame(ST_ERROR, str(exc).encode("utf-8"))]),
                media_type="application/octet-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            raw = _read_limited(image)
            img = _decode_image(raw)
        except _BadRequest as exc:
            # 流式入口永远 200：ComicRead 只解析帧，HTTP 400 会被它显示成"连接失败"
            return StreamingResponse(
                iter([_frame(ST_ERROR, str(exc).encode("utf-8"))]),
                media_type="application/octet-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        job = _Job(img, cfg, raw=raw, request_cfg=config, ignored=ignored)
        if not gate.enqueue(job):
            return _busy()
        threading.Thread(target=_execute, args=(job, gate), daemon=True).start()
        return StreamingResponse(
            _stream(job),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 同一份能力的"一次性返回整张图"版本（MMT 也有这个入口）
    @app.post("/translate/with-form/image")
    async def translate_once(image: UploadFile = File(...), config: str = Form("{}")):
        try:
            requested_translator(config)
        except UnknownTranslator as exc:
            return _error_body(str(exc), 400, "unsupported_translator")
        overrides, ignored = parse_config(config)
        cfg = base.merged(overrides)
        try:
            resolve_vision(cfg)
        except UnsupportedVision as exc:
            return _error_body(str(exc), 400, "unsupported_vision")
        try:
            raw = _read_limited(image)
            img = _decode_image(raw)
        except _BadRequest as exc:
            return _error_body(str(exc), 400, "invalid_image")
        job = _Job(img, cfg, raw=raw, request_cfg=config, ignored=ignored)
        if not gate.enqueue(job):
            return _busy()
        await run_in_threadpool(_execute, job, gate)
        if job.error:
            return _error_body(job.error, 500, "translation_failed")
        if job.page is None:
            return _error_body("translation produced no result", 500, "translation_failed")
        return Response(_encode_png(job.page.image), media_type="image/png")


_OPENAI_LANG_REGIONS = (
    ("zh-tw", "zh-tw"), ("zh-cn", "zh"), ("zh-hant", "zh-tw"), ("zh-hans", "zh"),
    ("ja-jp", "ja"), ("en-us", "en"), ("en-gb", "en"), ("ko-kr", "ko"),
)
_OPENAI_LANG_WORDS = (
    ("english", "en"), ("japanese", "ja"), ("korean", "ko"), ("chinese", "zh"),
    ("中文", "zh"), ("英文", "en"), ("日文", "ja"),
)


def _target_lang_from_prompt(prompt: str) -> str | None:
    """从 prompt 里识别目标语言：先认语言代码（客户端常传 "zh"/"ja"），再认语言名。"""
    low = (prompt or "").lower()
    for code, lang in _OPENAI_LANG_REGIONS:
        if code in low:
            return lang
    for code in ("zh", "ja", "en", "ko"):
        if re.search(rf"\b{code}\b", low):
            return code
    for word, lang in _OPENAI_LANG_WORDS:
        if word in low:
            return lang
    return None


def _register_openai(app: FastAPI, base: Config, gate: _Gate) -> None:
    """OpenAI Images 协议：edits 当翻译用，generations 挂告示牌。"""
    # ------------------------------------------------------------------
    # 2) OpenAI Images：把 /v1/images/edits 当成"图片翻译"
    @app.post("/v1/images/edits")
    async def openai_edits(request: Request):
        """OpenAI Images 兼容：multipart 为主（官方），JSON 与 image[] 作为兼容输入。"""
        expected = os.environ.get("IMAGESMITH_API_KEY", "").strip()
        if expected:
            auth = (request.headers.get("authorization") or "").strip()
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if token != expected:
                return _error_body("invalid api key", 401, "invalid_api_key")

        ctype = (request.headers.get("content-type") or "").lower()
        prompt, model, response_format, n = "", "gpt-image-1", "b64_json", 1
        if "application/json" in ctype:
            try:
                body = await request.json()
            except Exception:  # noqa: BLE001
                return _error_body("invalid JSON body", 400, "invalid_request")
            prompt = str(body.get("prompt") or "")
            model = str(body.get("model") or model)
            response_format = str(body.get("response_format") or response_format)
            try:
                n = int(body.get("n") or 1)
            except (TypeError, ValueError):
                n = 1
            images = body.get("images") or []
            url = ""
            if isinstance(images, list) and images:
                first = images[0]
                url = (str(first.get("image_url") or first.get("url") or "")
                       if isinstance(first, dict) else str(first))
            if not url.startswith("data:"):
                return _error_body("expected images[0].image_url as data: URI",
                                   400, "invalid_image")
            try:
                raw = base64.b64decode(url.split(",", 1)[1])
            except Exception:  # noqa: BLE001
                return _error_body("invalid base64 in image_url", 400, "invalid_image")
        else:
            form = await request.form()
            prompt = str(form.get("prompt") or "")
            model = str(form.get("model") or model)
            response_format = str(form.get("response_format") or response_format)
            try:
                n = int(form.get("n") or 1)
            except (TypeError, ValueError):
                n = 1
            upload = form.get("image") or form.get("image[]")
            if upload is None:
                return _error_body("missing image field", 400, "invalid_image")
            try:
                raw = _read_limited(upload) if hasattr(upload, "read") else bytes(upload)
            except _BadRequest as exc:
                return _error_body(str(exc), 400, "invalid_image")
        overrides: dict = {}
        lang = _target_lang_from_prompt(prompt)
        if lang:
            overrides["target_lang"] = lang
        cfg = base.merged(overrides)
        try:
            resolve_vision(cfg)
        except UnsupportedVision as exc:
            return _error_body(str(exc), 400, "unsupported_vision")
        try:
            img = _decode_image(raw)
        except _BadRequest as exc:
            return _error_body(str(exc), 400, "invalid_image")
        job = _Job(img, cfg, raw=raw)
        if not gate.enqueue(job):
            return _busy()
        await run_in_threadpool(_execute, job, gate)
        if job.error:
            return _error_body(job.error, 500, "translation_failed")
        if job.page is None:
            return _error_body("translation produced no result", 500, "translation_failed")
        png = _encode_png(job.page.image)
        item = {"b64_json": base64.b64encode(png).decode("ascii")} if response_format == "b64_json" else {"url": ""}
        return {"created": int(time.time()), "data": [item for _ in range(max(1, min(n, 4)))]}

    @app.post("/v1/chat/completions")
    async def openai_chat(request: Request):
        """OpenAI chat 兼容的图片解析（parseImage）：图片 → 原文 + 译文 + 版面 JSON。

        给 Kiss-Translator 这类"自己渲染"的客户端用：只跑检测/识别/合并/翻译，
        不擦字、不排版。纯文本对话不支持（明确 400，不假装能聊）。
        """
        expected = os.environ.get("IMAGESMITH_API_KEY", "").strip()
        if expected:
            auth = (request.headers.get("authorization") or "").strip()
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if token != expected:
                return _error_body("invalid api key", 401, "invalid_api_key")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error_body("invalid JSON body", 400, "invalid_request")

        text_prompt, img_raw = "", None
        for msg in body.get("messages") or []:
            content = msg.get("content")
            if isinstance(content, str):
                text_prompt += content
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        text_prompt += str(part.get("text") or "")
                    elif part.get("type") == "image_url":
                        url = str((part.get("image_url") or {}).get("url") or "")
                        if url.startswith("data:"):
                            try:
                                img_raw = base64.b64decode(url.split(",", 1)[1])
                            except Exception:  # noqa: BLE001
                                return _error_body("invalid base64 in image_url", 400, "invalid_image")
        if img_raw is None:
            return _error_body(
                "this endpoint only parses images (send an image_url data: URI); "
                "text-only chat is not supported", 400, "unsupported_capability")

        lang = _target_lang_from_prompt(text_prompt) or "zh"
        cfg = base.merged({"target_lang": lang})
        try:
            img = _decode_image(img_raw)
        except _BadRequest as exc:
            return _error_body(str(exc), 400, "invalid_image")
        try:
            page = await run_in_threadpool(lambda: Pipeline(cfg).parse_image(img))
        except Exception as exc:  # noqa: BLE001
            log.exception("parse_image failed")
            return _error_body(str(exc), 500, "translation_failed")

        items = []
        for i, r in enumerate(page.regions):
            quad = r.quad
            poly = quad.tolist() if hasattr(quad, "tolist") else [list(p) for p in quad]
            items.append({
                "id": f"r{i}", "type": "text", "order": i,
                "poly": poly,
                "text": r.source_text or "",
                "translation": r.target_text or "",
            })
        payload = {
            "text": "\n".join(r.source_text or "" for r in page.regions),
            "format": "text",
            "translation": {
                "text": "\n".join(r.target_text or "" for r in page.regions),
                "targetLanguage": lang,
                "format": "text",
            },
            "layout": {"regions": items},
        }
        now = int(time.time())
        return {
            "id": f"chatcmpl-{now}",
            "object": "chat.completion",
            "created": now,
            "model": str(body.get("model") or "gpt-image-1"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant",
                            "content": json.dumps(payload, ensure_ascii=False)},
                "finish_reason": "stop",
            }],
        }

    @app.post("/v1/images/generations")
    async def openai_generations(request: Request):
        """挂个告示牌：文生图我们不支持，但别让客户端以为服务挂了。

        很多"支持自定义 OpenAI 图片接口"的客户端会先探测这个端点，404 会被显示成
        "服务不可用"。这里返回结构化错误，用户至少知道该改用 /v1/images/edits。
        """
        return _error_body(
            "ImageSmith 只做图片文字翻译（图片 + 文字 → 改字后的图），"
            "不支持文生图；请改用 POST /v1/images/edits。",
            400,
            "unsupported_capability",
        )



def serve(host: str = "127.0.0.1", port: int = 8000, cfg: Config | None = None) -> None:
    import uvicorn

    # 必须单进程：每个 worker 都会各自加载一份 OCR/擦字模型（数百 MB），
    # 多 worker 在 NAS 上只会互相挤爆内存。并发靠进程内 max_concurrent 控制。
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info", workers=1)
