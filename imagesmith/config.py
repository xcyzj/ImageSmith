"""配置层：请求参数 > 服务端默认 > 内置默认。

字段名尽量与上游 manga-image-translator 对齐，方便 ComicRead 直接下发；不认识的键忽略，
不合法的值降级到默认值并告警——**永不因为配置报错**。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

from .params import PARAMS

Direction = Literal["auto", "horizontal", "vertical"]
Alignment = Literal["auto", "left", "center", "right"]


def _to_bool(v: Any) -> bool:
    """"false" / "0" / "no" / "off" 都要当 False——环境变量永远是字符串。"""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _get_path(d: dict, path: str):
    """按 "a.b.c" 取值；任一层不是 dict 或缺失就返回 None。"""
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
        if cur is None:
            return None
    return cur



@dataclass
class Config:
    # --- 语言 ---
    target_lang: str = "zh"
    source_lang: str = "auto"          # auto / jp / en / ...

    # --- 翻译 ---
    translator: str = "baidu"          # baidu / chatgpt / deepseek / ... / none
    # 兜底翻译源（逗号分隔）：主源失败（异常 / 整批全空）就按顺序换下一个。
    # 环境变量 IMAGESMITH_TRANSLATOR_FALLBACK=aliyun,deepl
    translator_fallback: str = ""
    translator_opts: dict[str, Any] | None = None
    # 视觉（把整页图一起发给多模态模型）三态：
    #   None  = 跟着配置走——该厂商配了 VISION_MODEL 就默认发图（ComicRead 不会请求图片，
    #           所以"配了就用"才是它想要的默认）；没配就永远纯文本。
    #   True  = 明确要发图；没配视觉模型 → 400 unsupported_vision（不猜、不降级）。
    #   False = 明确只发文本；即使配了视觉模型也按文本走。
    vision: bool | None = None

    # --- 检测 ---
    # 检测分辨率决定"小字/斜排能不能被切成完整一行"：1024 时 1.png 的
    # "3 POINTS IN SOCIAL STUDIES" 只剩 STUDIES，2048 才读全（见 BASELINE.md）。
    detection_limit: int = 2048        # 检测时最长边缩放上限
    detect_threshold: float = 0.3
    # manga 专用 det（.ocr_models_manga）比通用模型更敏感：0.45 才召回斜排小字/单字，
    # 0.6 会漏掉 1.png 的 "7 POINTS" 等行。通用 A 模型配 0.6，本项目已整体切到 manga。
    box_threshold: float = 0.45
    unclip_ratio: float = 2.3
    min_box_size: int = 3


    # --- OCR ---
    ocr_min_conf: float = 0.5
    # 页面级语种先验：先用 3 个大框探出本页用哪个识别器，其余框只跑那一个。
    # 主模型字典 0 谚文、韩文模型字典 0 假名，两个模型互斥且都有"不可能输出"的
    # 字符块，所以"输出里出现我没有的字"就是可靠的可疑信号，逐框兜底即可。
    # off = 回到每框双跑（改动前的行为），留作回滚与对照。
    ocr_lang_prior: str = "auto"

    # --- 推理内存 ---
    # ONNX Runtime 的 CPU arena 缓存中间张量换速度（快 5~10%），峰值会留在进程里。
    # 短时高占用可以接受，真正要治的是"闲置也不落"，所以这里保留 arena，
    # 每页跑完用 malloc_trim 把堆还回系统（见 core/mem.py）。
    ort_arena: bool = True
    # 擦字 ROI 的最长边上限：AOT 的激活峰值随 ROI 面积超线性增长（大 ROI
    # 单次擦除峰值 1689MB / 9.95s；限制到 512 后 270MB / 1.67s，小气泡完全不受影响，
    # 只有压在画面上的大块拟声词/旁白会被先缩小再放大回来）。
    inpaint_max_edge: int = 512
    # --- 合行 ---
    merge_gap_ratio: float = 0.9       # 相邻行合并阈值（相对较短边）
    merge_overlap_ratio: float = 0.12  # 气泡重叠合并阈值

    # 版面信号（CTD/Koharu）：给每个区域算透明泡/压图字的擦除方式并做实例合并。
    # 关闭后回到纯几何合并，单页快很多，但透明气泡/压图字的质量会下降；
    # 低性能 NAS 上用它做 A/B，不要把关闭当成默认质量档。
    signals: bool = True
    # CTD 推理后端：auto 依次试 OpenVINO → OpenCV → ONNX Runtime；ov/opencv/ort 可强制。
    # 同一份 ctd.onnx、同一 1024 输入：NAS i3 上 OV 0.88s /
    # OpenCV 6.5s / ORT 1.31.1 17.9s；本机 5700X OV 0.42s / ORT 0.67s / OpenCV 1.0s。
    # OV 的输出与 ORT 逐像素一致（二值化 IoU 1.0），所以默认排最前。
    ctd_backend: str = "auto"

    # --- 气泡检测 ---
    # auto = 模型存在就用、不存在退回"白色连通域"；off = 只用连通域；always = 缺模型就报错
    bubble_detector: str = "auto"
    bubble_threshold: float = 0.30
    bubble_model: str = ""             # 空 = assets/.bubble_models/detector.onnx

    # --- 擦字 ---
    inpainter: str = "auto"            # auto / flat / lama / aot / none
    mask_dilation: int = 7
    inpaint_padding: int = 6
    # 框外"深色墨线"的保护阈值：面积 >= 该值的深色连通块被当作线画（旁白框边框、气泡描边、
    # 粗排线）不擦；小于它的当作字形露在框外的碎笔画照擦。850 宽页面上框线通常 1500~5000px，
    # 字形碎块通常 <800px。
    ink_protect_min_area: int = 800
    # 擦除结果的羽化宽度（像素，高斯 sigma）。原实现固定 2.0，会沿掩码外多出 6px 半透明带，
    # 带内 1/4~2/3 的墨线被冲淡 → 气泡描边发虚、四角糊。默认 0.5 只做 1px 反锯齿。
    erase_feather: float = 0.5

    # --- 文本类型开关 ---
    # 拟声词/音效字（ドン、ッ、キャッ…）：默认保持原文，不擦不译。
    translate_onomatopoeia: bool = True
    # 压图大字（封面标题这类艺术字压在插画上）：默认不擦不写。擦了必然毁图——
    # 粗笔画遮住的画面面积太大，模型只能凭空发明内容（封面实测）。
    # 打开后恢复旧行为（照擦照译）。判据见 pipeline.is_art_text。
    erase_over_art: bool = False
    # 相切气泡（figure-8）里的同一句话：拼起来翻译再切回各自气泡
    stitch_bubbles: bool = True

    # --- 排版 ---
    direction: Direction = "auto"
    alignment: Alignment = "auto"
    font_path: str = ""
    font_size_min: int = 8
    font_size_max: int = 200
    # 可读性下限：宁可轻微出框，也不要把字压成 10px 看不清
    font_size_readable: int = 12
    line_spacing: float = 1.18
    font_color: tuple[int, int, int] | None = None   # None = 按底色自动选

    # --- 运行 ---
    threads: int = 0                   # 0 = 自动
    verbose: bool = False
    host: str = "127.0.0.1"            # serve 监听地址：默认只听本机（manga-image-translator 同款），要对外必须显式 --host 0.0.0.0
    port: int = 8000                   # serve 端口
    max_concurrent: int = 1            # 同时翻译的页数；默认 1（与 manga-image-translator 一致），CPU 核多可调高
    max_queue: int = 32                # 排队上限：满了一律 503，防止连发几百张把内存吃光
    cors_origins: str = "*"            # 跨源白名单（逗号分隔）。默认 * = 放行任意来源（ComicRead 开箱可用）；
                                       # 想收紧就填具体 origin，例如 "https://manga.example"；空串 = 不注册 CORS
    # 调试抓包：把收到的原图、产出的译图、识别到的文本落盘，用于"前后对比"和召回率统计
    save_debug: bool = False
    debug_dir: str = "debug"
    # /debug/* 只读端点：默认不注册；save_debug=true 时也会注册（抓包总得有地方看）
    debug_endpoints: bool = False

    # ---------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Config":
        """宽容解析：只认声明表里的键，类型不对/枚举不认识就保留默认值。"""
        raw = dict(d or {})
        cur = cls()
        known = {f.name for f in fields(cls)}

        flat: dict[str, Any] = {}
        # 1) 声明表驱动的键名解析：自己的字段名优先，其次是 manga-image-translator 等别名。
        #    以前这里手写了一遍 manga-image-translator 嵌套映射，与 compat.py 各写一份，容易漂。
        for p in PARAMS:
            for path in p.paths:
                value = _get_path(raw, path)
                if value is None:
                    continue
                got = p.coerce(value)
                if got is not None:
                    flat[p.key] = got
                    break
        # 2) 同名字段直接透传：平铺写法优先于嵌套别名（d 里显式写了
        #    detect_threshold / mask_dilation / translator 就该用它）。
        for k, v in raw.items():
            if k in known and not isinstance(v, dict):
                flat[k] = v
        # 3) 透传可能带进来 "CHS" / "false" 这类原值，再按声明表归一一次；
        #    归一失败（未知枚举）就丢掉，保留默认值。
        for p in PARAMS:
            if p.key in flat:
                got = p.coerce(flat[p.key])
                if got is None:
                    flat.pop(p.key)
                else:
                    flat[p.key] = got

        # detection_size 是"最长边上限"，小到 64 以下一定是客户端按像素传错了
        if flat.get("detection_limit", cur.detection_limit) < 64:
            flat["detection_limit"] = cur.detection_limit

        # 4) 非参数字段的宽容类型转换（host/port/save_debug/font_color 等）
        clean: dict[str, Any] = {}
        for k, v in flat.items():
            if k not in known or v is None:
                continue
            if k == "vision":
                # 三态字段：默认 None，不能按"默认值的类型"判断
                if isinstance(v, bool):
                    clean[k] = v
                elif isinstance(v, str):
                    clean[k] = _to_bool(v)
                continue
            cur_type = type(getattr(cur, k))
            if cur_type is bool:
                clean[k] = _to_bool(v)
            elif cur_type is int and isinstance(v, (int, float, str)):
                try:
                    clean[k] = int(float(v))
                except (TypeError, ValueError):
                    pass
            elif cur_type is float and isinstance(v, (int, float, str)):
                try:
                    clean[k] = float(v)
                except (TypeError, ValueError):
                    pass
            elif cur_type is str:
                # "off"/"on" 这类值会被 YAML/env 解析成 bool，对字符串字段要还原回枚举
                if isinstance(v, bool):
                    clean[k] = str(v)
                elif isinstance(v, (int, float)):
                    clean[k] = str(v)
                else:
                    clean[k] = v
            else:
                clean[k] = v
        return replace(cur, **clean)

    # ---------------------------------------------------------------
    # 配置来源（后写的覆盖先写的）
    #   内置默认
    #   < 配置文件（YAML 子集 / JSON）
    #   < IMAGESMITH_CONFIG（整段 JSON）
    #   < IMAGESMITH_<字段名大写>（逐项，Docker 最常用）
    #   < 请求参数（协议层带过来的，永远最高）
    # ---------------------------------------------------------------
    ENV_PREFIX = "IMAGESMITH_"
    CONFIG_PATHS = ("imagesmith.yml", "imagesmith.yaml", "config.yml", "config.yaml")

    @classmethod
    def from_env(cls) -> "Config":
        return cls.load()


    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        cfg = cls()
        cfg = cfg.merged(_read_config_file(path))
        cfg = cfg.merged(_json_env())
        cfg = cfg.merged(_field_env())
        cfg = cfg.merged(_auto_threads(cfg))
        return cfg

    def to_yaml(self) -> str:
        """导出成可直接当 imagesmith.yml 用的文本（含注释分组）。"""
        lines = ["# ImageSmith config: built-in defaults with the currently effective values", ""]
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("translator_opts",) and v is None:
                v = {}
            lines.append(f"{f.name}: {_dump_scalar(v)}")
        return "\n".join(lines) + "\n"

    def merged(self, request: dict[str, Any] | None) -> "Config":
        """服务端默认 + 请求覆盖（请求永远赢）。"""
        if not request:
            return self
        return Config.from_dict({**self.to_dict(), **request})

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ---------------------------------------------------------------------------
# 极简 YAML 子集解析：只要嵌套 map + 标量就够了，故意不引入 PyYAML
# （镜像体积、以及"pip 装不上"的老环境都可能出问题）
# ---------------------------------------------------------------------------
def _strip_comment(line: str) -> str:
    out, quote = [], ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _parse_scalar(raw: str):
    s = raw.strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    # 注意：只认 null / ~。"none" 是枚举值（translator: none、inpainter: none），
    # 早期把它当 null 会让这两个开关在 yml 里静默失效。
    if low in ("null", "~"):
        return None
    if s.startswith("[") or s.startswith("{"):
        try:
            return json.loads(s)
        except ValueError:
            return s
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            continue
    return s


def parse_yaml(text: str) -> dict:
    """解析 YAML 的嵌套 map 子集；遇到列表直接忽略（配置里没有列表）。"""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip() or line.lstrip().startswith("- "):
            continue
        indent = len(line) - len(line.lstrip())
        content = line.strip()
        if ":" not in content:
            continue
        key, _, val = content.partition(":")
        key = key.strip().strip("'\"")
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val.strip():
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val)
    return root


def _dump_scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    s = str(v)
    return s if s and all(c.isalnum() or c in "-_./:" for c in s) else json.dumps(s, ensure_ascii=False)


def _read_config_file(path: str | os.PathLike | None) -> dict:
    candidates: list[os.PathLike | str] = []
    if path:
        candidates.append(path)
    env_path = os.environ.get("IMAGESMITH_CONFIG_FILE")
    if env_path:
        candidates.append(env_path)
    candidates.extend(Config.CONFIG_PATHS)
    candidates.append("/etc/imagesmith/config.yml")
    for c in candidates:
        try:
            p = os.fspath(c)
            if not os.path.isfile(p):
                continue
            text = open(p, encoding="utf-8").read()
        except OSError:
            continue
        try:
            if p.endswith(".json"):
                return json.loads(text)
            return parse_yaml(text)
        except (ValueError, TypeError):
            continue
    return {}


def _json_env() -> dict:
    raw = os.environ.get("IMAGESMITH_CONFIG")
    if not raw:
        return {}
    try:
        got = json.loads(raw)
        return got if isinstance(got, dict) else {}
    except (ValueError, TypeError):
        return {}


def _auto_threads(cfg: "Config") -> dict:
    """并发 > 1 且用户没指定 threads 时，自动按并发数切分线程。

    单页已经能占满物理核；如果只把 `max_concurrent` 调高、threads 仍是 0（auto，
    每页开满），4 并发就是 64 线程抢 8 核 —— 比串行还慢（13.89s vs 10.53s
    是单页 16 线程的代价）。所以并发 > 1 时给每页留出份额：
    `threads = max(2, 逻辑核 // (2 × 并发))`（16 逻辑核最优：2 并发→4、4 并发→2）。
    显式设置过 threads 的用户不受影响。
    """
    if int(getattr(cfg, "max_concurrent", 1) or 1) <= 1:
        return {}
    if int(getattr(cfg, "threads", 0) or 0) != 0:
        return {}
    cores = os.cpu_count() or 4
    return {"threads": max(2, cores // (2 * int(cfg.max_concurrent)))}


def _field_env() -> dict:
    """IMAGESMITH_TARGET_LANG=ja / IMAGESMITH_TRANSLATE_ONOMATOPOEIA=1 这种逐项覆盖。"""
    known = {f.name for f in fields(Config)}
    out: dict = {}
    for key, val in os.environ.items():
        if not key.startswith(Config.ENV_PREFIX):
            continue
        name = key[len(Config.ENV_PREFIX):].lower()
        if name in known:
            out[name] = _parse_scalar(val)
    return out