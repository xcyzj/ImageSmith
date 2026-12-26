"""推理后端：默认 OpenVINO，不可用/编译失败时自动回退 ONNX Runtime。

为什么要这一层（实测）：
  NAS i3-8100   CTD 17.9s → 0.88s（20×），LaMa 2.97s → 2.25s（1.32×）
  本机 5700X    CTD 1.64×、det 1.52×、LaMa 1.27×、rec 1.02×
  CTD 输出二值化后逐像素一致（IoU 1.0），其余 maxdiff < 1e-3

ORT 在 i3 上只有 CTD 崩（其余模型只慢 2–3 倍，符合 CPU 差距），说明是模型
特定的内核选路问题；OV 把它修好了。但 OV 是 252MB 的可选依赖，所以：
  默认 auto（有 OV 就用）→ 失败回退 ORT，绝不因为缺依赖跑不起来。
  rec 显式 prefer="ort"：收益仅 2%，且要用 ORT 的 custom_metadata_map。

环境变量：
  IMAGESMITH_BACKEND=auto|ov|ort   全局默认（默认 auto）
  IMAGESMITH_OV_DEVICE=CPU|GPU     默认 CPU
  IMAGESMITH_OV_CACHE=<dir>        编译缓存目录（默认 ~/.cache/imagesmith_ov）
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

_CORE = None
_OV_RESOLVED = False


def ov_core():
    """惰性拿 OpenVINO Core；不可用返回 None（只探测一次）。"""
    global _CORE, _OV_RESOLVED
    if _OV_RESOLVED:
        return _CORE
    _OV_RESOLVED = True
    try:
        import openvino as ov

        _CORE = ov.Core()
        log.info("openvino %s 可用，devices=%s", ov.__version__, _CORE.available_devices)
    except Exception as exc:  # noqa: BLE001 - 缺依赖是正常路径
        log.info("openvino 不可用，回退 ONNX Runtime（%s）", exc)
        _CORE = None
    return _CORE


def _cache_dir() -> str | None:
    """OV 编译缓存目录。

    没有缓存时每次进程启动都要重新 compile_model，实测 CTD/det/LaMa 各多花
    0.7–0.8s（本机整页反而从 6.3s 涨到 8.7s）。

    顺序：显式指定 → 项目内 `.cache/` → 用户缓存目录。**不用 tempfile.gettempdir()**：
    在 WorkBuddy 沙箱里 TMP 被设成工作目录，缓存会直接落到项目根（实测 301MB）。
    项目内 `.cache/` 已进 .gitignore，容器里工作目录只读时会自动落到下一个候选。
    """
    root = Path(__file__).resolve().parents[2]
    cands: list[str] = []
    if os.environ.get("IMAGESMITH_OV_CACHE"):
        cands.append(os.environ["IMAGESMITH_OV_CACHE"])
    cands.append(str(root / ".cache" / "imagesmith_ov"))
    if os.environ.get("LOCALAPPDATA"):
        cands.append(str(Path(os.environ["LOCALAPPDATA"]) / "imagesmith_ov"))
    cands.append(str(Path.home() / ".cache" / "imagesmith_ov"))

    for d in cands:
        try:
            Path(d).mkdir(parents=True, exist_ok=True)
            return d
        except Exception:  # noqa: BLE001 - 换下一个候选
            continue
    log.info("OV 缓存目录都不可写，本次不缓存编译结果（每次启动会重新编译）")
    return None


class _Port:
    """把 OV 的 Input 包装成 ORT NodeArg 的常用字段（name / shape）。"""

    def __init__(self, port):
        self._port = port
        self.name = port.get_any_name()
        try:
            self.shape = list(port.get_shape())
        except Exception:  # 动态维会抛，用 -1 表示
            self.shape = [d.get_length() if d.is_static else -1
                          for d in port.get_partial_shape()]


class OVSession:
    """OpenVINO 会话，接口对齐 `onnxruntime.InferenceSession.run()`。

    调用点都是 `sess.run(None, {"name": arr})`，这里按输入名映射到 OV 的
    port，输出按模型声明顺序返回 ndarray 列表，所以上层代码零改动。
    """

    backend = "ov"

    def __init__(self, path: str | Path, device: str = "CPU", threads: int = 0,
                 convert: bool = False):
        core = ov_core()
        if core is None:
            raise RuntimeError("openvino 不可用")
        cfg = {}
        cache = _cache_dir()
        if cache:
            cfg["CACHE_DIR"] = cache
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = str(int(threads))
        if convert:
            # QDQ 量化动态模型（LGLaMa）：OV 直接 compile_model(onnx) 的动态 shape
            # 路径会出棋盘噪声；先 convert_model 建模再编译则与 ORT 输出一致。
            import openvino as ov

            model = ov.convert_model(str(path))
            self._model = core.compile_model(model, device, cfg)
        else:
            self._model = core.compile_model(str(path), device, cfg)
        self._inputs = list(self._model.inputs)
        self._outputs = list(self._model.outputs)
        self._req = self._model.create_infer_request()

    def run(self, output_names, feed):
        feeds = {}
        order = list(feed)
        for i, port in enumerate(self._inputs):
            name = port.get_any_name()
            feeds[port] = feed[name] if name in feed else feed[order[i]]
        res = self._req.infer(feeds)
        return [res[o] for o in self._outputs]

    def get_inputs(self):
        return [_Port(p) for p in self._inputs]

    def get_outputs(self):
        return [_Port(p) for p in self._outputs]


def make_session(path: str | Path, threads: int = 0, arena: bool = True,
                 prefer: str | None = None, convert: bool = False):
    """建推理会话：默认优先 OV，失败回退 ORT。

    prefer="ort" 强制走 ONNX Runtime（rec 这类收益极低的模型用）。
    convert=True 让 OV 走 convert_model（LGLaMa 这类 QDQ 量化动态模型需要）。
    """
    mode = (prefer or os.environ.get("IMAGESMITH_BACKEND") or "auto").lower()
    if mode != "ort" and ov_core() is not None:
        try:
            return OVSession(path, device=os.environ.get("IMAGESMITH_OV_DEVICE", "CPU"),
                             threads=threads, convert=convert)
        except Exception as exc:  # noqa: BLE001 - 编译失败只降级
            if mode == "ov":
                raise
            log.warning("OV 编译 %s 失败，回退 ORT：%s", Path(path).name, exc)

    from .ortenv import make_session as _ort_session

    return _ort_session(path, threads=threads, arena=arena)
