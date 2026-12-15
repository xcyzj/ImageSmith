# ImageSmith 设计文档

> **本项目由 AI 重构。** 本仓库的代码由 AI 代理（DeepSeek Harness）在人类指导下重写生成，原始项目为 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）。本项目与其无隶属关系，但**基于其架构与部分源码移植**，因此同样以 GPL-3.0 发布。完整来源见文末《借物表》。

- 文档版本：v0.2（2026-11-08）
- 状态：**P0 内核已跑通**（见 §13），设计其余部分待随实现逐步校正
- 目标平台：x86_64 Linux / Docker（无独显）、Windows 可选
- 许可：**GPL-3.0**（已确认永不闭源）

---

## 1. 一句话定位

**一台与外壳无关的图像文字翻译管线：能被任意外壳调用，也能扮演成任意外壳期望的样子。**

> 定位不止漫画：任何「图里有字、需要换成另一种语言并原位重绘」的场景（漫画、条漫、游戏截图、说明书、海报、商品图）都是目标。
> 定位不止一个入口：ComicRead 只是众多接入之一。同一内核要能接传统翻译与 LLM 翻译、能把结果交回 ComicRead、也能伪装成图片 AI 接口供只支持那类接口的产品使用。见 §5。

不是 MMT 的加速版，也不是它的界面重做版。它要解决 MMT 三个结构性问题：

1. **重**：镜像 15GB，因为基础镜像带 CUDA 版 PyTorch，且启动时无条件下载全部模型；
2. **慢**：自研自回归 OCR 在 CPU 上 2.5s/页，擦字 4–12s/页；
3. **封闭**：配置完全由前端下发，服务端无法定默认值；协议只有一种。

---

## 2. 目标与非目标

### 2.1 目标

| # | 目标 | 验收标准 |
|---|---|---|
| G0 | **接口优先，内核零协议知识** | 内核源码 `grep -ri comicread` 为空；新接入只改 `adapters/` + 路由表 |
| G1 | 兼容 ComicRead 现有脚本，零改动 | 用真实录制请求回放，逐字节比对响应帧；**配置枚举不认识时必须降级，禁止 4xx/5xx** |
| G2 | 支持 OpenAI Images 协议 | `/v1/images/edits` 可直接被只支持 OpenAI 的工具调用 |
| G3 | i3-8100 上 3–5s/页 | 同图同机基准，中位数 ≤5s（含 2–3 页并发） |
| G4 | 镜像 ≤600MB | `docker image ls` 实测 |
| G5 | 排版与擦字不劣于 MMT | 100 页 A/B 盲评，不劣于当前 MMT 真实配置 |
| G6 | 模型可插拔，加模型不重建镜像 | 挂载目录 + manifest 即可新增 |
| G7 | 服务端可定默认配置 | 请求 > 服务端默认 > 内置，三层覆盖 |
| G8 | 开源、可复现构建 | GPL-3.0，README 含借物表与 AI 声明 |

### 2.2 非目标

- 不做桌面 GUI（koharu 走的就是那条路，我们不做）
- 不提供 Windows 原生安装包（只出 Docker 镜像 + pip 可安装的 Python 包）
- 不做模型训练（只做推理集成）
- 不强制 GPU；GPU 只作为可选加速路径
- 不做上色、超分（保留接口，不默认开启）
- 不复刻 MMT 的 `front/`（v2 前端）与 `MangaStudio`（另一产品）

---

## 3. 实测基线（本设计的全部数字来源）

环境：fnOS NAS，Intel i3-8100（4 核 4 线程），Docker，无独显；对照机 Ryzen 7 5700X。

### 3.1 MMT 真实配置（ComicRead 实际下发）

```json
{
  "translator": {"translator": "baidu", "target_lang": "CHS"},
  "detector": {"detector": "default", "detection_size": 1024},
  "ocr": {"ocr": "48px"},
  "inpainter": {"inpainter": "default", "inpainting_size": 1024},
  "kernel_size": 3, "mask_dilation_offset": 20,
  "box_threshold": 0.8, "unclip_ratio": 2.3
}
```

- 单页耗时：**13.2 / 15.0 / 15.8 / 16.0 / 17.7 / 22.8 s**，均值 ≈16.7s
- 各阶段（独立测量，同机）：检测 1.66–3.36s（均值 1.99）、OCR 0–4.96s（均值 2.48）、擦字 4.12s（AOT@768）/ 11.6–12.7s（LaMa@1024）、排版 1.3–1.4s
- 质量：排版良好；**漏检严重**——2.png 检测 9 框仅出 3 段文本，英文页整页 0 框

### 3.2 PP-OCRv6 small（原型候选；2026-11-12 起默认用 manga 变体，见 §13.10）

| 指标 | i3-8100 | Ryzen 5700X |
|---|---|---|
| 检测 | 0.50–0.57s | 0.103s |
| 识别（13 框） | 0.14–0.46s | 0.049s |
| 合计 | **0.73s**（预热 0.70–0.82） | 0.174s |

- 模型体积：det 9.93MB + rec 21.23MB + dict 75KB
- 质量：日文横排全对；竖排需**旋转 90° 逆时针**再识别（置信度 0.97–1.00）
- 与 MMT 48px 对比：**快 6×**；日文准确率持平；英文页与细小气泡**召回显著更好**

### 3.3 原型端到端（Ryzen）

OCR 0.2–0.7s + 翻译 0.5–1.6s + 擦字 0.4–2.2s + 排版 0.1–0.3s ≈ **1.5–2.5s/页**

---

## 4. 总体架构

```
┌──────────────────────────────────────────────────────────┐
│  接入层 contracts/                                        │
│  ComicRead 适配器 │ OpenAI Images 适配器 │ REST │ Web UI    │
└───────────────┬──────────────────────────────────────────┘
                │  统一中间表示 IR（Page / Region）
┌───────────────▼──────────────────────────────────────────┐
│  内核 pipeline/                                           │
│  detect → ocr → textline_merge → translate → mask         │
│         → inpaint → render                                │
│  统一事件流：stage / progress / error / queue              │
└───────────────┬──────────────────────────────────────────┘
                │  按 key 解析
┌───────────────▼──────────────────────────────────────────┐
│  模型层 models/                                           │
│  注册表 registry + manifest.json + ONNX Runtime           │
└───────────────┬──────────────────────────────────────────┘
                │  三层覆盖
┌───────────────▼──────────────────────────────────────────┐
│  配置层 config/                                           │
│  请求参数 > 服务端默认 > 内置默认；宽容解析                 │
└──────────────────────────────────────────────────────────┘
```

### 4.1 中间表示 IR

管线内部只认 IR，不认任何协议：

```python
@dataclass
class Region:
    quad: np.ndarray        # 4x2 四边形（原图坐标系）
    direction: Literal["h", "v"]
    source_text: str
    target_text: str
    prob: float
    font_size: int          # 由 textline_merge 推定
    fg_color: tuple
    bg_color: tuple
    mask: np.ndarray | None # 擦除掩码

@dataclass
class Page:
    image: np.ndarray
    regions: list[Region]
    meta: dict              # 语言、目标语言、耗时统计
```

**设计原则**：接入层只做「协议 → IR」和「IR → 协议」的翻译，不含任何业务逻辑；内核不 import 任何协议模块。这样以后接 Tachiyomi、ichigo、chat-completions 只需加一个 adapter 文件。

---

## 5. 接入层：接口优先，不为任何单一项目写逻辑

> **这是本项目的头号架构红线。**
> ComicRead 只是「能被谁调用」的一个例子。ImageSmith 的本体是**一台翻译管线**，它必须能被任意外壳调用，也必须能扮演成任意外壳期望的样子。任何「因为 ComicRead 是这样所以内核这样」的代码都是设计事故。

### 5.0 三条不可违背的规则

1. **内核不知道调用者是谁。** `pipeline/`、`models/`、`translators/` 里不允许出现 `comicread` / `openai` / 任何协议名。协议名只允许出现在 `adapters/` 目录里。
2. **适配器是纯翻译层。** 一个适配器只做两件事：把外部请求解析成 `Job`（IR + 配置），把内核事件序列化成外部协议要的字节。它不做检测、不做翻译、不做排版，也不改变管线顺序。
3. **能力靠探测，不靠硬编码。** 适配器声明自己支持什么（流式？多图？进度？鉴权？），内核按声明分发；外部传来不认识的字段/枚举 → 忽略或降级 + 告警，**永不 4xx/5xx**。

### 5.1 接入矩阵（入向 = 谁能调我们）

| 适配器 | 入口 | 状态 | 说明 |
|---|---|---|---|
| **ComicRead**（MMT 兼容） | `POST /translate/with-form/image/stream` | 首期 | 帧流 + 阶段名，必须逐字兼容 |
| **OpenAI Images** | `/v1/images/edits`、`/v1/images/generations`、`/v1/models` | 已实现 | 给「只支持图片 AI 接口」的产品用，见 §5.4；`generations` 只挂告示牌 |
| **OpenAI Chat（多模态）** | `/v1/chat/completions` | 预留 | 把图当 image_url 发来、要回图的能力，后续接 |
| **REST** | `POST /translate` | **未实现** | JSON 入 / JSON 出，给脚本与二次开发；当前脚本可直接调 `/translate/with-form/image` |
| **Web UI** | `GET /`、`/ui` | 已实现 | 浏览器给单页（拖拽 / 队列 / 前后对比），脚本仍拿 JSON；见 §13.5 |
| **CLI** | `imagesmith translate a.png -o out/` | 首期 | 批量与自动化；也是 P1「内核跑通」的第一个外壳 |
| 目录监听 / 批处理 | `--watch dir` | 可选 | 与 CLI 共用内核 |
| Tachiyomi / Mihon、ichigo 等 | 各自协议 | 后期 | **只加适配器文件，不改内核** |
| Telegram / 自建 bot | webhook | 后期 | 同上 |

### 5.2 输出矩阵（出向 = 我们能把结果交给谁）

同一次翻译的产物有三种形态，互相独立、可同时开启：

| 形态 | 形态定义 | 谁来消费 |
|---|---|---|
| **图像**（默认） | 擦字 + 排版的成品图 | ComicRead、Web、CLI、任何看图的东西 |
| **结构化文本** | 每个 region 的原文/译文/框/方向/置信度 JSON | 二次开发、语料回收、质量评测 |
| **能力伪装** | 按外部协议的形状返回（如 OpenAI Images 的 `b64_json`） | 只认图片 AI 接口的产品 |

> 三者都由**同一个 IR** 派生，不允许为某一种形态单独跑一遍管线。

### 5.3 ComicRead 适配器（MMT 兼容层）

**请求**：`POST /translate/with-form/image/stream`，`multipart/form-data`

- `image`：图片字节
- `config`：MMT 配置对象的 JSON 字符串

**响应**：分帧流，每帧 = 1 字节状态 + 4 字节大端长度 + n 字节载荷

| 状态 | 含义 |
|---|---|
| 0 | 结果图 |
| 1 | 进度（载荷就是阶段名，不带百分比） |
| 2 | 错误 |
| 3 | 排队中 |
| 4 | 等待实例 |

阶段名序列：`detection → ocr → textline_merge → translating → mask-generation → inpainting → rendering`

**实现要点**：

- 帧必须**边算边发**，不能算完再发，否则 ComicRead 的进度条失效
- 阶段名必须与上表逐字一致（前端按字符串匹配）
- 收到不认识的 config 字段：**忽略**；不认识的枚举值：**降级到默认**并记 warning。这是硬红线——hgmzhn/manga-translator-ui 就是因为强制 `X-Session-Token` 且删掉了传统翻译器，才接不上 ComicRead

### 5.4 OpenAI Images 适配器

| 端点 | 行为 |
|---|---|
| `POST /v1/images/edits` | **主力**。接收 `image` + 可选 `mask` + `prompt`（从中解析目标语言，如 "translate to Chinese"），返回译图 |
| `POST /v1/images/generations` | 无输入图，无法翻译 → 返回结构化 400 并说明应改用 `/edits` |
| `GET /v1/models` | 暴露伪模型 id（如 `image-translate`），让客户端能做能力探测 |

- 响应：`{"created": <ts>, "data": [{"b64_json": "..."}]}`
- 遵守 `response_format`（b64_json / url，url 当前返回空串）与 `n`（夹在 1–4）；`size` 忽略（尺寸由原图决定）
- 鉴权未实现（本地部署不强制；公网暴露请在前面放反代）
- `partial_images` 尚未映射到进度事件
- **目标语言从 `prompt` 里解析**，解析不出就用服务端默认；`prompt` 里的其他指令（"make it blue"）一律忽略，不试图理解

### 5.5 其余

- `POST /translate`：**未实现**（按 §5.2 的结构化文本形态设计）。脚本现在可直接用 `POST /translate/with-form/image` 或 `/v1/images/edits`
- `GET /`：一份代码两种表现——浏览器（`Accept` 含 `text/html`）拿单页 UI，脚本/客户端仍拿 `{"service","version","ok","docs","health","ui"}`；`/ui` 永远返回页面。**不引入 Node 运行时**，见 §13.5
- `GET /healthz`、`GET /v1/models`：探活与能力查询

### 5.6 新增一个接入要写什么（契约）

适配器最小形状（`adapters/base.py`）：

```python
class Adapter(Protocol):
    name: str                      # "comicread" / "openai_images" / ...
    capabilities: Capabilities     # stream / batch / progress / auth / mask

    async def parse(self, request) -> Job:          # 协议 → IR + 配置
        ...

    async def emit(self, events: AsyncIterator[Event]) -> AsyncIterator[bytes]:
        ...                                          # 内核事件 → 协议字节
```

注册表：`ADAPTERS: dict[str, Adapter]`，路由在 `server/app.py` 里按路径挂载。
**新接入的验收标准只有三条**：①能在不碰 `pipeline/` 的前提下工作；②不认识的输入降级而不报错；③有回放测试（录制真实请求 → 断言输出形状）。

### 5.7 反硬编码自检（每次提交前问）

- 内核里能不能 `grep -ri comicread` 搜到？搜到就是错。
- 新接入是否只改了 `adapters/` + 路由表？改了别的就说明抽象漏了。
- 有没有为了某个客户端的怪癖在管线里加 `if`？有就抽成配置项或能力标志。

### 5.8 我们已知什么、不知道什么（兼容层的信息缺口）

> 兼容层不是靠猜写出来的，是靠**录包**写出来的。下面这张表决定「哪些可以先写、哪些必须等证据」。

| 对象 | 已知 | 未知（必须靠实测补） | 处理 |
|---|---|---|---|
| **ComicRead** | 端点、multipart 字段、帧格式、5 个状态码、7 个阶段名、真实 config JSON（已录制） | 边界情况：超时重试、多页并发上限、实例等待 | **已够写**，先做，回放兜底 |
| **OpenAI Images 规范** | 端点、字段、响应体、鉴权（公开且稳定） | 各客户端**只调用哪个子集**；`size` 的取值集合；`mask` 语义；`n>1`；`response_format=url` 的托管方式 | 按规范全集实现 + 宽容解析；真实客户端报错再补 |
| **"图片 AI" 方言** | 多数产品照抄 OpenAI | 谁家改了字段名/返回结构；谁要特定 model id | **不猜**：等真实需求，先留 `dialect` 配置与映射表 |
| **Chat 多模态** | 消息结构 | 图片回传方式五花八门（链接/base64/工具调用） | 预留，不实现 |
| **Tachiyomi/Mihon、ichigo、Telegram、ComfyUI 节点** | 存在这类需求 | **全部未知** | 明确不做，直到有用户给出真实抓包 |

**取证流程（新增接入时照做）**：①拿到真实客户端 → ②抓包/看文档 → ③写 `tests/fixtures/<name>/` 里的请求样本 → ④适配器只需让回放通过 → ⑤不通过就说明信息还不够，回去补，**不要改内核**。

**结论**：兼容层是低风险高确定性的活，但它的信息量取决于用户。内核（翻译质量、排版、擦字）才是不可外包的深水区——所以路线图把内核放前面（§14）。

## 6. 配置层

### 6.1 三层覆盖

`请求参数 > 服务端默认（环境变量 / config 文件） > 内置默认`

这是 MMT 最大的设计缺陷（配置 100% 由前端决定，服务端无法设默认），必须修掉。

### 6.2 必须保留的枚举（**只保名字，不保权重**）

| 枚举 | 必须接受的值 | 我们的实现 |
|---|---|---|
| `Renderer` | default, manga2eng, manga2eng_pillow, none | 前两个真实实现；pillow 映射到 default；none 跳过 |
| `Alignment` | auto, left, center, right | 全实现 |
| `Direction` | auto, horizontal, vertical | 全实现 |
| `Detector` | default, dbconvnext, ctd, craft, paddle, none | default 用 PP 检测；其余别名映射到 default |
| `Ocr` | 32px, 48px, 48px_ctc, mocr | **全部映射到 ppocr-v6**；mocr 后续可接真 manga-ocr |
| `Inpainter` | default, lama_large, lama_mpe, sd, none, original | default→LaMa；lama_*→LaMa；sd→降级 LaMa；none/original 跳过 |
| `Translator` | 29 个值（见下） | 见 §9 |
| `Upscaler` | waifu2x, esrgan, 4xultrasharp | 默认关闭，接口保留 |

`Translator` 的 29 个值（MMT 全集，必须能解析）：
`youdao, baidu, deepl, papago, caiyun, chatgpt, chatgpt_2stage, none, original, sakura, deepseek, groq, gemini, gemini_2stage, atlascloud, custom_openai, offline, nllb, nllb_big, sugoi, jparacrawl, jparacrawl_big, m2m100, m2m100_big, m2m100_hf, m2m100_hf_big, mbart50, qwen2, qwen2_big`

已实现：`baidu`、`chatgpt`、`custom_openai`、`deepseek`、`groq`、`atlascloud`、`sakura`、`gemini`、`zhipu`、`kimi`（后九个都是 OpenAI 兼容，一套客户端；Gemini/智谱/Kimi 于 2026-11-10 按 §14.1 的 B 档补上，必须显式配模型名）、`none`/`original`。未实现：`deepl`、`caiyun`、`youdao`、`papago`（C 档，第二批），以及 12 个离线模型与 2 个 2stage 流程。

**未知翻译器不再静默降级**：请求里显式点名且不认识 → 400 `unsupported_translator`（流式入口 200 + 错误帧）；配置文件写错 → `UnknownTranslator` → 该页保留原文。理由见 §9.3。

### 6.3 数值参数（全部保留）

`kernel_size, mask_dilation_offset, box_threshold, unclip_ratio, detection_size, inpainting_size, inpainting_precision(fp32/fp16/bf16), font_size, font_size_offset, font_size_minimum, line_spacing, font_color, disable_font_border, hyphenate, uppercase, lowercase, rtl, alignment, direction, upside_down, invert, gamma_correct, rotate, auto_rotate`

### 6.4 我们自己的默认值（2026-11-09）

MMT 的默认值是给 15GB 镜像省时间调的；我们的默认值按实际画质定。客户端**显式下发**时一律照办，本节只在客户端没发时生效。唯一例外是防 OOM 的硬上限：`inpaint_max_edge` 不超过 2048。

**下表不是散文，是代码里的声明表。** `imagesmith/params.py` 的 `PARAMS`（22 个可调参数）是唯一真相，兼容层、`GET /v1/capabilities`、网页控件全部从它生成；另有 20 个字段登记在 `NOT_TUNABLE` 并各带理由（`host`/`port`/`max_queue`/`cors_origins`/`save_debug` 这类属于部署与安全，不给页面改）。新增 `Config` 字段若两处都没登记，`tests/test_params.py` 直接失败。

每个参数的登记项还包括：中文标签、英文标签与英文提示（`label` / `label_en` / `hint_en`）、所属分组（6 组，组名中英各一份）、枚举项的中英对照（`choices` / `choices_en`）、以及**是否属于默认页**（`basic`，目前 8 项）。页面据此决定「简洁页 / 高级页」和显示哪种语言，不维护第二份参数表。

| 字段 | 默认 | 为什么是这个值 |
|---|---|---|
| `detection_limit` | 2048 | 1024 时斜排小字被切成竖条（`3 POINTS IN SOCIAL STUDIES` 只剩 `STUDIES`）；2048 才读全 |
| `box_threshold` | 0.45 | PP-OCRv6_manga 专用 det 更敏感：0.45 才召回斜排小字/单字；0.6 会漏（§13.10）。通用 A 模型则需要 0.6 |
| `unclip_ratio` | 2.3 | 与 MMT 一致，框外扩够包住描边 |
| `detect_threshold` | 0.3 | PP-OCRv6 det 概率阈值 |
| `ocr_min_conf` | 0.5 | 低于此值当噪声 |
| `mask_dilation` | 7 | 实际膨胀按 `min(7, 0.18×min(w,h))` 封顶，防小气泡核过大 |
| `inpaint_max_edge` | 512 | 1689MB/9.95s → 270MB/1.67s（§10.4） |
| `ink_protect_min_area` | 800 | 框外深色连通块 ≥800px 当线画保护，<800px 当字形碎片照擦（§10.3） |
| `erase_feather` | 0.5 | 羽化 sigma；硬编码 2.0 会把气泡描边糊成灰边 |
| `inpaint_padding` | 6 | ROI 外扩；掩码占比 ≥60% 时自动继续外扩 |
| `font_size_readable` | 12 | 可读性下限，且不超过本页中位字号 1.15× |
| `line_spacing` | 1.18 | 行距 |
| `threads` / `max_concurrent` | 0 / 1 | 0 = 自动线程数；瓶颈是翻译 API 往返，并发默认 1（与 MMT 一致） |
| `host` | `127.0.0.1` | 默认只听本机；要对外必须显式 `--host 0.0.0.0`（MMT 同款） |
| `max_queue` | 32 | 排队上限，满了直接 503；挡「连发几百张把内存吃光」 |
| `cors_origins` | `*` | 默认放行任意来源（ComicRead 开箱可用）；填逗号分隔白名单则收紧，空串则不注册中间件 |
| `debug_endpoints` | false | `/debug/*` 默认不注册；`save_debug: true` 时随之打开（抓的包得有地方看） |

ComicRead 仍会下发 1024px / 0.8（那是给 MMT 调的），我们照办不「纠正」；想吃到 2048/0.45 要在客户端或调用方改。

### 6.5 声明表（`params.py`，2026-11-09）

每条 `Param`：`key, label, kind(int|float|bool|enum), group, paths, min, max, step, choices, aliases, hint, unit`。

- `paths[0]` 必须等于自己的 `Config` 字段名，其余是 MMT 别名（例：`inpaint_max_edge` ← `inpainter.inpainting_size`）。导入时校验**同一 MMT 路径不能被两个字段占用**，冲突直接 `RuntimeError`。
- `coerce()` 统一转换：数字越界**夹紧并记日志**（不静默），未知枚举**返回 `None` 保留服务端默认**（绝不把 `CHT` 猜成 `zh`）。
- `Config.from_dict()`（配置文件 / 环境变量）与 `compat.parse_config()`（请求）都走这张表，两条路径的键名不可能再对不上。
- 别名集中：`_LANG`（CHS/cht/eng/jpn/kor 等）、`_INPAINTER`（original→none、default→auto、lama_large→lama、sd→auto）、`_TRANSLATOR`（original→none）、`_BUBBLE`（on/true→always、off/false→off）、`_DIRECTION`；`translate_sfx` 作为 `translate_onomatopoeia` 的别名保留。
- 分组 `interface / detection / erase / bubble / render / advanced`：页面按 group 排版，`advanced`（线程、`ort_arena`）折进 details。

---

## 7. 模型层

### 7.1 注册表 + manifest

模型**不进镜像**，通过挂载目录提供：

```
/models/manifest.json
/models/ppocr-v6/{det.onnx, rec.onnx, dict.txt, ko_rec.onnx, ko_dict.txt}
/models/lama-manga-int8.onnx
```

```json
{
  "ocr": {
    "ppocr-v6": {
      "files": ["ppocr-v6/det.onnx", "ppocr-v6/rec.onnx", "ppocr-v6/dict.txt"],
      "size": 31237820,
      "license": "Apache-2.0",
      "aliases": ["48px", "48px_ctc", "32px"]
    }
  }
}
```

启动时校验 sha256 与存在性；缺失的模型在 `/v1/models` 标 unavailable，请求该 key 时**自动降级到内置默认**而不是崩。

### 7.2 体积账

| 项 | 体积 |
|---|---|
| python:3.12-slim | ~120MB |
| onnxruntime (CPU) | ~110MB |
| opencv-headless + pillow + freetype-py + numpy | ~110MB |
| OFL 字体（Noto Sans CJK 子集） | ~20MB |
| **运行时合计** | **~360–450MB** |
| PP-OCRv6_manga det+rec+dict | 23MB |
| 韩文 rec（可选，korean_PP-OCRv5_mobile_rec + ko_dict.txt） | 13.4MB |
| LaMa int8 | 57MB |
| **含内置模型** | **~463–563MB** |

对比 MMT 的 15GB：**约 30 倍差距**。

### 7.3 气泡检测（默认模型，11.1MB）
- 文件：`assets/.bubble_models/detector.onnx`（11,120,765 B，sha256 `5fe9e4f5…1ea79`），来自 ogkalu 的 RT-DETR-v2 语料训练、Sundowner123 的 int8 ONNX 镜像，Apache-2.0，仓库内随附 LICENSE/NOTICE。
- 输入 `images` [1,3,640,640] RGB/255（**拉伸**，非 letterbox）+ `orig_target_sizes` [w,h]；输出 `labels`/`boxes`(xyxy 页面像素)/`scores`。类别 0=bubble、1=text_bubble、2=text_free，只用 0/1。
- 实测 0.13–0.14s/页（Ryzen 5700X，int8 CPU，4 线程）——比检测文字本身还便宜。
- 归属规则：文字框中心落在框内 → 取**面积最小**的那个（嵌套气泡时小气泡优先）；再加一层白色连通域做身份键（`bubble_id*100003 + cc_id`），把模型偶尔并到一起的**相切**气泡重新拆开。
- 缺模型时自动退回旧的连通域方案（`bubble_detector: auto`），`off` 强制不用，`always` 缺模型直接报错。

### 7.4 可选模型（不进镜像，manifest 里列为 optional）

AOT（23MB，快档擦字）、manga-ocr（mocr）、dbconvnext/ctd/craft（备选检测）、sugoi/nllb/m2m100（离线翻译）、Real-ESRGAN（超分）、韩文 rec（13.4MB，korean_PP-OCRv5_mobile_rec，随 `.ocr_models_manga` 放置即启用）。

---

## 8. 管线

### 8.1 七阶段

| 阶段 | 实现 | i3 目标 |
|---|---|---|
| detection | PP-OCRv6_manga det（ONNX），`detection_size` 映射到长边限制 | 0.4–0.8s |
| ocr | PP-OCRv6_manga rec（ONNX），竖排按胜出候选的旋转（多数 CCW，个别 CW）；可选韩文 rec 按框路由；rec 无 character 元数据，字典读同目录 `ppocrv6_dict.txt` | <0.3s（+韩文约 13ms/行） |
| textline_merge | 移植 MMT（208 行）+ 自写分组 | <0.1s |
| translate | 见 §9，按气泡组批量、`\n` 合并 | 0.3–1.5s（网络） |
| mask | 膨胀 + 文本区域 + `mask_dilation_offset` | <0.1s |
| inpaint | 见 §10 | 0.8–1.5s |
| render | 见 §11 | 0.1–0.3s |

**合计目标 3–5s/页**（含翻译网络往返）。

### 8.2 事件流

每个阶段产出 `Event(stage, progress, page_id)`，由接入层转成各协议的形态（ComicRead 帧 / OpenAI 无进度 / Web SSE）。

### 8.3 韩文 OCR（可选，2026-11-12）

det 共用，rec 双模型逐框路由；**没有语言开关**，模型文件放齐就启用，缺一个就只跑日文。

- 文件：`ko_rec.onnx`（13,418,787 B，korean_PP-OCRv5_mobile_rec，Apache-2.0）+ `ko_dict.txt`（47,514 B，11945 行），放 `assets/.ocr_models_manga/`；NAS 对应 `models/.ocr_models_manga/`。字典 `["blank"] + 11945 + [" "]` = 11947，与模型输出类数一致；类数不匹配会在加载时禁用 KO 并回退 JP。
- 路由：JP 候选选出 `direction/text/conf` 后，KO 用**同一个旋转方向**再读一遍；KO 含 >=2 个谚文、JP 不含谚文且不含假名、`ko_conf >= ocr_min_conf` 才取 KO。单谚文不路由（竖排短日文 `へえ`/`ボクと` 上 KO 会偶发乱码）。
- 竖排旋转：旧代码固定 CCW；实测 4/5 页各 1 框 CW 胜出（0.916 vs 0.871、0.89 vs 0.785），所以候选元组保存 rotation，KO 沿用。
- 标点：KO 字典缺真实标点，只还原被单引号夹住的 `? ! : ; , . …`；正常单字引用不动。
- `core/pipeline.py` 的 `_WORDY` 补谚文区（U+1100–11FF、U+3130–318F、U+AC00–D7A3），否则整页韩文会被 `is_meaningful` 丢弃。
- 验证：**166 passed**（新增 `tests/test_ocr.py` 9 个路由/边界用例）；真实韩文三页能走通 KO，日文测试页未出现韩文误路由。已知边界：t1/t2 仍有检测碎片/漏框，属 det/merge，不是韩文 rec 路由；单音节韩文不路由。

### 8.4 并发

- 单页内部：**串行**（阶段有依赖）
- 多页之间：默认 2 并发（i3 四核，OCR 用 4 线程会互相拖慢，需实测调优）
- 翻译调用：按气泡组并发（受 API QPS 限制）

---

## 9. 翻译子系统

接口形态**刻意保持简单**：一次调用翻译一批文本，返回顺序一一对应。

```python
class Translator(Protocol):
    name: str
    def translate(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]: ...
```

没有照抄 MMT 的 `async translate(from_lang, to_lang, queries) -> list[str]` 加 `TextBlock`/`history`/`chain`/`2stage` 那一套：我们的排版是逐区域（气泡）作业，不需要跨批次的会话状态；照搬只会把一整棵依赖树（aiohttp / openai / google-genai / deepl SDK）拖进镜像，而 G4 的上限是 600MB。**要抄的是提示词、语种表、限流退避这些经验，不是它们的类层次。**

### 9.1 登记表（`translators/registry.py`）

同一个 id 同时决定三件事：网页下拉框的取值、兼容层认不认识、工厂造哪个实现。新增引擎只改这一张表，`params.py` / `compat.py` / 页面都不用动。

| id | 协议 | 凭据环境变量（MMT 名字优先） | 默认端点 / 模型 |
|---|---|---|---|
| `baidu` | 百度 AI 翻译 | `BAIDU_APP_ID` + `BAIDU_SECRET_KEY` | `https://fanyi-api.baidu.com/ait/api/aiTextTranslate` |
| `chatgpt` | OpenAI 兼容 | `OPENAI_API_KEY` | `OPENAI_API_BASE`（默认 `https://api.openai.com/v1`）/ `OPENAI_MODEL`（默认 `gpt-4o-mini`） |
| `custom_openai` | OpenAI 兼容（Ollama / vLLM / one-api） | `CUSTOM_OPENAI_API_KEY`（可空） | `CUSTOM_OPENAI_API_BASE`（默认 `http://127.0.0.1:11434/v1`）/ `CUSTOM_OPENAI_MODEL` |
| `deepseek` | OpenAI 兼容 | `DEEPSEEK_API_KEY` | `DEEPSEEK_API_BASE`（默认 `https://api.deepseek.com`）/ `DEEPSEEK_MODEL`（默认 `deepseek-chat`） |
| `gemini`（别名 `google`） | OpenAI 兼容 | `GEMINI_API_KEY` | `GEMINI_API_BASE`（默认 Google 的 `/v1beta/openai`）/ `GEMINI_MODEL`（**无默认，必填**） |
| `zhipu`（别名 `glm`） | OpenAI 兼容 | `ZHIPU_API_KEY`（也认 `GLM_API_KEY` / `BIGMODEL_API_KEY`） | `ZHIPU_API_BASE`（默认 `https://open.bigmodel.cn/api/paas/v4`）/ `ZHIPU_MODEL`（**无默认，必填**） |
| `kimi`（别名 `moonshot`） | OpenAI 兼容 | `KIMI_API_KEY`（也认 `MOONSHOT_API_KEY`） | `KIMI_API_BASE`（默认 `https://api.moonshot.cn/v1`）/ `KIMI_MODEL`（**无默认，必填**） |
| `groq` | OpenAI 兼容 | `GROQ_API_KEY` | `GROQ_API_BASE` / `GROQ_MODEL` |
| `atlascloud` | OpenAI 兼容 | `ATLASCLOUD_API_KEY` | `ATLASCLOUD_API_BASE` / `ATLASCLOUD_MODEL` |
| `sakura` | OpenAI 兼容（本地） | 不需要 | `SAKURA_API_BASE`（默认 `http://127.0.0.1:8080/v1`）/ `SAKURA_MODEL` 或 `SAKURA_VERSION` |
| `deepl` | DeepL REST | `DEEPL_AUTH_KEY` | key 以 `:fx` 结尾 → `api-free.deepl.com`，否则 `api.deepl.com`；`DEEPL_API_URL` 可覆盖 |
| `youdao` | 有道 REST | `YOUDAO_APP_KEY` + `YOUDAO_SECRET_KEY` | `YOUDAO_API_URL`（默认 `https://openapi.youdao.com/api`） |
| `caiyun` | 彩云 REST | `CAIYUN_TOKEN` | `CAIYUN_API_URL`（默认 `https://api.interpreter.caiyunai.com/v1/translator`） |
| `microsoft`（别名 `azure`） | Azure Translator REST | `AZURE_TRANSLATOR_KEY` | `AZURE_TRANSLATOR_ENDPOINT`（默认 `https://api.cognitive.microsofttranslator.com`）；区域资源另配 `AZURE_TRANSLATOR_REGION` |
| `papago` | Papago 网页接口（非官方） | 不需要 | `PAPAGO_API_URL`；默认关闭，需 `IMAGESMITH_ENABLE_PAPAGO=1` |
| `none` | 不翻译（只排版） | 不需要 | — |

别名：`openai`/`gpt` → `chatgpt`，`ollama`/`custom` → `custom_openai`，`google` → `gemini`，`glm`/`bigmodel` → `zhipu`，`moonshot` → `kimi`，`original`/`off` → `none`。别名与 id 同一份表，所以客户端按 MMT 的叫法发也能对上。

**未实现的**：12 个离线模型（`offline`/`nllb*`/`sugoi`/`jparacrawl*`/`m2m100*`/`mbart50`/`qwen2*`，要 torch + GB 级权重，与 G4 直接冲突），`chatgpt_2stage`/`gemini_2stage`（流程特性，不是新引擎）。

### 9.2 OpenAI 兼容客户端（`translators/openai.py`）

一套协议覆盖六家，差别只有 `base_url` / `model` / key。用 `urllib` 手写一次 JSON POST（约 40 行），不引 SDK：镜像更小，也不会被 SDK 的自动重试搅乱我们「失败保留原文」的语义。

- **整页上下文**：一页最多 30 行用换行符合成一次请求（30 是一次批量；收益评估见 §9.4），system 里明确「一行进一行出、不许合并/编号/解释、拟声词要短、人名音译」。
- **行数不符就逐行重发**：模型偶尔把两行并成一行或漏行；整批返回行数 ≠ 输入行数时，逐行重发（限 3 并发），保证一一对应。这条是百度那套经验（§13.3）直接复用。
- **剥编号**：模型爱加列表编号、项目符号、代码围栏、「以下是翻译：」，统一在切行时剥掉。
- **失败语义**：网络错误重试 2 次；401/403/400 直接放弃这一批；任何失败都返回空串，由管线保留原文。**绝不因为翻译器挂了让整页 5xx**。
- 本地服务允许空 key（Ollama/Sakura），自动补一个占位 Bearer，避免部分网关拒绝空头。

### 9.3 未知翻译器 = 400，不再静默降级

以前 `get_translator` 对不认识的 key 一律返回 passthrough：用户选了 `sakura`/`openai` 会「请求成功、输出原图」，是最难查的故障模式。现在分两层：

- **请求里显式点名**（`translator` 平铺或嵌套）且不认识 → `once` 返回 400 `unsupported_translator`，错误体里列出可用 id；流式入口仍返回 200 + 状态 2 错误帧（ComicRead 把 4xx 当断线）。
- **配置文件 / 环境变量里写错** → `get_translator` 抛 `UnknownTranslator`，管线按翻译失败处理（保留原文 + 日志），不影响服务启动。

这是「宽容解析」的唯一例外：其它参数不认识就保留默认，翻译器不认识必须吵——它决定输出到底有没有译文。

### 9.4 整页单批：为什么是 30

`_BATCH` 从 15 提到 30 只是一行改动：一页 19 个区域从 2 次请求变成 1 次，少一次跨批次断层。

实测（`assets/pages/1..6.png`，2048 检测 / box 0.6）：文本差异极小，**没有测得一致性收益**，个别句子反而变差（DeepSeek `YOU'RE AT AN NOW…` 在 15 行批次是「你现在都长大了」，30 行批次变成「你现在在安」）。

暂时保留 30（少一次请求、少一次超时的机会），但这不是「更好」，只是「没更坏」。要下结论需要 20–40 页的 A/B，单页样本不够。

### 9.5 视觉直译：把整页图片当上下文（2026-11-10）

**默认仍然是文本直译。** 视觉是「按厂商显式配置」的加法，不是一个全局模式开关——不同厂商的多模态模型名字、计费、限流都不同，猜不出来。

**两个档位，而不是一个开关。** 每个「OpenAI 兼容且声明了 `vision_env`」的厂商在登记表里自动多派生一条 `<id>-vision`（label「DeepSeek 视觉」/「DeepSeek Vision」，别名 `<id>_vision`、`<id>-vl`）。这样 ComicRead 这种不会发 `vision` 字段的客户端也能只靠下拉里的 id 表达「我要看图」。语义只有三条（`translators/base.py:resolve_vision`）：

| 档位 / 配置 | 请求 `vision` 缺省 | 请求 `vision: true` | 请求 `vision: false` |
|---|---|---|---|
| 纯文本档 `deepseek`（不论有没有配视觉模型） | 文本 | 视觉（没配模型则 **400 `unsupported_vision`**） | 文本 |
| 视觉档 `deepseek-vision`，没配 `IMAGESMITH_DEEPSEEK_VISION_MODEL` | `available: false`（页面不显示这一项）；选中即 **400 `unsupported_vision`** | 同上 400 | 文本 |
| 视觉档，配了视觉模型 | **视觉** | 视觉 | 文本 |

- 关键取舍：**纯文本档配了视觉模型也不自动发图**。早期版本是「配了就用」，结果两档完全一样、用户没有纯文本可选；现在「发不发图」由档位决定，请求里的 `vision` 字段只是显式覆盖。
- 环境变量：`IMAGESMITH_<ID>_VISION_MODEL`（`<ID>` 为**基档** id 大写，视觉档复用同一个变量），兼容无前缀别名 `<ID>_VISION_MODEL`；`chatgpt` 额外认 MMT 的 `OPENAI_VISION_MODEL`。`baidu` 与 `none` 没有视觉通道，显式请求视觉一律 400。
- 送图：整页按长边 `IMAGESMITH_VISION_MAX_EDGE`（默认 1024，夹紧 256–2048）缩成 JPEG q85 → base64 → `image_url`，同一条请求里带编号 OCR 行（`N|原文`），要求按编号回 `N|译文`。1024 与 1536 的对比：token 省约 40%（820/639/613 vs 1344/1151/1125），质量基本持平（1024 甚至把 4.png 的「エサマ」修成「艾萨玛」）。
- 失败退回：返回的行号集合与输入对不上（模型合并/漏行）→ 这一批退回纯文本，宁可少纠错也不串行；图片编码失败同样退回文本。整条链路仍然遵守「翻译失败保留原文，绝不让整页 5xx」。
- 收益（离线 6 页 55 行）：视觉纠正 OCR 的 9 行里 8 行是对的（LINDER→UNDER、BECALSE→BECAUSE、PQINTS→POINTS、KE1-→KEI-…），错 1 行（ヨイヨっ 被改成相邻气泡的 すーん）。直译对比：1.png 与 6.png 视觉明显更好（6.png 文本把「なのか…？」渲染成「•• ?」，视觉给「难道说…？」），2–5 打平。
- 边界：视觉**看得见**但译文仍必须绑到已有文字框，所以「OCR 整行漏掉」的气泡（4.png 的「へえ」）两边都补不出来——补漏行要新建区域，留给百页测试之后。

### 9.6 厂商私有参数：`EXTRA_JSON` 透传

**思考强制关闭。** 实测思考对翻译质量的收益接近 0，代价却很实在：`deepseek-flash` 默认 `thinking=high`，视觉路径 6 页每页多 4–7s（page1 9.89s vs 5.93s、page6 8.35s vs 2.92s），长尾还会把 4000 token 的输出预算全花在 reasoning 上、`content` 为空。所以 `openai.py` 对**每个** OpenAI 兼容请求统一带上：

```python
_NO_THINKING = {"thinking": {"type": "disabled"}}
```

一处代码，不看模型名、不维护厂商名单、不需要任何配置——和其它参数一样是产品默认值。

唯一的例外处理也不靠名单：如果某个网关不认这个字段（OpenAI 官方会回 400 `Unrecognized request argument supplied: thinking`），`_post` 当场去掉它重发一次，并记住后续都不再带。用户不需要知道这件事。

**`EXTRA_JSON` 只是逃生口**，给「确实想开思考」或「要传别家私有字段」的人用，不是必填项：

```
IMAGESMITH_TRANSLATOR_EXTRA_JSON='{...}'                        # 所有 OpenAI 兼容厂商
IMAGESMITH_<ID>_EXTRA_JSON='{"thinking": {"type": "enabled"}}'  # 厂商专属，优先级最高
```

浅合并（后写覆盖同名键），值为 `null` 表示从请求体删掉该键；非法 JSON 或非对象只记一条 warning 并忽略。

### 9.7 传统云 API（`translators/cloud.py`，2026-11-10）

DeepL / 有道 / 彩云走的不是 OpenAI 协议，各自一套请求形状，所以单独一个模块；对外仍然只有 `translate(list[str]) -> list[str]`，失败一律回空串让管线保留原文。

| 引擎 | 请求 | 三个容易写错的点 |
|---|---|---|
| DeepL | 表单 POST，`text` 字段可重复 | 免费 key 以 `:fx` 结尾，必须走 `api-free.deepl.com`；`target_lang` 要大写（`ZH-HANS`/`EN-US`）；认证头是 `Authorization: DeepL-Auth-Key <key>`，不是 `auth_key` 参数 |
| 有道 | 表单 POST | `sign=sha256(appKey+truncate(q)+salt+curtime+secret)`，`signType=v3`；`q` 超过 20 字时参与签名的是「前 10 + 总长 + 后 10」；**HTTP 200 里带 `errorCode`**，非 0 一律当失败 |
| 彩云 | JSON POST | 头是 `x-authorization: token <token>`；`trans_type` 是 `ja2zh` 这种方向码（目标繁体是 `zh-Hant`）；`auto` 源语言要额外带 `detect: true` |
| Microsoft | JSON POST `[{"Text": …}]` | Azure Translator（F0 免费层 200 万字符/月）。`Ocp-Apim-Subscription-Key` 是必需头；`Ocp-Apim-Subscription-Region` 只在区域资源时需要，所以它不参与 available 判定。**不是 Bing 网页接口**：无 key 的 Bing 路线 2026-11 实测已失效（`ttranslatev3` 回 205、Edge 的 auth 端点 404），不要混为一谈 |
| Papago | 表单 POST（网页接口） | 官方 NMT API 已于 2024-02-29 停服；MMT 改用 `papago.naver.com/apis/n2mt/translate`，先从首页 `main*.js` 抠版本号，再用 HMAC-MD5 生成 `Authorization: PPG <guid>:<token>`。非官方、无契约，所以**默认关闭**，需 `IMAGESMITH_ENABLE_PAPAGO=1` |

共同点：整批一次（30 行）→ 行数不符或失败就逐行重发（并发 3）。有道/彩云返回的行可能把多行塞进一个字符串，按 `\n` 拆开后再对齐；两边行数仍不符就整批退回逐行。

**验证边界（重要）**：截至 2026-11-10 没有这四家的真 key，所以只验证到协议层——本地假服务器跑真实 socket，断言 URL、认证头、表单/JSON 编码、有道签名（用抓到的 salt/curtime 重算）、彩云 `trans_type`、业务错误码与行数回退（`tests/test_cloud.py`，11 个用例）。译文质量、限额、429 退避、语言码是否被对方接受，都等有 key 再补一轮六页对比；文档里不写「已验证质量」。

---

## 10. 擦字子系统

**不复用 MMT 的 inpainting 模块**（它只是 torch 包装壳，无算法价值），复用其策略思想。

### 10.1 三档策略

| 区域类型 | 处理 | 理由 |
|---|---|---|
| 纯纸色气泡内 | 采样纸色平涂 + 轻噪点 | 0 成本、完全干净；SnowShot 停在这一档 |
| 网点 / 灰阶 / 纹理背景 | ONNX 模型（LaMa 默认，AOT 快档） | 平涂会留硬边白斑 |
| 压在画面上的拟声词 | 默认**保留原文**（不擦不写）；开 `translate_onomatopoeia` 时才走模型回填 | 平涂会毁掉背景线画、模型补不回笔触；见 §13.3 |

### 10.2 分级判据（`_fill`）

1. **气泡内平涂优先**：`is_bubble and paper.mean() >= 170` → 平涂。气泡内部按定义就是纸色，模型在这里只会把笔画「猜」回来（4.png「それが…行けるんだな」的灰底残影）。
2. **非气泡**：`paper.mean() >= 200 and bright_share >= 0.45` 也平涂（纯纸色旁白框）；否则走 AOT/LaMa。
3. `inpainter=flat` 强制平涂；`inpainter=none` 完全不擦。
4. 纸色不是均值：取**非掩码区灰度直方图众数**，同时算「亮色（≥200）像素占比」。只看方差/均值会被描边与网点骗过（P0 的 AOT 环形方差误判）。

### 10.3 掩码构造（顺序不能换）

```
文字框 ∪ 外扩 6% → dilate(k=min(mask_dilation, 0.18×min(w,h))) → 保护大块深色连通域 → 裁进气泡内白域 → 羽化
```

- **膨胀必须按区域尺度封顶**：ComicRead 下发 `mask_dilation_offset=20`，对 106×52 的小气泡这个核几乎等于整个 ROI，会把纸色采样区吃光（3.png 灰块事故）。
- **框外深色像素分两类**：≥`ink_protect_min_area`（800px）的连通块是旁白框边框/气泡描边，必须保护；<800px 的是字形露在框外的碎笔画，照擦。实测 4.png 边框 2423px、1.png 1658px，碎笔画 594px。
- **裁进气泡**（`_clip_to_bubble`）：掩码是文字块外接矩形，椭圆气泡的四个角会伸到弧线外，填白就是「白块凸出气泡」。取文字中心所在白色连通域求交，并补回被字形挖掉的空洞；命中 <0.6 或剩余 <25% 时退回原掩码。
- **羽化 `erase_feather`（0.5）**：硬编码 sigma=2.0 会让描边断线变成灰边，0.5 只够消硬边。

### 10.4 ROI 与内存

- 只擦 ROI，不擦整页（0.4s vs 4s 的差别）。
- ROI 短边 <200px 先放大再缩回（AOT 的 reflect pad 限制）；长边超 `inpaint_max_edge` 缩小推理后再放大回原尺寸。
- 实测（1600×1200 ROI）：无上限 **1689MB / 9.95s**；≤768 **474MB / 2.88s**；≤512 **270MB / 1.67s**。
- 掩码占比 ≥60% 时 ROI 自动外扩（`pad` 每轮 ×1.6+4，最多 4 轮），保证纸色采样区存在。
- 每页结束 `malloc_trim(0)`；`ort_arena` 保持开启（吃峰值、跑完落回）。
- LaMa 默认 **int8 weight-only**：朴素全图 fp16 会崩坏，因为 BN `running_var` ≈48 万，超 fp16 上限 65504。

---

## 11. 排版子系统

**移植 MMT**：

| 文件 | 行数 | 处理 |
|---|---|---|
| `rendering/text_render.py` | 1168 | 直接移植（freetype-py 逐字绘制，含 `calc_vertical` / `put_text_vertical`） |
| `rendering/__init__.py` | 430 | 移植 `resize_regions_to_font_size` / `fg_bg_compare` / `count_text_length` / `render` |
| `textline_merge/__init__.py` | 208 | 移植 `split_text_region` / `merge_bboxes_text_region` / `dispatch` |
| `config.py` | 353 | 移植配置模型（字段名逐字保留） |

### 11.1 必须照抄的两个关键算法

1. **放大框，而不是缩字号**：`resize_regions_to_font_size` 先按 `font_size_minimum = (h+w)/200` 定最小字号，再把文本框几何放大到能装下（`findHomography` + `warpPerspective`）。我的原型反过来做（往框里塞、塞不下就缩字号），所以要么字太小、要么撑破气泡——**这是排版差距的根因**。
2. **动态字色**：`region.get_font_colors()` 用 OCR 阶段的 fg/bg 采样，`fg_bg_compare` 在对比度 <30 时强制纯黑/纯白。原型的写死黑字在深色气泡里会消失。

### 11.2 后续增强（非首期）

- **避头尾**（kinsoku）：参考 koharu-renderer 的 `with_cjk_punctuation_layout` 思路，自写 Python 版
- 二分查找最大可容字号（koharu 的 `largest_fitting_font_size` 思路）

> koharu-renderer 仅作**算法参考**，不复制代码（它是 Rust，且我们已确认不引入 Rust）。

### 11.3 排版器必须做成策略插件

`Renderer` 的四个值（`default` / `manga2eng` / `manga2eng_pillow` / `none`）在**协议层必须全部可解析**，内部按策略分派：

```python
RENDERERS = {
    "default": render_default,          # 首期唯一实现
    "none": render_none,
    "manga2eng": render_default,        # 首期别名 → default
    "manga2eng_pillow": render_default, # 首期别名 → default
}
```

首期不做英文专用排版，但**接口形状必须能容纳它**：`render(image, region, dst_points, opts) -> image`，opts 里已经包含 `hyphenate` / `line_spacing` / `disable_font_border`。将来实现 `manga2eng` = 新增一个函数 + 改一行映射，不动协议、不动管线。

---

## 12. 目录结构

```
imagesmith/                    # 当前实际结构（2026-11-08）
├── config.py                 # dataclass 配置 + YAML 子集解析 + 三层覆盖（§6.1）
├── core/
│   ├── ir.py                 # Region / Page / Job
│   ├── events.py             # Stage 常量 + EventBus（阶段名唯一权威）
│   ├── merge.py              # 文本行→气泡合并、assign_bubbles / label_bubbles
│   └── pipeline.py           # 七阶段编排 + 计时 + 事件
├── models/
│   ├── onnx_ocr.py           # PP-OCRv6 检测+识别（含竖排 90° 旋转）
│   ├── inpaint.py            # 平涂分级 + AOT/LaMa
│   ├── bubble.py             # RT-DETR 气泡检测
│   └── registry.py           # key → 实现 + 降级
├── layout/render.py          # 排版（移植自 MMT text_render 的思路）
├── translators/
│   ├── base.py               # get_translator + passthrough
│   └── baidu.py              # 百度大模型翻译（批量+重试+缓存）
├── adapters/
│   ├── base.py               # Adapter 协议（§5.6）
│   ├── compat.py             # MMT 配置 JSON → Config（宽容解析）
│   ├── cli.py                # translate / serve
│   └── http/app.py           # ComicRead 帧流 + OpenAI Images + /v1/models
├── assets/                   # 模型与字体（Docker 里挂载 /models）
│   ├── .ocr_models_manga/
│   ├── .inpaint_models/
│   └── .bubble_models/
├── bench/                    # 基准与对比脚本（不进镜像）
├── out/                      # 产物（不进镜像）
├── imagesmith.example.yml    # 26 个开关，全部带注释
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── DESIGN.md                 # 本文档
├── README.md                 # 含借物表与 AI 声明
└── LICENSE                   # GPL-3.0（待添加）

`adapters/http/static/index.html` 是单页 UI（§13.5，随包发布）；尚未创建：`tests/fixtures`+`tests/replay`（录制回放，离线单测已在 `tests/`）、`assets/fonts`（OFL 字体，目前用系统字体兜底）。
```

---

## 13. P0 状态（2026-11-08）

已完成：`imagesmith/` 包（core IR / events / merge、models onnx_ocr+inpaint+registry、layout render、translators baidu、adapters cli），一条命令跑端到端。

实测（本机 Ryzen 5700X，六页基准 1280 宽）：
| 页 | 检测 | OCR | 合并 | 翻译 | 擦字 | 排版 | 合计 |
|---|---|---|---|---|---|---|---|
| 1.png（英文） | 0.35 | 0.09 | 0.05 | 1.77 | 0.45 | 0.05 | **2.75s** |
| 2.png（英文） | 0.22 | 0.34 | 0.07 | 5.27 | 1.57 | 0.07 | 7.53s |
| 3.png（英文） | 0.15 | 0.16 | 0.03 | 0.97 | 0.82 | 0.04 | 2.16s |
| 4.png（日文） | 0.13 | 0.22 | 0.04 | 0.81 | 0.57 | 0.02 | 1.79s |
| 5.png（日文） | 0.11 | 0.13 | 0.04 | 0.66 | 0.57 | 0.02 | 1.53s |
| 6.png（日文） | 0.11 | 0.08 | 0.03 | 0.80 | 0.56 | 0.02 | 1.62s |

本地算力只占 0.9–1.6s（含 0.14s 气泡检测），其余全是百度接口往返（2.png 文本多、重试多）。
同图对比：MMT 用用户的配置 17–22s/页，MMT 用**它自己的默认配置** 57–63s/页。

P0 期间发现并修掉的问题（都是实拍采出来的，别再踩）：
1. AOT 用"环形方差"判纸色会误判：气泡描边+网点把 std 抬高 → 走模型 → 模型把字重建回来，形成灰底残影。**改成非掩码区灰度直方图众数 + 亮色占比（≥200 且占比≥0.45 直接平涂）**。
2. 排版框直接用气泡外接矩形，竖排会沿椭圆弧线出框 → 引入 `bubble_fill`（连通域面积/外接框面积），按 `sqrt(fill)` 内缩成内接框。
3. 百度批量翻译偶尔返回行数不等于输入行数（整页合并/拆行），按行号对应会**整体错位**（实测 "WHAT THE HELL" 的译文跑到了 "KOTOZEN...!"）→ 行数不匹配时逐行重发。
4. 网点噪声被识别成 "TO"、".." → `is_meaningful` 过滤（含"≤2 个纯 ASCII 字符不算文本"）。
5. 同一气泡被拆成多组 → 按气泡 IoU 去重，保留文本更长者。
6. 百度并发过高会**静默返回空译文**（响应无 trans_result 也无异常）→ 并发降到 3、失败重试 3 次、空响应打日志并缓存命中结果。
7. 气泡归属判歪（逐行挑"最大重叠连通域"会挑到邻居的白）→ 改为**文字框中心点所在连通域优先**，同一气泡内每行稳定同 label。
8. 同一个 label 里可能是两个相切的椭圆 → 引入 `merge_lines` 的三段式合并（label 分组 / 几何兜底 / 气泡框 IoU>0.30 且面积比≤2.2 的二遍合并）。

P0→P1-A 已形成的能力（验收口径 = 6 页 × {跨气泡 / 出框 / 漏译 / 耗时}）：
- 渲染安全区 = 气泡内接框 ∩ 文字块外扩 18%，**结构性保证不跨气泡**；
- 嵌套气泡（大气泡里套小气泡）用 `_carve()` 在内层气泡处挖洞，外层译文绕开，不再叠字；
- 字号下限 `font_size_readable`（默认 12）+ 本页中位字号锚定（≤1.15×），小气泡允许轻微出框但不突兀；所有开关都能从 yml/env 设置。

仍未解决：
- 4.png 两个**相切**椭圆气泡被拆成两块，一句话被切成两段（"无论时代如何变迁" / "搭档，我们的互动方式没变啊"）（§13.2 已修：拼句 + 0.70 内接框）。
- 密集小气泡面板的局部叠字已随气泡模型接入消失，但小字 OCR 仍错（3 POINTS IN SOCIAL STUDIES → "3 POINTS 研究"）；
- 小字/拟声词召回不足（ドン、ッ、NI-NI? 仍保留原文，符合"降级不报错"但影响完整度）。

### 13.1 P2 服务层状态（2026-11-08）

代码：`imagesmith/adapters/http/app.py`（协议全部关在这里）+ `imagesmith/adapters/compat.py`（MMT 配置 JSON → 我们的 Config）。

| 入口 | 实测 |
|---|---|
| `GET /healthz` | `{"ok":true,"service":"imagesmith"}` |
| `GET /v1/models` | 返回 `image-translate`、`image-translate-bubble` 两个伪模型 id |
| `POST /translate/with-form/image/stream` | 2.png 8.6s，帧序列 `detection → ocr → textline_merge → translating → mask-generation → inpainting → rendering`，结果帧 1.87MB PNG |
| `POST /v1/images/edits` | 2.png 7.5s，返回 `{"created":..,"data":[{"b64_json":..}]}`，prompt 里写 "translate ... into Chinese" 即改目标语言 |
| 并发（3 页同时） | `max_concurrent=1` 13.6s、`=2` 12.3s；排队中的请求会收到状态 3 帧（"2"→"1"）。瓶颈是百度 API 往返，不是本地算力，所以默认仍为 1（与 MMT 一致） |

实现要点：
- 帧 = `struct.pack(">BI", status, len)` + payload，状态 0 结果 / 1 进度 / 2 错误 / 3 排队 / 4 等待实例；`inpainting` 阶段单独发一帧（此前漏发，前端会跳过一格）。
- **任何管线异常都变成状态 2 的错误帧**，不走 HTTP 5xx——ComicRead 对 5xx 的处理是直接报错，错误帧至少能显示原因。
- `_Gate` 做 FIFO 并发闸门：`max_concurrent` 是配置项（yml/env 都能设），默认 1。
- MMT 的 `config` JSON 走 `compat.from_mmt_config()`：`48px/48px_ctc/32px/mocr → ppocr-v6`、`none/original → 不擦字`、`CHS → zh`，**不认识的键只 log.info**。

Docker（已写盘，尚未在本机构建验证）：
- `Dockerfile`：`python:3.12-slim` + `fonts-noto-cjk`，模型挂载 `/models`（映射 `/app/assets`），配置挂载 `/config`，非 root 运行，`HEALTHCHECK` 打 `/healthz`。
- `docker-compose.yml`：所有开关以 `IMAGESMITH_<字段>` 环境变量给出（translation/language/performance/quality 四组），密钥走宿主环境变量。
- `imagesmith.example.yml`：26 个字段逐条带注释，可直接当 `/config/imagesmith.yml`。

配置层修掉的两个真 bug（不做这两条，"开关能配"就是空话）：
1. `Config.from_dict()` 原先只认白名单里的十几个字段，新增的 `bubble_detector`/`host`/`port`/`max_concurrent` 从 yml/env 进来会被静默丢弃 → 改为**同名字段一律透传**再走 MMT 映射。
2. `bool("false") is True`：环境变量 `IMAGESMITH_TRANSLATE_ONOMATOPOEIA=false` 会打开拟声词翻译；`bubble_detector: off` 被 YAML 解析成 False 后字符串字段拿到 `"False"`。→ 加 `_to_bool()`，并把字符串字段的 bool 还原成 `off/always`。

## 13.2 排版/合并修正（2026-11-08 晚）

用户指出 4.png 的相切气泡（figure-8）里"一句话被切成两块"。分两件事修：

1. **语义（翻译）**：新增 `imagesmith/core/paragraph.py`。
   - `_same_sentence(a,b)`：同方向、沿阅读方向的间隙 ≤ 0.45×较短边长（允许相切甚至 -0.35 的重叠）、横向重叠 ≥ 0.45×较窄宽、面积比 ≤3。
   - 命中的气泡**拼成整句送翻译**，再按原文长度比例 `split_translation()` 切回各自气泡，切口优先落在标点上（`，,。.、；;！!？?…—~～:：`）。
   - 整句译空时退回逐气泡翻译。开关 `stitch_bubbles`（默认 true，yml/env 可配）。
   - 效果：4.png「どれだけ時代が移っても」+「境のやり取りは変わらないんだな相棒」→ "不管时代如何变迁，边境的交流方式都没变啊，搭档"，切口落在逗号上，两句接得上。
2. **排版（几何）**：`_safe_box()` 原先按 `sqrt(bubble_fill)` 同时缩放宽高，对高瘦椭圆会留下四个角，字压到椭圆弧线和颈部。改为：椭圆按内接矩形取 0.70（0.70²+0.70²<1），越接近矩形越放宽到 0.95。
   再加一层**按原图亮度逐级缩字号**（`_patch_ok()`）：气泡形状不总是椭圆，颈部会突然收窄，与其拟合形状不如直接看原图——黑字要压在浅色上（中位亮度 ≥150）、白字压在深色上（≤120）。缩到 `font_size_readable` 为止（小气泡允许轻微出框，可读性优先）。
   实测 4.png 相切气泡的文字不再越过颈部，整块落在各自气泡内。

顺带修掉的两个回归（都是这轮改出来的，记下来别再犯）：
- **同一气泡被切成两段没合并**：两个"气泡框"其实是同一片白的不同裁剪，`uf3` 用 IoU≥0.30 判同气泡，实测只有 0.26 → 补一条"文字框 ≥90% 落在对方气泡框里也算同气泡"（2.png 中间气泡原本叠了两段译文）。
- **气泡框自动外扩 `grow_box()`**：想让窄气泡放宽，结果沿"九成白"的判据跨过细描边钻进隔壁气泡，字直接越界 → 改为要求整条都是白（`strip.min() ≥ 200`）仍然会误长，**当前不启用**（保留函数）。同理"横排原文但气泡竖长 → 自动改竖排"也在英文页把语序弄乱，已撤掉。

六页回归（本机 Ryzen 5700X）：1.png 4.0s / 2.png 7.8s / 3.png 2.9s / 4.png 2.6s / 5.png 2.3s / 6.png 2.1s（翻译接口占大头，本地算力 0.9–1.7s）。

## 13.3 拟声词、接口细节与默认值迁移（2026-11-09）

### 拟声词：气泡外的保持原文，不擦不写

`is_sfx(r)`：去标点后 ≤8 字，且满足其一——① 文字**不在气泡框内**（主信号：压图音效）；② 在气泡内但几乎全是片假名（ドン、ッ）。`あのさ` 这类纯平假名短句是台词，不判 sfx。

- 气泡外：`keep_original`，`target_text=""`，不进 `to_erase`。理由：平涂会盖掉背景线画（`すーん` 压在地板线条上，被涂白一块），模型也补不回笔触；画面完整优先于「全译」。
- 气泡内：受 `translate_onomatopoeia`（客户端 `translate_onomatopoeia` / `translate_sfx` 都映射到它）控制。
- 实测保留：1.png `水瀬佳`、3.png `*BO-ING*` / `ヨイヨっ` / `すーん`。

### 百度：行数不符逐行重发 + 语种误判逐行重发

- 整批返回行数 ≠ 输入行数 → **整批逐行重发**（并发 3）。否则按行号对应会整体错位（`WHAT THE HELL` 的译文跑到 `KOTOZEN...!`）。
- 整批 `from=auto` 偶尔把日文行判成英文、原样返回（`ヨイヨっ` / `すーん`）。对「含假名且译文 == 原文」的行**单独重发**，让百度重新判语种；单行请求不缓存原文，避免把漏译固化。

### CORS 与 `GET /`

ComicRead 跑在漫画站页面里，请求跨源。缺 `Access-Control-Allow-Origin` 时浏览器直接判 fetch 失败，用户看到「无法连接到服务器」，而**服务端一条日志都没有**——最难查的一类故障。所以默认 `cors_origins: "*"`，与 MMT 的 `allow_origins=["*"]` 行为一致，ComicRead 开箱可用；`allow_credentials=False`（本服务没有 cookie 鉴权，不需要带凭据）。要收紧就填逗号分隔的具体 origin，白名单之外不回 ACAO 头；配空串则完全不注册中间件（§19.3）。

`GET /` 按 `Accept` 分流：明确带 `application/json` 的请求返回服务名/版本/文档地址 JSON（给「根路径能不能 GET」这类连通性检查留后路）；其余（浏览器、`*/*`）返回单页 UI 的 HTML。

默认给 HTML 不是随手改的：ComicRead 选「Manga Image Translator」后会 `GET /`，用 `/(?<=validTranslators: )\[.+?\](?=,)/su` 从源码里抠 `validTranslators` 数组来填「翻译服务」下拉（MMT 的页面约定，见 `MangaImageTranslator/index.ts` 的 `updateMitTranslators`）。我们曾在无 `text/html` 的 Accept 下返回 JSON，它正则永远抠不到，下拉恒空——所以 HTML 里注入一行 `const mmtCompat = { validTranslators: [...], note: "mmt-compat" }`：只列 `available` 的翻译器，和网页下拉同一口径；数组后面必须还有字段（正则要求 `]` 后紧跟逗号）。

### 配置：不认识的键必须显式登记

客户端发了、我们没消费的键，写在 `compat._IGNORED` 并附理由，随请求进 `/debug/meta` 的 `ignored_config_keys`。教训：`box_threshold` 曾被映射到一个不存在的字段，客户端以为设了 0.8，实际一整轮阈值对比都跑在默认值上。现在 `from_mmt_config()` 末尾用 `dataclasses.fields(Config)` 校验输出字段名，写错直接丢弃并告警。

### 默认值迁移：1024/0.8 → 2048/0.6 → 2048/0.45

理由见 §6.4。方向是**客户端优先**：服务端默认只在客户端没下发时生效；ComicRead 默认仍发 1024/0.8，我们照办，不去「纠正」它。

2026-11-12 整体切到 PP-OCRv6_manga（§13.10），框阈值随模型改为 0.45：这是**模型配套值**，不是又一次全局调参。通用 A 模型仍是 0.6，但本项目不再默认挂 A。

### 擦字 ROI 上限 512

1600×1200 ROI：无上限 1689MB/9.95s，≤768 474MB/2.88s，≤512 270MB/1.67s。小气泡（<512px）不受影响；只有压图的大块拟声词/旁白会被缩小再放大。

### 当前状态与 G5

六页（1280 宽，本机 Ryzen 5700X）：1.png 4.0s / 2.png 7.8s / 3.png 2.9s / 4.png 2.6s / 5.png 2.3s / 6.png 2.1s，其中翻译 API 往返 0.7–5.3s。NAS i3（nas15，含百度）11.44 / 5.59 / 5.06 / 5.31 / 5.34 / 5.13s（1.png 卡在翻译接口）。

**G5 按 §2.1 的标准尚未完成**：验收要求 100 页 A/B 盲评，目前只有 6 页素材、没有盲评产物。「六页肉眼验收通过」不等于 G5。素材到位后按 §14 P4 执行。

已知残留（六页）：

- 4.png「王サマイメージ」误译成「埃萨马」，「へえ」丢失；
- 4.png 气泡左缘字形与描边连成 >800px，被当线画保护；
- 3.png「3 POINTS IN SOCIAL」整行漏检；
- 1.png 最左侧矩形旁白框的中文比原文宽，文字压到页边。

## 13.4 服务化加固（2026-11-09）

此前三个入口各走各的路：只有流式入口过并发闸门，`once` 与 OpenAI 入口在 async 函数里直接跑同步管线（阻塞事件循环），浏览器断开也不会释放并发位。这一轮把它们收敛成一条路径。

### 统一执行路径

- 三个入口都构造 `_Job`（图、请求配置、原始字节、被忽略的键、取消位），交给 `_execute(job, gate)`：进闸门 → `Pipeline.run` → 结果塞回队列；
- `once` 与 `/v1/images/edits` 用 `run_in_threadpool` 等结果，事件循环不再被 ONNX 推理卡住；
- `_Gate` 是 FIFO，且**排队中可取消**（取消后立刻从队列摘除，不再白跑）。

### 取消

- `EventBus` 新增 `Aborted`；`_sink` 在阶段事件里检查取消位并抛出，管线不吞这个异常，工作线程在**阶段边界**退出；
- 流式生成器 `finally` 里置取消位：浏览器关标签页 / ComicRead 翻页会直接断流，Python 侧收不到任何回调，只能靠生成器被关闭这一事实。

### 错误语义

| 场景 | HTTP | 返回体 |
|---|---|---|
| 流式入口参数错（超 32MB、解码失败） | 200 | 状态 2 帧 + 原因（ComicRead 把 4xx/5xx 当「连不上」） |
| 流式入口管线失败 | 200 | 状态 2 帧 |
| `once` / OpenAI 参数错 | 400 | `{"error":{"message","type","code"}}` |
| `once` / OpenAI 管线失败 | 500 | 同上，`code=translation_failed` |
| `once` / OpenAI 未知翻译器 | 400 | 同上，`code=unsupported_translator`（message 列出可用 id） |
| 流式未知翻译器 | 200 | 状态 2 帧 + 原因（同参数错，不 4xx） |
| `/v1/images/generations` | 400 | `code=unsupported_capability`（只挂告示牌，不生成假图） |
| 排队已满（三个入口） | 503 | `code=queue_full`；HTTP 层就拒绝，不占内存、不进队列 |

### 输入上限与 debug 保护

- 上传分块读，>32MB 直接拒；解码后再查 50MP（8K 彩页解码就 100MB+，NAS 只有 GB 级内存）。
- `/debug/{in,out,meta}/{name}`：**默认不注册**（仅 `save_debug: true` 或 `debug_endpoints: true` 时挂载，见 §19.3）；注册后名字必须匹配 `^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$`，且 `resolve()` 后父目录必须等于 debug 根；`..` / 绝对路径 / 子目录一律 404。
- 排队上限 `max_queue`（默认 32）：三个入口都在 async 侧先 `gate.enqueue()` 占位，满了直接 503 `queue_full`，不把任务堆在内存里等。
- `serve()` 固定 `workers=1`：每个 worker 都会各自加载模型，多进程在 NAS 上只会互相挤爆。

### 兼容层收敛

- 一次解析：`compat.parse_config()` 返回 `(覆盖项, 被忽略的键)`，app 不再解析第二遍 JSON。
- `translator` 嵌套与平铺都认（此前只认嵌套）；`to` 终于被读取（此前登记在 `_SUPPORTED` 里却从没消费）；优先级 `target_lang > to > translator.target_lang`。
- 语言归一严格：`CHS / cht / zh-cn / zh-hant / eng / jpn / kor` 都认，不认识的**保留服务端默认并告警**，不再静默改成中文。
- `inpainter.inpainting_size` → `inpaint_max_edge`（超过 2048 夹紧并告警）。
- 映射表不再手写：改为遍历 `params.PARAMS` 的 `paths`（§6.5），`_SUPPORTED = set(PATH_TO_KEY)` 供 `/debug/meta` 与文档共用。
- `translator` 先经登记表规范化：`openai`/`gpt` → `chatgpt`，`ollama`/`custom` → `custom_openai`，`original`/`off` → `none`；**不认识的值抛 `UnknownTranslator`**（§9.3），不再回退 `baidu`——选了引擎却静默换成另一个，比报错更难查。`translator` 层是对象而不是字符串时跳过（MMT 的嵌套形状）。
- 映射结果仍用 `dataclasses.fields(Config)` 校验字段名（§13.3 那个教训）。

### 测试

`tests/` 共 166 个用例，全部离线：用 `FakePipeline` 替换内核，测协议形状、执行路径、取消、兼容层、debug 白名单，声明表、capabilities 契约与 diff 语义（§13.6），翻译器登记表、别名、可用性判定与 OpenAI 兼容客户端的行数对齐（§13.7），以及 OCR 的韩文路由与回退（§13.11）。

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q   # 116 passed
```

`requirements-dev.txt` 只有 `pytest` 与 `httpx`（FastAPI `TestClient` 依赖），**不进镜像**；`.venv/`、`tests/` 已写进 `.dockerignore`。

## 13.5 单页 UI（2026-11-09）

`GET /` 一份代码两种表现：浏览器（`Accept` 含 `text/html`）拿到页面，脚本/客户端仍拿 JSON；`/ui` 永远返回页面。页面是 `imagesmith/adapters/http/static/index.html` 一个文件（约 46KB，原生 JS，无 Node、无构建、无外部 CDN），随包发布（`pyproject.toml` 的 package-data），Docker 直接 `COPY imagesmith` 即可。

- 参数区**不是写死的控件**：页面启动 `fetch('/v1/capabilities')`，按声明表的 group / kind / min / max / choices 动态渲染（§13.6）；服务端加翻译器或改默认值，页面刷新即跟随，不需要改前端代码；
- **两档界面**：默认页只显示 8 个常用参数（声明表里的 `basic` 标记：翻译器、目标语言、检测边长、框阈值、外扩比例、擦字方式、擦字边长、可读字号），就是老页面的两行——每个参数只画「图标 + 当前值」两个元素（`ICONS` 里的内联 SVG），参数名放进 `title` 与 `aria-label`，不再把一堆中文标签堆在首屏；右上角齿轮弹出设置气泡，里面勾「高级选项」才展开全部 6 组 22 项（每组一个自适应网格，标签在上、控件在下，提示一行省略、完整内容在 tooltip；分组标题左对齐，性能组收在 `<details>` 里）；
- 设置齿轮左边是语言按钮（中文界面显示 `EN`，英文界面显示 `中文`），整页静态文案、参数标签、提示、枚举选项、阶段名、队列与结果区全部双语，选择存 `localStorage`；参数标签与枚举的英文来自 capabilities 的 `label_en` / `choices[].label_en`，页面不再维护第二份译名表；
- 参数区铺开而不是竖排：默认页 `.brow` 一行排开、`max-width:820px` 居中；高级页每组参数是 `.fsec-body{display:grid;grid-template-columns:repeat(auto-fill,minmax(224px,1fr));gap:12px 24px;align-items:start}`，1320px 视口约 4 列、更宽屏 5 列（列宽下限 224px），22 个参数只占 6 行左右；每个字段是「标签在上、控件在下」的小单元，提示文字在下面一行、超长省略并保留完整 `title` tooltip；外层 `.card` 与 `.params` 放宽到 1380px，两侧不再留大片空白；
- 布局沿用 MMT 的骨架：设置/语言 + 参数区 + 虚线上传区 + 翻译队列 + 翻译结果；
- 上传区两个按钮的图标与文字封在同一个 `.blabel` 里，图标用 `margin-top:auto;margin-bottom:auto` 在交叉轴上居中，而不是靠 `align-items:center`：这个内联 SVG 在 flex 行里不服从 `align-items:center`（实测图标恒贴行首，比文字中心高 6–14px，inline / vertical-align / align-self / grid 各种变体都无效），但交叉轴 `margin:auto` 有效，改后图标、文字、按钮三者中心完全重合（实测 521.25 / 521.25 / 521.25），顺带把上传按钮从 53px 收回 41px，和队列区按钮一致；
- 上传支持多选、整目录、拖放与 Ctrl+V 粘贴；队列串行（服务端 `max_concurrent` 也是串行，再并发只是排队）；
- 进度直接读帧流的状态 1 帧（阶段名 → 中文），失败读状态 2 帧；
- 结果卡片点击进对比视图（拖动分割线看原文/译文），可下载 PNG；
- 参数以 **MMT 兼容 config** 下发，且**只发改动项**（diff），顺手当兼容层的活体测试；
- 底部状态读 `/healthz`：队列、内存、翻译器、缺密钥告警；`debug_endpoints` 为 false 时（安全默认）「同步结果」按钮直接禁用，不去打一个注定 404 的接口；
- 设置气泡里的第二行是「使用图片（视觉直译）」（§9.5）：**只在纯文本档且该厂商配了视觉模型时出现**；勾选 = 这一轮显式发 `vision: true`，记进 `imagesmith.ui.visionon`。视觉档（`-vision`）与没配视觉模型的厂商整行 `hidden`——档位已经表达了意图，再给个开关只会自相矛盾；
- 翻译器下拉里 **available 为 false 的选项不渲染**（不是置灰、不是标「不可用」）：没配 `DEEPSEEK_API_KEY` 就看不到 DeepSeek，没配视觉模型就看不到 DeepSeek 视觉。当前值即使已经不可用也保留，避免下拉显示空白、用户不知道自己选了什么；
- 界面状态存四个键：`imagesmith.ui.diff.v1`（只存改动项）、`imagesmith.ui.lang`（zh/en）、`imagesmith.ui.advanced`（是否展开全部参数）、`imagesmith.ui.visionon`（纯文本档下用户显式勾选视觉，1/0）；
- 测试：`tests/test_web.py` 覆盖「浏览器拿 HTML / 脚本拿 JSON / 静态文件缺失降级 / 齿轮+气泡+语言按钮存在 / 双语文案齐备 / 默认页只渲染 basic」。

## 13.6 capabilities 契约（2026-11-09）

`GET /v1/capabilities` 把声明表（§6.5）连同**运行中的服务端默认值**交给客户端；页面没有第二份默认值副本。

```json
{"schema_version":1,
 "service":{"name":"imagesmith","version":"0.1.0"},
 "settings":{"endpoint":"/v1/capabilities","reset":"diff"},
 "groups":[{"id":"detection","label":"检测与识别","label_en":"Detection & OCR","params":[
   {"key":"box_threshold","label":"框阈值","label_en":"Box threshold",
    "kind":"float","default":0.45,"min":0,"max":1,"step":0.01,
    "mmt":["box_threshold"],"hint":"","hint_en":"","unit":"","basic":true}]}],
 "translators":[{"id":"baidu","label":"百度翻译","label_en":"Baidu Translate",
                 "available":false,"reason":"缺少 BAIDU_APP_ID / BAIDU_SECRET_KEY",
                 "reason_en":"BAIDU_APP_ID / BAIDU_SECRET_KEY missing"},
                {"id":"deepseek","label":"DeepSeek","label_en":"DeepSeek","available":true,"reason":"","reason_en":""}],
 "inpainters":[{"id":"auto","label":"自动","label_en":"Auto","available":true,
                "reason":"","reason_en":""}],
 "limits":{"max_upload_bytes":33554432,"max_pixels":50000000}}
```

三条规则（代码与测试都按这个写）：

1. **服务端默认值只读**：`default` 来自运行中的 `Config()`，不接受客户端写回；改默认值只改服务端。
2. **任务级覆盖不落盘**：客户端发的参数只作用于本次请求，不写配置文件，也不影响其他客户端（ComicRead 与页面平级）。
3. **页面默认 = 服务端默认**：`localStorage` 只存**改过的项**（diff），没改的键不下发；服务端升级默认值后，刷新页面自动跟随；「重置参数」= 清空 diff。

字段齐了才好做双语：每组带 `label_en`，每个参数带 `label_en` / `hint_en` / `basic`，每个枚举项是 `{value,label,label_en}`，翻译器与修复器另带 `label_en` / `reason_en`。页面按当前语言取英文、缺失时回退中文，所以往声明表加英文不必动页面。

边角：服务端删参数 / 改枚举 / 缩范围时，旧 diff 按声明表清洗（不认识的丢弃、越界夹紧、枚举失效回默认）；`schema_version` 不一致整体重置；不可用的翻译器 / 修复器选项标灰并显示 `reason`；`fetch` 失败则**一个参数都不发**（完全用服务端默认），页面明说。

测试：`tests/test_params.py`（表↔字段全覆盖、每条 MMT 路径映射回同字段、越界夹紧、未知枚举保默认、默认值在范围内）、`tests/test_capabilities.py`（表↔capabilities↔registry、默认值 = `Config()`、改服务端默认后跟随）、`tests/test_diff.py`（空 diff / 只发改动键 / 服务端默认变更后跟随）、`tests/test_web.py`（页面无 option 硬编码、含 diff key 与重置按钮）。

## 13.7 翻译器接入（2026-11-09）

这一轮把「翻译器」从一个写死的 if-else 变成一张登记表（`translators/registry.py`，§9.1），并补上 OpenAI 兼容客户端（`translators/openai.py`，§9.2）。

- 一套协议覆盖九家：`chatgpt` / `custom_openai`（Ollama、vLLM、one-api）/ `deepseek` / `groq` / `atlascloud` / `sakura` / `gemini` / `zhipu` / `kimi`，差别只在 `base_url`、`model`、key；
- 凭据沿用 MMT 的变量名：`BAIDU_APP_ID` + `BAIDU_SECRET_KEY`、`OPENAI_API_KEY`、`DEEPSEEK_API_KEY`……旧名 `IMAGESMITH_BAIDU_APPID` / `IMAGESMITH_BAIDU_KEY` / `BAIDU_KEY` **已在本轮直接删除**（不留退役期）：`.env`、compose 与本机部署同批迁移，`tests/test_translators.py` 有一条用例专门守着「旧名不再生效」；
- 可用性判定跟着环境变量走：没配密钥的引擎在页面上**不渲染**（capabilities 的 `available` / `reason` 决定是否出现；2026-11-10 由「置灰」改为隐藏），不再「选了也能点、点完输出原图」；
- **无密钥的本地端点必须有显式 base 才算可用**（2026-11-10）：`custom_openai`↔`CUSTOM_OPENAI_API_BASE`、`sakura`↔`SAKURA_API_BASE`。内置的 `127.0.0.1:11434` / `:8080` 只在同机开发时有意义，容器里连的是容器自己的回环，永远连不上——以前它们永远 available，用户没配也会在菜单里看到，选了以后每批失败、逐行重发，最后「成功」返回原图；
- 引擎连不上时管线仍按「失败保留原文」输出（不改成报错，翻页时保留原文继续读更重要），但 `page.meta` 会记 `n_translated` / `translation_failed`，`/debug/meta` 里带 `page_meta`，日志有一条 `no translation produced for N regions (translator=...)`——让「没译出来」和「根本没连上」能分开查；
- `params.py` 的 translator 选项、`compat.py` 的别名解析、healthz 的 `credentials` 全部读同一张表，不再有第二份清单；
- 未实现清单明说（`deepl`/`caiyun`/`gemini`/`youdao`/`papago` 与 12 个离线模型），选中未实现的 id 得到 400 而不是静默无译文（§9.3）；
- 测试 142 个用例全离线：`tests/test_translators.py` 用假 `_post` 覆盖批处理、编号剥离、行数不符逐行重发、失败保留原文、401 放弃、空 key 补 Bearer、别名与可用性；不需要任何真实密钥或网络。

**已实测**（2026-11-10）：用户提供 key 后跑通了 DeepSeek 真实接口——6 页合计 21.21s、单页 1.7–6.2s（§13.8），视觉路径见 §9.5/§13.9。

## 13.8 整页单批与六图实测（2026-11-09）

- `baidu.py` / `openai.py` 的 `_BATCH` 15 → 30（评估见 §9.4）：一页 19 个区域从 2 次请求变成 1 次。
- 六图实测（本机 Ryzen，2048 检测 / box 0.6）：百度 23.67s、DeepSeek 21.21s，单页 1.7–6.2s；`translating` 阶段百度 0.56–1.80s、DeepSeek 0.85–1.85s。
- 批量 30 的收益**没有测出来**：page1 文本差异极小，个别句子反而变差（DeepSeek `YOU'RE AT AN NOW…` 15 行批次 →「你现在都长大了」，30 行批次 →「你现在在安」）。保留 30 只是因为少一次请求、少一次超时机会，不是因为它更好。

**顺带查出的老问题**：按 ComicRead 下发的 `box_threshold=0.8` 跑，4.png 只检出 5 个区域，「パスポートか」「…相棒？」两个气泡整块漏掉；当时服务端默认 0.6 是 7 个全中。所以「有时译、有时不译」的根因常在客户端参数，不在管线。

**当日回退掉的改动**：曾做过一版静态术语表（`glossary` 配置 + `core/glossary.py`，LLM 走 system prompt、百度走占位符）。判定为「结果编程」——它只为已知作品服务（换一部漫画就完全无效），而且把整张表注入每一次请求的 system prompt，相当于每页都为用不上的词付 token。当天删除代码、配置字段与测试（116 → 129 → 116）。译名一致性应该由**上下文/视觉信息**或**离线人工确认**解决，不再走静态表。

## 13.9 视觉直译、EXTRA_JSON 与测试收口（2026-11-10）

按用户拍板的三条落地：**未知翻译器 400**、**密钥沿用 MMT 命名**（`BAIDU_APP_ID`、`OPENAI_API_KEY`…）、**先做 OpenAI 兼容客户端**。这一轮补上视觉：

- `translators/registry.py` 新增 `vision_env` 与 `extra()`：视觉模型按厂商用 `IMAGESMITH_<ID>_VISION_MODEL` 显式配置（§9.5），厂商私有请求字段用 `IMAGESMITH_<ID>_EXTRA_JSON` 透传（§9.6）。两条都是「配置驱动」，没有能力探测表、没有全局开关。
- **思考强制关闭**（同日追加）：`openai.py` 的 `_NO_THINKING` 对所有 OpenAI 兼容厂商统一发 `thinking: disabled`——一处代码，不按厂商分支、不需要配置，开箱即 5.93s/页而不是 9.89s。网关不认这个字段时 `_post` 自动去掉重发，同样不靠名单（§9.6）。中间版本曾在登记表里加 `extra_default` 按厂商给默认，判定为「结果编程」已删除。
- `models/pipeline` 侧不改：视觉只是 `translate(context={"image": page})` 的一个用法，管线照旧逐区域排版。
- 页面：设置气泡里新增「使用图片（视觉直译）」，只在纯文本档且配了视觉模型时出现；勾选 = 显式发 `vision: true`。没配视觉模型时整行隐藏。
- **2026-11-10 追加：双档位**。用户要在 ComicRead 与网页里同时看见「DeepSeek（纯文本）」和「DeepSeek 视觉」两条，于是登记表对 `kind == openai` 且有 `vision_env` 的厂商自动派生 `<id>-vision`（`registry._with_vision_variants`），并规定纯文本档配了模型也不自动发图（§9.5）；视觉档缺模型时 `available: false`、选中报 400，绝不静默退回文本。同轮把网页里**不可用的翻译器改为不渲染**（下拉只剩真能用的），并删掉 i18n 的 `unavailable` 文案。
- 测试：`tests/test_vision.py` 覆盖三态解析、别名、两档派生、400 语义、流式错误帧、请求体含 image_url、编号解析与行号不符退回文本、clamp、capabilities 的 `vision`/`vision_model`/`vision_forced`、四个厂商统一带 thinking disabled、null 删键、网关 400 自动去掉重发；全套 **157 passed**。
- 端到端实测（Ryzen，`assets/pages` 1/4/6 页）：文本 5.72 / 2.93 / 2.87s；视觉在思考开启时 9.89 / 10.40 / 8.35s，思考关闭后 5.93 / 2.92s，与文本持平（§9.6）。
- 质量：1.png 视觉把「我想和你一起进去——哥哥」改成「我想和兄长一起进去。」、理科/科学等术语更准；两路都已能给出「床底下」。

## 13.10 OCR 切到 PP-OCRv6_manga（2026-11-12）

用户决定把默认 OCR 从通用 PP-OCRv6 small（A）换成 **PP-OCRv6_manga**（D）。这不是界面上可切的「模型变体开关」——没有开关，是**换默认目录 + 换配套阈值**的硬切换；回滚就是换回目录与 0.6。

### 为什么换

- 六页对照里 D 多召回斜排小字与单字语气词：1.png 的 `JAPANESE LANGUAGE: 27 POINTS`、`7 POINTS IN ENGLISH`、`SCIENCE: 32 POINTS` 从被切碎/漏检变成完整；6.png 的 `な…` 不再丢。
- A 的强项是英文整行与速度；D 在漫画排版（斜排、贴边、单字）上更稳，代价是必须配自己的 det 阈值。

### 模型与目录

`assets/.ocr_models_manga/`（NAS 同路径 `/app/assets/.ocr_models_manga`）：

| 文件 | 大小 |
|---|---|
| `PP-OCRv6_det_small.onnx` | 1,816,958 B |
| `PP-OCRv6_rec_small.onnx` | 21,334,702 B |
| `ppocrv6_dict.txt` | 76,327 B |

**字典回退是必须的**：manga rec 的 ONNX `custom_metadata_map` 为空（实测 keys=[]），不能像 A 那样从元数据拿 `character`。`onnx_ocr.py` 先读元数据，缺 `character` 时读 `det_path.parent / "ppocrv6_dict.txt"`；文件缺失直接 `FileNotFoundError`（不静默用错字典）。字典 19053 行 + blank + space = 19055，与模型输出类数一致。

### 四条配套补丁

1. `models/onnx_ocr.py`：`default_model_dir()` 指向 `.ocr_models_manga`；构造器加字典回退；`recognize()` 对单字且 `conf < 0.95` 调 `_reread_single()`——inset 2/1、2x 放大、横/竖排候选、至少两票一致、置信度不低于 `orig_conf - 0.05`。
2. `core/pipeline.py`：新增 `_is_interjection(r)`（单字、非 ASCII、`prob >= 0.8`），`_sanitize` 放行这类框，避免 `な…`、`あ` 被 `is_meaningful` 当噪声丢掉。
3. `core/merge.py:193`：合并守卫改为 `if (la or lb) and not (la & lb):`。实际语义是「气泡组与无气泡组绝不合并」——`assign_bubbles` 对无标签行给 `bubble=None`，旧写法只拦两边都有标签且不交叠的情况。
4. `config.py`：`box_threshold` 0.6 → **0.45**。这是 D 的配套值；A 模型仍应 0.6，所以 0.45 不是又一次全局调参。

### 验证

- 全套 **157 passed**（当时；加入韩文后 166，见 §13.11；唯一 warning 是 starlette/anyio）。
- 区域级精确复现：主项目 D@0.45 六页计数 **21 / 6 / 15 / 8 / 10 / 8**，与实验 `dryrun_rescue_D.json` 逐区域比对 `src/kind/in_bubble/rect/bubble` 全 0 mismatch（坐标容差 2px）；A@0.6 与 `dryrun_old_A.json` 同样 0 mismatch。
- 已知边界：单字复核发生在 `conf < ocr_min_conf(0.5)` 过滤**之后**，救不了根本没进候选的单字；0.45 只在 manga det 上验证过。
- **2026-11-12 22:19 NAS 六页实测**（请求级 `box_threshold=0.45`、baidu）：10.69 / 4.83 / 4.12 / 3.74 / 3.76 / 3.68s，page1 含容器重启后的模型冷启动；六页均走完七阶段、无错误帧。质量上 page1 的 `7 / 29 / 32 分` 与 page6 的 `な…` 都保住；仍见 `7 POINTS IN ENGLISH` 译成「7个英语要点」、page4「护照吗」译成「护照啊」、`エサマ` 音译未修正——属于翻译/上下文问题，不是 OCR 漏检。

### 回滚

1. `onnx_ocr.py` 的默认目录改回 `assets/.ocr_models`（或把 A 的 det/rec 放回 `.ocr_models_manga` 并保留字典回退）。
2. `config.py` 与 `docker-compose.yml` / `imagesmith.example.yml` 的 `box_threshold` 改回 0.6。
3. 重跑 `pytest` 与一页真实图；A 不需要 `ppocrv6_dict.txt`，但保留它不影响。

## 13.11 韩文 OCR（2026-11-12）

### 做了什么

- `models/onnx_ocr.py` 增加可选韩文 rec：`ko_rec.onnx` + `ko_dict.txt` 放 `assets/.ocr_models_manga/`，没有配置开关，文件齐了就加载；缺一个就只跑日文，并打 warning。
- det 共用，rec 双模型逐框路由：JP 先读，KO 再读；**KO 沿用 JP 胜出候选的旋转**（多数 CCW，个别 CW）。旧代码固定 CCW，实测 4/5 页各有 1 框 CW 胜出（0.916 vs 0.871、0.89 vs 0.785），会读倒。
- 路由条件：KO 结果含 >=2 个谚文、JP 不含谚文且不含假名、`ko_conf >= ocr_min_conf`。单谚文不路由（竖排短日文 `へえ` / `ボクと` 上 KO 会偶发乱码）。
- `_normalize_ko` 只还原被单引号夹住的 `? ! : ; , . …`，不动正常单字引用。
- `core/pipeline.py` 的 `_WORDY` 补谚文区（U+1100–11FF、U+3130–318F、U+AC00–D7A3），否则整页韩文会被 `is_meaningful` 丢弃。

### 模型与许可

| 文件 | 大小 | 来源 | 许可 |
|---|---|---|---|
| `ko_rec.onnx` | 13,418,787 B | [PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx) | Apache-2.0 |
| `ko_dict.txt` | 47,514 B（11945 行） | 同仓库 | Apache-2.0 |

字典 `["blank"] + 11945 + [" "]` = 11947，与模型输出类数一致；加载时校验，不一致就禁用 KO 并回退 JP。

### 验证

- 新增 `tests/test_ocr.py` 9 例：横向韩文路由；JP 含假名不抢；单谚文不路由；KO 低置信不路由；竖排 CW 胜出时 KO 必须读 CW；标点归一化；`is_meaningful` 对韩文放行；缺字典/类数不匹配回退。
- 全套 **166 passed**（唯一 warning 是 starlette/anyio）。
- 真实韩文三页：t1 读出 `그냥 오늘따라` 0.951、`제 얼굴에` 0.809；t3 读出 `주량:취해본적없음` 0.972、`권희서` 0.934、`182cm 70kg` 0.989；t4–t6 日文页无韩文误路由。
- 已知边界：t1/t2 仍有检测碎片/漏框（`212ト ス をインイ.へへ`、`나오 생일인데` 整行漏检），属 det/merge，不是韩文 rec 路由；单音节韩文仍不路由。
- NAS：2026-11-12 23:26 上传模型与代码、chown 10001、重启容器；1170×1518 韩文页 2.60s、4 个区域，debug meta 读出 `그냥 오늘따라` / `제 얼굴에` / `아.아는.`。

### 回滚

删掉 `ko_rec.onnx` / `ko_dict.txt` 即回到纯日文；代码路径会自动 warning 并跳过 KO，不需要改配置。

---

## 14. 路线图

**排序原则：内核优先。** 兼容层是「已知信息的填空题」，内核是「未知质量的深水区」；先把难的部分做对，适配器随时能补。

| 阶段 | 内容 | 交付物 | 估计 |
|---|---|---|---|
| **P0 内核闭环** | IR + 七阶段 + CLI（单图→成品图），OCR 用 PP-OCRv6，擦字先只做平涂，排版先用最简版 | `imagesmith translate a.png -o out/` 能出图 | 3–4 天 |
| **P1 质量攻坚** | 移植 MMT `text_render.py` 排版（含 `resize_regions_to_font_size`、`fg_bg_compare`）+ 擦字三档 | 六页测试图肉眼可接受；单页 ≤3s | 4–6 天 |
| **P2 服务化 + ComicRead** | FastAPI + 帧流 + 阶段名 + 队列；录制回放测试 | ComicRead 零改动接入 | 2–3 天 |
| **P3 其余接入 + Docker** | OpenAI Images / REST / Web 单页 + 镜像瘦身 | `docker compose up`，镜像 ≤600MB | 3–4 天 |
| **P4 对齐与开源** | 100 页 A/B 盲评、README（借物表 + AI 声明）、LICENSE、CI | GitHub 公开仓库 | 2–3 天 |

截至 2026-11-09：P0–P3 完成，含 Web 单页（§13.5）、声明表驱动的配置层（§6.5）、capabilities 契约（§13.6）、多翻译器接入（§13.7）；P4 的 README/借物表/AI 声明已有，LICENSE 与 CI 未做，**100 页 A/B 盲评因素材未备而阻塞**。

截至 2026-11-12：离线用例 **166 passed**；默认 OCR 切到 PP-OCRv6_manga（§13.10），`box_threshold` 随之为 0.45；韩文 OCR 可选启用（§13.11）。

### 14.1 翻译器兼容路线（2026-11-10 记录）

按「协议成本」而不是「厂商数量」分档：

| 档 | 引擎 | 工作量 | 状态 |
|---|---|---|---|
| A 已有 | `baidu` + OpenAI 兼容（chatgpt / deepseek / groq / atlascloud / custom_openai / sakura） | — | 已上线（§9.2） |
| B 零新协议 | `gemini`、`zhipu`（GLM）、`kimi`（Moonshot）：三家都提供 OpenAI 兼容端点，只是登记表多几行 | 半天，含假 `_post` 测试 | **已实现（2026-11-10，146 passed）**：key + 显式 `*_MODEL` 才 available；视觉档只配视觉模型即可，文字模型运行时回退到它 |
| C 新协议 | `deepl`、`youdao`、`caiyun`、`microsoft`、`papago`：端点/签名各异，从 MMT 抄调用细节（同为 GPL-3.0，借物表署名）；`microsoft` 是 Azure 官方 REST（F0 免费层），不是 Bing 网页接口 | 每个 50–80 行 + 测试 | **已实现（2026-11-10，当时 157 passed）**：前四个正常登记；Papago 官方 API 已停服，改用 MMT 同款网页接口并默认关闭（`IMAGESMITH_ENABLE_PAPAGO=1`）。只验证到协议层，无真 key 未做质量对比（§9.7） |
| D 明确不做 | `offline` / `nllb*` / `sugoi` / `jparacrawl*` / `m2m100*` / `mbart50` / `qwen2*`（12 个键，要 torch + GB 级权重，撞 G4 的 600MB） | — | 不做 |
| E 暂不做 | `chatgpt_2stage` / `gemini_2stage` / `translator_chain` / `selective_translation` / 术语表（glossary） | 编排层，不是客户端 | 记录，暂不做 |

B 档为什么要求显式模型名：`glm-*` / `kimi-*` / `gemini-*` 换代比接口快，写死默认值等于埋一个「默认模型 404」的定时炸弹。缺 `*_MODEL` 就不算 available、不进菜单。

C 档的复制边界：抄端点、参数名、签名算法（有道 sha256、彩云 token 头、Papago 双头、DeepL `:fx` 免费端点判定）与语言码表；不抄它的类层次（async aiohttp + TextBlock 列表 + `dispatch`）——我们只需要 `translate(list[str]) -> list[str]`，失败一律回空串让管线保留原文。

B 档的验证边界：只验证到协议层（请求体、端点、别名、可用性、视觉档生成），没有真机 key 就不声称"翻译质量已验证"。C 档同理：可以用本地假服务器断言 URL / 头 / 签名（有道 sha256、彩云 token、Papago 双头），真机等拿到 key 再补一轮六页对比。

另外：任何 OpenAI 兼容的聚合网关（OpenRouter、硅基流动、one-api/new-api）都不用单独适配，填 `custom_openai` 的 base/key/model 即可，一个 key 就能覆盖多家模型。

**P0 的验收不是"协议通了"，而是"一张图能变成看得下去的中文图"**——这是整件事唯一的难点所在。

---

## 15. 风险清单

| 风险 | 影响 | 缓解 |
|---|---|---|
| MMT 上游改协议 | 兼容性破裂 | 回放测试常驻 CI；关注 `server/` 目录变更 |
| PP-OCRv6_manga 竖排依赖 90° 旋转，个别排版会读错 | 少量错字 | 单字低置信时 `_reread_single` 复核；仍失败则保留原文 |
| LaMa int8 质量不如 fp16 | 擦字有痕 | 提供 `inpainting_precision` 开关；int8 为默认，fp16 为可选 |
| AOT 许可链不干净 | 法律风险 | **默认不用 AOT**；只用 LaMa（MIT/Apache 转换）。AOT 仅作 optional 由用户自担 |
| 字体授权 | 无法分发 | 只打包 OFL 字体（Noto Sans CJK 等） |
| GPL 传染 | 无法闭源 | **已确认接受**，永不闭源 |

---

## 16. 借物表

本项目**大量借用**以下项目的代码、模型与算法思想。按许可与借用方式分类：

### 16.1 代码移植（衍生作品，GPL-3.0 传染来源）

| 项目 | 许可 | 借用内容 |
|---|---|---|
| [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) | **GPL-3.0** | `config.py`(353行)、`rendering/text_render.py`(1168行)、`rendering/__init__.py` 排版函数(430行)、`textline_merge/__init__.py`(208行)、`translators/*.py` 接口与实现、`server/main.py` 的帧协议规格（按协议重写） |
| [frederik-uni/manga-image-translator-rust](https://github.com/frederik-uni/manga-image-translator-rust) | 见其仓库 | 模块划分思路参考（未复制代码） |

### 16.2 模型（权重，非代码）

实际使用 6 项（`assets/` 下，约 390MB）。「废案」= 代码留了 fallback，不在默认链路、不进镜像。

| 模型 | 存放 | 来源 | 许可 | 用途 |
|---|---|---|---|---|
| 气泡检测 RT-DETR-v2 int8（11MB） | `assets/.bubble_models/detector.onnx` | [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)（`detector-v4-s_int8.onnx` 重命名） | Apache-2.0（含 LICENSE/NOTICE） | 气泡框检测 |
| PP-OCRv6_manga det/rec + 字典 | `assets/.ocr_models_manga/` | [PaddlePaddle](https://github.com/PaddlePaddle/PaddleOCR) → ONNX 导出（[mg-chao/paddle-ocr-rs](https://github.com/mg-chao/paddle-ocr-rs)） | Apache-2.0 | 默认 OCR |
| 韩文 rec（13MB） | `assets/.ocr_models_manga/ko_rec.onnx` | [PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx) | Apache-2.0 | 韩文 OCR |
| LaMa（lama_manga，195MB） | `assets/.inpaint_models/lama_manga.onnx` | [neavo/lama-large-fp32-unified-webgpu](https://huggingface.co/neavo/lama-large-fp32-unified-webgpu)（WebGPU 导出；**本仓库插 Cast(f64↔f32) 补丁，修复 CPU 不支持的 float64 Cos/Sin 节点**，见 `NOTICE.txt`） | MIT | 默认擦字 |
| comic-text-detector（91MB） | `assets/.ctd/ctd.onnx` | [mayocream/comic-text-detector-onnx](https://huggingface.co/mayocream/comic-text-detector-onnx)（HF 镜像，字节一致已比对；仓库声明 Apache-2.0，上游 [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector) 为 GPL-3.0，分发前需再核） | Apache-2.0（声明）/ 上游 GPL-3.0 | 快档检测（CTD 后端） |
| Koharu（YOLO26s-seg，41MB） | `assets/.koharu/koharu.onnx` | [Liiesl/bubble-segment-onnx](https://huggingface.co/Liiesl/bubble-segment-onnx)（1024 重导出）← 上游 [mayocream/koharu-yolo26s](https://huggingface.co/mayocream/koharu-yolo26s)（Ultralytics YOLO26s-seg，检测+分割：frame/dialogue_text/balloon/onomatopoeia） | **AGPL-3.0** | 气泡分割（③ 信号） |

**废案（不进镜像/下载清单）**：`aot.onnx`（[ogkalu/aot-inpainting](https://huggingface.co/ogkalu/aot-inpainting)，快档擦字，实测效果不可用）、`.ocr_models/`（通用 PP-OCRv6，非漫画，代码无引用）。

**历史选项（已移除）**：manga-ocr、CRAFT、Real-ESRGAN 等检测器/超分，均未进入默认链路。

> 许可说明：项目整体 GPL-3.0；`koharu.onnx` 为 AGPL-3.0。用户口径「只开源不商用」→ AGPL-3.0 不构成约束（见 HY 记录）。

### 16.3 算法思想参考（未复制代码）

| 项目 | 许可 | 参考内容 |
|---|---|---|
| [koharu-rs/koharu](https://github.com/koharu-rs/koharu) | Apache-2.0 / MIT | `crates/koharu-renderer`（3545 行）的竖排布局、CJK 标点避头尾、二分最大字号思路；`crates/koharu-ml` 的模型清单与量化方案 |
| [mg-chao/snow-apps](https://github.com/mg-chao/snow-apps) | 见其仓库 | PP-OCRv6 ONNX 资产与 DirectML 推理路径参考 |
| PanelCleaner / yakuyomi-engine / manga-cleaner | 各自许可 | "气泡内平涂、只有压图文字才用模型"的策略共识 |

### 16.4 字体

| 字体 | 许可 |
|---|---|
| Noto Sans CJK（简繁日） | SIL OFL 1.1 |
| Noto Serif CJK | SIL OFL 1.1 |

---

## 17. 许可与声明

- 本项目以 **GPL-3.0** 发布，**永久开源，不会闭源**。
- 因移植 MMT 的排版与配置代码，本项目构成其衍生作品，必须沿用 GPL-3.0。
- **本项目由 AI 重构**：代码由 AI 代理在人类指导下生成，原始项目 MMT 为人类作品。README 顶部需显著标注这一事实，不得暗示本项目与原作者的隶属或背书关系。
- 上游作者与贡献者名单见 MMT 的 `CONTRIBUTORS`；本项目的每处移植文件头部需保留原始版权声明与来源链接。

---

## 18. 决策记录

| # | 问题 | 结论 | 依据 |
|---|---|---|---|
| D1 | 项目定位 | **不止漫画，面向「图像中的文字」** | 用户明确：不只漫画，用「图片」二字更准确 |
| D2 | 项目名 | **ImageSmith**（PyPI 未占用，待最终确认） | 含 image、英文圈好搜、有工艺感；备选 GlyphSmith / InkForge |
| D3 | `manga2eng` 英文专用排版 | **首期不做，但按插件预留** | 用户用法是→中文，用不到；但对外开放 J→E 迟早需要，见 §11.3 |
| D4 | Web UI | **自写单页，已实现（2026-11-09，§13.5）**：浏览器给页面，脚本仍拿 JSON；静态文件随包发布 | 复用 `front/` 需 Node 运行时 +300MB，与「轻」冲突；单文件页 <30KB |
| D5 | Windows 原生包 | **暂不提供** | 只出 Docker 镜像 + Python 包 |
| D6 | 项目名 | **ImageSmith**（用户已确认） | 含 image、英文圈好搜、PyPI 未占用 |
| D7 | 接入策略 | **接口优先，绝不为单一项目硬编码** | 用户明确：ComicRead 只是一环；要能接传统/LLM 翻译、输出给 ComicRead、伪装成图片 AI 接口 |
| D8 | 安全默认 | **只听本机 + 队列有上限 + 调试端点 opt-in** | 服务对象是个人/家用 LAN，不是多租户；默认配置必须安全，暴露是显式决定（§19）。CORS 例外地保持 `*`，因为 ComicRead 跨源是主用法 |

### 待确认

（暂无）
---

## 19. 安全模型（2026-11-09）

### 19.1 要防什么

部署形态是**个人电脑 / 家庭 LAN / NAS 上的 Docker**，不是公网多租户服务，也没有账户体系。要防的东西按现实概率排序：

1. **同网段的不可信设备**（访客 Wi-Fi、被入侵的 IoT）：扫到 8000 端口就能白嫖算力、读写调试抓包；
2. **恶意网页**：通过浏览器向 `127.0.0.1:8000` 或局域网地址发跨源请求，借用户的浏览器驱动服务（CSRF 式）；
3. **公网扫描器**：有人把 NAS 端口映射出去，或临时开 frp/Cloudflare 隧道忘了关；
4. **一个请求打垮进程**：几百张图同时上传，每张解码后可达 150MB，NAS 内存只有 GB 级；
5. **密钥进仓库/日志**：百度 appid/key 曾经作为默认值写在 `docker-compose.yml` 里，等于公开。

不做的事：用户账号、per-user 配额、审计日志。要这些就不是这个项目的形态了。

### 19.2 MMT 是怎么做的（对照）

- [`server/args.py`](https://github.com/zyddnys/manga-image-translator/blob/main/server/args.py)：`--host` 默认 `127.0.0.1`，要对外必须自己改；
- [`server/main.py`](https://github.com/zyddnys/manga-image-translator/blob/main/server/main.py)：`/translate/*` 等业务接口**没有任何认证**；
- `--nonce`（`MT_WEB_NONCE`，默认随机生成）只校验内部接口 `POST /register`（`X-Nonce` 头），**不保护翻译接口**；
- CORS 是 `allow_origins=["*"]` 且 `allow_credentials=True`——浏览器会拒绝这个组合，等于没生效；
- `result/` 用 `StaticFiles` 直接挂在 `/result`，历史结果按文件名可取。

结论：MMT 的安全模型是「假设跑在自己电脑或可信局域网，不要暴露公网」，靠**默认只听本机**这一条兜底。这个判断对个人工具是合理的，我们沿用它的默认，并把调试端点改成 opt-in、给队列加上限；CORS 保持 `*` 以便 ComicRead 免配置（§19.3）。

### 19.3 默认姿态（第一层，已实现）

| 项 | 默认 | 行为 |
|---|---|---|
| `host` | `127.0.0.1` | 只监听回环；`--host 0.0.0.0` 才对外（Docker 里因为端口映射，容器内必须是 0.0.0.0，由 compose 显式设置） |
| `max_queue` | 32 | 三个入口都在 HTTP 层先占位，满了 503 `queue_full`，不把任务堆进内存 |
| `cors_origins` | `*` | 默认放行任意来源（ComicRead 跨源开箱可用，与 MMT 一致）；填白名单则只放行这些 origin；空串不注册中间件。始终 `allow_credentials=False` |
| `debug_endpoints` | `false` | `/debug/*` 不注册；`save_debug: true` 时随之打开（否则抓的包没处看） |
| 上传/像素上限 | 32MB / 50MP | 分块读 + 解码前检查，超限 400（流式入口回错误帧） |
| 并发 / workers | 1 / 1 | 串行翻译；多 worker 会各自加载模型，NAS 上互相挤爆 |
| Docker 端口 | 仓库 compose `8000:8000`；示例配置 `127.0.0.1` | 自用部署直接监听全部网卡（ComicRead 等局域网设备要连）；公网暴露时改回 `127.0.0.1:8000:8000` 并走反向代理 |
| 密钥 | 仅 `.env` / 环境变量 | compose 不再写默认值；`.env` 在 `.dockerignore` 里 |

与服务端默认值的关系（§6.4 同一条原则）：**这些默认值只读**，客户端每次请求带的 config 只覆盖这一次任务，不落盘、不影响下一个客户端；服务端默认值改动对所有没显式下发的客户端自动生效。

### 19.4 对外暴露（第二层：配方，不是默认行为）

如果要把服务开到局域网之外，按下面的顺序做，**不要直接把 uvicorn 端口映射到公网**：

1. **反向代理 + TLS + 认证**：Caddy / nginx 终止 TLS，套 Basic Auth（或 OAuth2 Proxy）；只有反代端口对外，uvicorn 仍只听 `127.0.0.1`。
2. **隧道 + 身份层**：Cloudflare Tunnel + Access，不开放任何入站端口；frp 这类只做端口转发、没有身份校验，必须自己再套一层认证。
3. **应用层 API key（尚未实现）**：`IMAGESMITH_API_KEY` + `Authorization: Bearer`，对 `/translate*`、`/v1/*` 生效；OpenAI 兼容客户端本来就带这个头。浏览器页面**不存密钥**，用同源 Basic Auth / 反代会话。实现时要连同「哪些路径不校验」（`/healthz`、`/`）一起定清楚。
4. **限流**：反代层做 per-IP 限速；应用层只做了队列上限，挡不住高频小请求。
5. **`/debug/*` 保持关闭**：打开时无鉴权，同网段可读所有抓包图（含原图）。

### 19.5 浏览器侧（第三层：部分未做）

已守住：

- 页面渲染服务端文本一律 `textContent`（仅两处 `innerHTML` 是静态 SVG 占位图，不含变量）；
- 只接受上传/粘贴，**没有「从 URL 导入」**，天然没有 SSRF 面；
- 不加载任何外部 CDN 资源（单文件页面），减少供应链面；
- localStorage 只存参数，不存密钥；请求走同源相对路径。

尚未做（写进待办）：

- 响应头：`Content-Security-Policy`（`default-src 'self'; img-src 'self' blob: data:`，`frame-ancestors 'none'`）、`X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`；
- 若将来支持 URL 导入，必须做协议 + 私网地址黑名单（防 SSRF 打内网）。

### 19.6 剩余风险（明说，不假装没有）

- **无鉴权**：任何能连到端口的人都能翻译、都能读 `/debug`（后者默认关闭）。默认只听本机时风险限于本机用户；一旦 `--host 0.0.0.0`，同网段即可用。
- **密钥曾泄漏**：百度 appid/key 曾硬编码在 `docker-compose.yml` 默认值里。已移除，但**已泄漏的 key 应当去百度控制台轮换**——删代码不等于作废密钥。
- **抓包与日志可能含敏感内容**：`/debug/meta` 落盘客户端发来的 config 原文；若客户端在 config 里塞密钥，会被写进文件。后续要么过滤 `*key*`/`*token*` 字段，要么不落原文。
- **无速率限制**：队列上限只防内存，不防高频请求占满 CPU。
- **无 TLS**：本机/内网明文；跨网必须走反代或隧道。
- **CORS 默认 `*`**：这是为 ComicRead 免配置的取舍——任何网页都能借用户浏览器调本服务（没有 cookie/凭据，危害限于消耗算力与读 `/debug`，后者还需显式开启）。有反代或固定站点时建议收成白名单。

### 19.7 变更记录

- 2026-11-09：`host` 默认 `0.0.0.0` → `127.0.0.1`；新增 `max_queue=32`（503 `queue_full`）；`/debug/*` 改为 opt-in；compose 移除密钥默认值。CORS 曾短暂改为默认关闭，同日按实际使用回退为 `cors_origins: "*"`（ComicRead 跨源不该要求用户配白名单），白名单收缩保留为可选项；新增 `tests/test_security.py`（6 个用例，全套 46 passed）。
