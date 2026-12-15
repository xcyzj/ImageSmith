# ImageSmith

> **本项目由 AI 重构。**
> 本仓库的代码由 AI 代理（DeepSeek Harness）在人类指导下重写生成。
> 原始项目为 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）——
> 一个由人类开发者长期维护的漫画翻译工具。本项目**基于它的架构与部分源码移植**，
> 与其作者无隶属关系，也不代表其背书。完整来源清单见 [DESIGN.md](DESIGN.md#16-借物表)。

一个与可嵌入任何工作流的**图像文字翻译管线**。

- **不只漫画**：漫画、条漫、游戏截图、说明书

- **不只一个入口**：既能被 ComicRead 之类的阅读器直接调用，也能伪装成 OpenAI Images 接口供只支持图片 AI 的产品使用；内核不含任何协议专属逻辑

- **不只云端**：能接传统翻译 API，也能接 LLM

- 许可：**GPL-3.0**

## 效果

一页英文漫画（1280 宽，本机 Ryzen 5700X 4.0s）：左原文，右 ImageSmith 输出。译文按**气泡内接框**排版，字号是二分出来的最大可读字号；相切气泡的整句会切开、按原文比例分回各泡。

| 原文                              | ImageSmith                     |
| ------------------------------- | ------------------------------ |
| ![原文](docs/sample-1-before.jpg) | ![输出](docs/sample-1-after.jpg) |

## 界面

打开 `http://[IP]:8000/`（或 `/ui`）就是单页 UI：拖放/粘贴图片、看阶段进度、拖动分割线对比原文与译文。页面是单个静态 HTML，无 Node、无构建。



![界面](docs/ui-shot.png)

设置气泡（高级选项 + 视觉开关 + 重置参数）与英文界面：

| ![设置](docs/ui-shot-settings.png) | ![设置（英文）](docs/ui-shot-en-settings.png)   |
| -------------------------------- | ----------------------------------------- |
| ![English](docs/ui-shot-en.png)  | ![高级选项（英文）](docs/ui-shot-en-advanced.png) |

高级选项：

![高级选项](docs/ui-shot-advanced.png)



## 为什么这样设计

| 取舍          | 选择                                   | 理由                                               |
| ----------- | ------------------------------------ | ------------------------------------------------ |
| 改造 MMT 还是重写 | **重写内核，只移植排版**                       | MMT 镜像 15GB、单页 57–63s、配置 100% 由前端决定，改不动          |
| 检测/识别       | **PP-OCRv6_manga small（ONNX，23MB）**  | manga 专用 det/rec：斜排小字、单字语气词召回更好；同机 det+rec 仍是亚秒级 |
| 韩文 OCR      | **可选加载 korean_PP-OCRv5 rec（13.4MB）** | 与日文共用 det；按框路由，无配置开关，文件放齐即启用，缺一个就只跑日文            |
| 擦字          | **气泡平涂优先，非气泡才走模型**                   | 模型在纸色气泡里会把字「猜」回来，形成灰底残影；平涂 0 成本且干净               |
| 排版框         | **气泡内接框，不是文字框**                      | 文字框会把字号卡死、竖排冲出气泡；内接框是「永不跨气泡」的结构性保证               |
| 字号          | **二分查找最大可容字号**                       | 按行框估算必然偏小或撑破；二分 + 逐字格原图亮度校验才稳                    |
| 气泡外拟声词      | **保持原文，不擦不写**                        | 平涂会盖掉背景线画、模型补不回笔触；画面完整优先于「全译」                    |
| 模型存放        | **挂载，不烤进镜像**                         | 换模型不用重建镜像；镜像只留运行时与字体（≤600MB）                     |

## 技术栈

| 层        | 选择                                                                                                                                                                                    |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 语言 / 运行时 | **Python 3.11+**（镜像用 3.12），单进程，无 Node、无数据库、无消息队列                                                                                                                                      |
| HTTP 服务  | **FastAPI 0.115 + uvicorn**，pydantic v2，python-multipart 收 multipart                                                                                                                  |
| 图像 / 推理  | numpy、opencv-python-headless、onnxruntime、Pillow；**不依赖 torch**，模型按需加载                                                                                                                  |
| 翻译       | 百度 + 阿里云 / DeepL / 有道 / 彩云 / 微软 Azure（+ Papago 实验性）+ 一套 OpenAI 兼容客户端（ChatGPT / DeepSeek / Gemini / 智谱 GLM / Kimi / Groq / AtlasCloud / Sakura / Ollama），`urllib` 直连不引 SDK；未知翻译器返回 400 |
| 前端       | **无构建链**：内置单页 UI（一个静态 HTML + 原生 JS）与 `/docs`（FastAPI Swagger）；不需要 Node，也不用打包                                                                                                          |
| 测试       | pytest + FastAPI `TestClient`（httpx），242 个离线用例，不加载模型、不需要密钥                                                                                                                            |
| 打包       | Docker（`python:3.12-slim` + `fonts-noto-cjk`），模型挂载、不进镜像                                                                                                                               |

不引入 Node 是有意的：上游 `front/` 需要 Node 构建（+300MB），而我们的界面要么是别人的阅读器，要么一个静态单页就够（见 DESIGN §13.5、§13.6）。

## 接口

| 方法   | 路径                                          | 用途                                                                                                                                      |
| ---- | ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| GET  | `/healthz`                                  | 健康检查（含 `rss_mb`）                                                                                                                        |
| GET  | `/v1/models`                                | 给只支持图片 AI 的客户端列「伪模型」：`image-translate`                                                                                                  |
| GET  | `/v1/capabilities`                          | 声明表 + 当前默认值：可调参数（类型/范围/枚举/中文标签/MMT 键名）、翻译器与擦字器可用性、上传上限；单页 UI 的唯一初始值来源                                                                   |
| POST | `/translate/with-form/image/stream`         | **ComicRead** 用的帧流：multipart `image` + `config`(MMT JSON)；帧 = 1 字节状态 + 4 字节大端长度 + 载荷；状态 0 结果图 / 1 进度(阶段名) / 2 错误 / 3 排队位置 / 4 等待实例      |
| POST | `/translate/with-form/image`                | 同上，一次性返回 PNG                                                                                                                            |
| POST | `/v1/images/edits`                          | **OpenAI Images** 协议：multipart `image` + `prompt`（prompt 里写 "translate to English" 可改目标语言），返回 `{"created":..,"data":[{"b64_json":..}]}` |
| POST | `/v1/images/generations`                    | 不支持文生图：固定返回 400 `unsupported_capability`，避免客户端把 404 判成「服务挂了」                                                                            |
| GET  | `/`、`/ui`                                   | 浏览器与 ComicRead 给单页 UI；`Accept: application/json` 时给服务信息 JSON（连通性检查不受影响）。根路径 HTML 里带 `validTranslators` 数组，ComicRead 靠它填「翻译服务」下拉         |
| GET  | `/debug/list`、`/debug/{in,out,meta}/{name}` | 抓包结果（`save_debug: true` 时落盘），文件名白名单防穿越                                                                                                  |

阶段名与上游逐字一致：`detection → ocr → textline_merge → translating → mask-generation → inpainting → rendering`。
请求里的 `config` 可以是完整的 MMT 配置 JSON——不认识的键忽略、不认识的枚举保留服务端默认。错误语义：参数错 400、管线内部失败 500、**流式接口永远 200 + 状态 2 错误帧**（免得阅读器把失败当网络故障）。

## Docker

```bash
mkdir -p config models
cp imagesmith.example.yml config/imagesmith.yml
# 模型目录：models/.ocr_models_manga（含 ppocrv6_dict.txt；可选 ko_rec.onnx + ko_dict.txt）
#          models/.inpaint_models、models/.bubble_models
BAIDU_APP_ID=xxx BAIDU_SECRET_KEY=yyy docker compose up -d
curl http://127.0.0.1:8000/healthz
```

镜像只装运行时 + 中日文字体，**模型不烤进镜像**（挂载 `/app/assets`），目标 ≤600MB。
所有开关都走 `IMAGESMITH_<字段名大写>` 环境变量或 `/config/imagesmith.yml`。

## 配置

所有开关都能从 **配置文件** 或 **环境变量** 设置（Docker 部署不需要改命令行）：

```bash
cp imagesmith.example.yml imagesmith.yml   # 修改后自动生效
# 或者
IMAGESMITH_TARGET_LANG=zh IMAGESMITH_TRANSLATE_ONOMATOPOEIA=false python -m imagesmith translate page.png
python -m imagesmith translate --print-config          # 打印最终生效配置
```

优先级：内置默认 < 配置文件 < `IMAGESMITH_CONFIG`（整段 JSON）< `IMAGESMITH_<字段>` < 请求/命令行参数。
配置文件名查找顺序：`--config` 指定 → `IMAGESMITH_CONFIG_FILE` → `imagesmith.yml/yaml`、`config.yml/yaml` → `/etc/imagesmith/config.yml`。

内置默认值与理由见 [DESIGN.md §6.4](DESIGN.md#64-我们自己的默认值2026-11-09)；客户端显式下发时以客户端为准。

### 并发与性能

默认**串行处理**（一次一页，与历史行为一致），客户端一次发多张时服务端会排队（有队列位次回传）。
硬件核多、且批量场景明显时再调高并发：

| 环境变量                        | 默认   | 说明                                  |
| --------------------------- | ---- | ----------------------------------- |
| `IMAGESMITH_MAX_CONCURRENT` | `1`  | 同时处理的页数。调高会同时占用更多 CPU 与内存           |
| `IMAGESMITH_THREADS`        | `0`  | 每页 ONNX Runtime 线程数；`0` = 自动（占满物理核） |
| `IMAGESMITH_MAX_QUEUE`      | `32` | 排队上限，超出直接返回 503，防止连发几百张把内存吃光        |

**并发 > 1 且没显式设 `threads` 时，程序会自动分配**：`threads = max(2, 逻辑核 // (2 × 并发))`。
这是必要的——单页本来就吃满物理核，若并发调高而每页仍开满线程，会互相抢核反而更慢。

实测（20 张、8 核 16 线程、每页翻译按 0.35s 模拟）：

| 并发  | 每页线程 | 每页耗时  | 相对串行  |
| ---:| ----:| -----:| -----:|
| 1   | 自动   | 5.67s | 1.00× |
| 2   | 4    | 4.34s | 1.31× |
| 4   | 2    | 4.18s | 1.36× |

注意：

- 收益随核数下降，**4 核机器（如常见的低功耗 NAS）上并发几乎没有收益**，还会有内存风险；
- 内存大致随并发线性增长（模型本身进程内共享，但每页的位图/掩码是独立的），
  小内存机器建议保持默认 1；
- 单页内部还有一个「翻译 ∥ 擦除」的自动重叠（默认开启），不需要调参；如需完全串行排查问题，
  设 `IMAGESMITH_NO_OVERLAP=1`。

### 翻译器与密钥

可选的 `translator` 与对应环境变量（沿用 MMT 的命名；`IMAGESMITH_BAIDU_*` 已移除，请改用 `BAIDU_APP_ID` / `BAIDU_SECRET_KEY`）：

| translator                   | 需要的环境变量                                                   | 默认端点 / 模型                                                                      |
| ---------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `baidu`                      | `BAIDU_APP_ID` + `BAIDU_SECRET_KEY`                       | 百度 AI 翻译                                                                       |
| `chatgpt`（别名 `openai`）       | `OPENAI_API_KEY`                                          | `OPENAI_API_BASE` / `OPENAI_MODEL`（gpt-4o-mini）                                |
| `deepseek`                   | `DEEPSEEK_API_KEY`                                        | `DEEPSEEK_API_BASE` / `DEEPSEEK_MODEL`（deepseek-chat）                          |
| `custom_openai`（别名 `ollama`） | `CUSTOM_OPENAI_API_BASE`（必填）+ `CUSTOM_OPENAI_API_KEY`（可空） | `CUSTOM_OPENAI_MODEL`（qwen2.5:7b）                                              |
| `gemini`（别名 `google`）        | `GEMINI_API_KEY` + `GEMINI_MODEL`（必填）                     | `GEMINI_API_BASE`，默认走 Google 的 OpenAI 兼容端点                                     |
| `zhipu`（别名 `glm`）            | `ZHIPU_API_KEY` + `ZHIPU_MODEL`（必填）                       | `ZHIPU_API_BASE`，默认 `https://open.bigmodel.cn/api/paas/v4`                     |
| `kimi`（别名 `moonshot`）        | `KIMI_API_KEY` + `KIMI_MODEL`（必填）                         | `KIMI_API_BASE`，默认 `https://api.moonshot.cn/v1`                                |
| `groq` / `atlascloud`        | `GROQ_API_KEY` / `ATLASCLOUD_API_KEY`                     | `*_API_BASE` / `*_MODEL`                                                       |
| `aliyun`（别名 `alimt`）         | `ALIYUN_MT_ACCESS_KEY_ID` + `ALIYUN_MT_ACCESS_KEY_SECRET` | 走官方 RPC `TranslateGeneral`（需在控制台开通通用版）；未开通时自动降级到 web 通道。**不支持繁体中文目标**（落回简体并告警） |
| `deepl`                      | `DEEPL_AUTH_KEY`                                          | 自动选 free/pro 端点（key 以 `:fx` 结尾走 free）                                          |
| `youdao`                     | `YOUDAO_APP_KEY` + `YOUDAO_SECRET_KEY`                    | `https://openapi.youdao.com/api`                                               |
| `caiyun`                     | `CAIYUN_TOKEN`                                            | `https://api.interpreter.caiyunai.com/v1/translator`                           |
| `microsoft`（别名 `azure`）      | `AZURE_TRANSLATOR_KEY`（F0 免费层 200 万字符/月）                  | `AZURE_TRANSLATOR_ENDPOINT`；区域资源另配 `AZURE_TRANSLATOR_REGION`                   |
| `papago`（默认关闭）               | 不需要 key                                                   | 网页接口已非官方，需 `IMAGESMITH_ENABLE_PAPAGO=1` 才出现                                    |
| `sakura`                     | `SAKURA_API_BASE`（必填）                                     | `SAKURA_MODEL`（sakura-v1.1）                                                    |
| `none`                       | 不需要                                                       | 只排版、不翻译                                                                        |

**默认翻译源与兜底（默认都不预设，需自己配）**：

```bash
IMAGESMITH_TRANSLATOR=aliyun                  # 默认翻译源（不设则用 imagesmith.yml 的 translator，内置默认 baidu）
IMAGESMITH_TRANSLATOR_FALLBACK=baidu,deepl    # 兜底链，逗号分隔；不设则没有兜底
```

也可以写在 `imagesmith.yml` 里：

```yaml
translator: aliyun
translator_fallback: baidu,deepl
```

兜底什么时候触发：主源**抛异常**（鉴权失败 / 余额不足 / 网络断开），或**整批返回空**（百度 `54004 用户余额不足` 就是这种——HTTP 200 但内容为空）。只有整批失败才换源；个别行失败不换，避免打乱与输入的对应关系。不配 `translator_fallback` 时主源失败就整页保留原文。

Gemini / 智谱 / Kimi 的模型名**故意不给默认值**：`glm-*` / `kimi-*` / `gemini-*` 换代比接口快，写死默认值只会变成「默认模型 404」。只有 key 没配模型不算可用。

没配密钥（或本地端点没配显式 base）的引擎在页面上**不显示**（不是置灰）；请求里点名不认识的引擎返回 400 `unsupported_translator`（流式入口返回错误帧）。

`custom_openai` / `sakura` 的内置默认端点是 `127.0.0.1`，只在同机开发时有意义——容器里那是容器自己的回环。所以必须显式设 base 才会出现在菜单里，否则选了只会每批失败、最后返回原图。完整清单与未实现项见 [DESIGN.md §9](DESIGN.md#9-翻译子系统)。

**视觉直译（可选）**：给某个厂商配上视觉模型，就多出一档「视觉」翻译器，它会把整页图片一起发给模型，让模型看着画面纠正 OCR、顺手译得更准。

```bash
IMAGESMITH_DEEPSEEK_VISION_MODEL=deepseek-flash   # 配了才有「DeepSeek 视觉」这一档
IMAGESMITH_VISION_MAX_EDGE=1024                   # 送图长边，默认 1024
```

* 配上之后，下拉里会**同时有两条**：`DeepSeek`（纯文本）与 `DeepSeek 视觉`（强制看图）。纯文本档即便配了视觉模型也不会偷偷发图——不然两档一模一样，你就没得选了。
* 没配视觉模型 → 视觉档 `available: false`，页面上不显示；请求里点名它会返回 **400 `unsupported_vision`**（明确报错，不猜、不静默降级）。
* 请求里写 `vision: true/false` 可以显式覆盖档位；ComicRead 这类不发 `vision` 字段的客户端，靠选哪一档来表达意图。
* 页面设置气泡里的「使用图片（视觉直译）」只在**纯文本档 + 已配视觉模型**时出现，勾了就等于这一轮发 `vision: true`。

**思考强制关闭**：实测思考对翻译质量几乎没帮助，只让每页多等 4–7s（视觉 page1 9.89s → 5.93s）。所以所有 OpenAI 兼容请求都统一带 `thinking: disabled`，**不用配任何东西**；网关不认这个字段会自动去掉重试。

`EXTRA_JSON` 只是逃生口，想开思考或传别家私有字段时才用：

```bash
IMAGESMITH_DEEPSEEK_EXTRA_JSON='{"thinking":{"type":"enabled"}}'   # 开思考
IMAGESMITH_DEEPSEEK_EXTRA_JSON='{"thinking":null}'                 # 连这个键都不发
```

## 核心决策

| 项   | 决策                                               | 理由                                            |
| --- | ------------------------------------------------ | --------------------------------------------- |
| OCR | PP-OCRv6_manga small（ONNX，23MB；可选韩文 rec +13.4MB） | 斜排小字/单字召回更好；i3 上仍是亚秒级，比上游自研自回归 OCR 快一个量级      |
| 擦字  | 自写：气泡平涂分级 + LaMa ONNX                            | 上游模块只是 torch 包装，无算法价值                         |
| 排版  | 移植上游 `text_render.py`                            | 排版是它唯一不可替代的长板，且同语言可直接移植                       |
| 基底  | 新建仓库，代码与规格来自上游                                   | 不继承 `front/`、`MangaStudio`、torch 依赖图与 15GB 镜像 |
| 语言  | Python 单栈                                        | 排版要移植（Python），OCR/擦字走 ONNX（语言无关）              |

## 已知限制

- 4.png「王サマイメージ」误译成「埃萨马」，「へえ」丢失；
- 4.png 气泡左缘字形与描边连成 >800px，被当线画保护，旧字残留；
- 3.png「3 POINTS IN SOCIAL」整行漏检；
- 1.png 最左侧矩形旁白框的中文比原文宽，压到页边；
- NAS 静置内存 450–600MB；擦字峰值靠 `inpaint_max_edge=512` 压在 270MB；
- **G5（100 页 A/B 盲评）未执行**，素材未备；
- **无鉴权、无 TLS、无限流**：定位是个人/家用 LAN 工具，默认只听本机；对外暴露的风险与做法见 [DESIGN.md §19](DESIGN.md#19-安全模型2026-11-09)。

## 文档

| 文件                         | 内容                                                                              |
| -------------------------- | ------------------------------------------------------------------------------- |
| [DESIGN.md](DESIGN.md)     | 定位、目标 G0–G8、架构、配置与声明表（§6.4–6.5）、capabilities 契约（§13.6）、擦字/排版、安全模型（§19）、路线图、决策记录 |
| [DEPLOY.md](DEPLOY.md)     | Docker 部署、调试抓包、内存水位、客户端参数映射                                                     |
| [BASELINE.md](BASELINE.md) | nas11 回滚基线与后续代码差异                                                               |
| [README.md](README.md)     | 本文                                                                              |

## 借物表（摘要）

- **代码移植**：[zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）——配置模型、排版、文本行合并、翻译器
- **模型权重**：[PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）、[韩文 PP-OCRv5 rec](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx)（Apache-2.0）、[气泡检测 RT-DETR](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)（Apache-2.0）、[LaMa](https://huggingface.co/neavo/lama-large-fp32-unified-webgpu)（MIT，CPU 兼容补丁）、[comic-text-detector](https://huggingface.co/mayocream/comic-text-detector-onnx)（HF 镜像，上游 GPL-3.0）、[Koharu YOLO26s-seg](https://huggingface.co/Liiesl/bubble-segment-onnx)（AGPL-3.0，用户口径「只开源不商用」）
- **算法参考**：[koharu-rs/koharu](https://github.com/koharu-rs/koharu)（Apache-2.0/MIT）——竖排布局与避头尾思路（未复制代码）

逐条许可与借用范围见 [DESIGN.md §16 借物表](DESIGN.md#16-借物表)。

## 许可

GPL-3.0。因移植上游排版代码，本项目构成其衍生作品。
