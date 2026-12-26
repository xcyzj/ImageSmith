# ImageSmith 设计文档

> **本项目由 AI 重构。** 本仓库的代码由 AI 代理（DeepSeek Harness）在人类指导下重写生成，原始项目为 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）。本项目与其无隶属关系，但**基于其架构与部分源码移植**，因此同样以 GPL-3.0 发布。完整来源见文末《借物表》。

- 目标平台：x86_64 Linux / Docker（无独显）、Windows 可选
- 许可：**GPL-3.0**（永久开源）

---

## 1. 定位

**一台与外壳无关的图像文字翻译管线：能被任意外壳调用，也能扮演成任意外壳期望的样子。**

- 不止漫画：漫画、条漫、游戏截图、说明书
- 不止一个入口：ComicRead、OpenAI Images、网页 UI、CLI
- 不止云端：传统翻译 API 与 LLM 都能接

不是 manga-image-translator 的加速版或界面重做版。和它的主要差异：

- **更轻**：CPU ONNX，不依赖 CUDA PyTorch；镜像自带模型约 1GB
- **CPU 路径更快**：PP-OCRv6 + LaMa ONNX
- **配置服务端可定默认值**：请求 > 服务端默认 > 内置

---

## 2. 非目标

桌面 GUI、Windows 原生安装包、模型训练、强制 GPU、上色/超分、复刻 manga-image-translator 的 `front/` 与 `MangaStudio`。

---

## 3. 总体架构

```
接入层 adapters/     HTTP（ComicRead / OpenAI Images / 网页 UI）+ CLI
        │  IR（Page / Region）
内核 core/           detection → ocr → textline_merge → translating
        │            → mask-generation → inpainting → rendering
模型层 models/       ONNX Runtime（OCR / 擦字 / 气泡 / CTD / Koharu）
排版层 layout/       内接框 + 二分字号 + 避头尾 + 描边
翻译层 translators/  百度 / 阿里云 / DeepL / OpenAI 兼容 / ...
```

**设计原则**：接入层只做「协议 → IR」和「IR → 协议」；内核不 import 任何协议模块。新接入只加 adapter 文件 + 路由。

---

## 4. 接入层

| 入口                | 路径                                                            | 说明                                                                                                                                     |
| ----------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **ComicRead**     | `POST /translate/with-form/image/stream`                      | 帧流：1 字节状态 + 4 字节大端长度 + 载荷；状态 0 结果图 / 1 进度 / 2 错误 / 3 排队 / 4 等待实例                                                                       |
|                   | `POST /translate/with-form/image`                             | 同上，一次性返回 PNG                                                                                                                           |
| **OpenAI Images** | `POST /v1/images/edits`                                       | multipart `image` 或 `image[]`（也支持 JSON + data URL）；prompt 里 "translate to English" 可改目标语言；返回 `{"created":..,"data":[{"b64_json":..}]}` |
|                   | `POST /v1/images/generations`                                 | 不支持文生图：固定 400 `unsupported_capability`                                                                                                 |
|                   | `GET /v1/models`                                              | `gpt-image-1`、`image-translate`、`image-translate-bubble`                                                                               |
| **网页 UI**         | `GET /`、`/ui`、`POST /web/translate/stream`、`GET /web/results` | 单页 HTML（无 Node、无构建）；翻译后保存原图+译图到 `web_results/`（滚动 30 套），列表支持 `limit` / `offset`                                                        |
| **CLI**           | `imagesmith translate`                                        | 批量与自动化                                                                                                                                 |
| **能力**            | `GET /v1/capabilities`                                        | 声明表 + 当前默认值（参数、翻译器/擦字器可用性、上传上限）                                                                                                        |

**宽容解析**：请求里的 `config` 可以是完整 manga-image-translator 配置 JSON——不认识的键忽略、不认识的枚举保留服务端默认，**永不 4xx/5xx**（流式接口永远 200 + 状态 2 错误帧）。阶段名与原项目逐字一致。

---

**已验证客户端**：

- **[ComicRead](https://github.com/hymbz/ComicReadScript)**：`/translate/with-form/image/stream` 帧流，直接可用；默认配置是给 manga-image-translator 调的（detection_size 1024 / box_threshold 0.8），建议改成我们的配置（detection_limit 2048 / box_threshold 0.45）
- **[Flare](https://github.com/flaresocialapp/Flare)**：`/v1/images/edits`（OpenAI Images）；**需要反向代理（HTTPS）**——Flare 是 Android 应用，Android 默认禁止明文 HTTP（cleartext），直连 `http://` 会被系统拦

---

## 5. 配置层

**三层覆盖**：请求参数 > 服务端默认（环境变量 / config 文件）> 内置默认。

- **声明表** `params.py` 的 `PARAMS`（22 个可调参数）是唯一真相：兼容层、`GET /v1/capabilities`、网页控件全部从它生成；另 20 个字段登记在 `NOT_TUNABLE`（部署/安全类，不给页面改）。新增 `Config` 字段两处都没登记 → `tests/test_params.py` 失败。
- **别名集中**：`_LANG`、`_INPAINTER`、`_TRANSLATOR`、`_BUBBLE`、`_DIRECTION` 等；原项目的枚举值全部能解析（只保名字，不保权重）。
- **未知翻译器**：请求里点名不认识的 → 400 `unsupported_translator`（流式入口错误帧）；配置文件写错 → 保留原文。

**关键默认值**：

| 字段                           | 默认          | 理由                                                |
| ---------------------------- | ----------- | ------------------------------------------------- |
| `detection_limit`            | 2048        | 1024 时斜排小字被切成竖条                                   |
| `box_threshold`              | 0.45        | PP-OCRv6_manga 专用 det 更敏感                         |
| `unclip_ratio`               | 2.3         | 与原项目一致，框外扩够包住描边                                   |
| `mask_dilation`              | 7           | 实际膨胀按 `min(7, 0.18×min(w,h))` 封顶                  |
| `inpaint_max_edge`           | 512         | ROI 最长边上限，内存/速度折中                                 |
| `erase_feather`              | 0.5         | 羽化 sigma                                          |
| `font_size_readable`         | 12          | 可读性下限，不超过本页中位字号 1.15×                             |
| `threads` / `max_concurrent` | 0 / 1       | 0 = 自动；瓶颈是翻译 API 往返                               |
| `host`                       | `127.0.0.1` | 默认只听本机（Docker 内由 config/imagesmith.yml 设 0.0.0.0） |
| `max_queue`                  | 32          | 排队上限，满了 503                                       |
| `cors_origins`               | `*`         | 默认放行任意来源（ComicRead 开箱可用）                          |

---

## 6. 模型层

6 项模型放在 `assets/` 下（约 470MB），镜像自带；挂载 `/app/assets` 可覆盖：

| 模型                          | 路径                                | 用途                      |
| --------------------------- | --------------------------------- | ----------------------- |
| PP-OCRv6_manga det/rec + 字典 | `.ocr_models_manga/`              | 默认 OCR                  |
| 韩文 rec（可选加载）                | `.ocr_models_manga/ko_rec.onnx`   | 韩文 OCR（文件放齐即启用）         |
| 气泡检测 RT-DETR-v2 int8        | `.bubble_models/detector.onnx`    | 气泡框                     |
| LGLaMa（int8 QDQ）            | `.inpaint_models/lg_lama_qdq.onnx` | 默认擦字（82MB，OV 走 convert_model） |
| LaMa（lama_manga，回退）         | `.inpaint_models/lama_manga.onnx` | 旧默认，缺 LGLaMa 或加载失败时回退  |
| comic-text-detector         | `.ctd/ctd.onnx`                   | CTD 后端                  |
| Koharu（YOLO26s-seg）         | `.koharu/koharu.onnx`             | 气泡分割（③ 信号）              |
| 字体                          | `fonts/`                          | 排版（Noto Sans/Serif CJK） |

缺模型时降级（如 Koharu 缺失 → 信号降级 det_cls/textured 兜底），不让整页失败。

---

## 7. 管线（七阶段）

| 阶段              | 实现                                                 |
| --------------- | -------------------------------------------------- |
| detection       | PP-OCRv6_manga det（ONNX），`detection_limit` 映射到长边限制 |
| ocr             | PP-OCRv6_manga rec；竖排按胜出候选的旋转；可选韩文 rec 按框路由        |
| textline_merge  | 移植 manga-image-translator（208 行）+ 自写分组             |
| translating     | 按气泡组批量；翻译器见 §8                                     |
| mask-generation | 膨胀 + 文本区域 + `mask_dilation_offset`                 |
| inpainting      | 见 §9                                               |
| rendering       | 见 §10                                              |

事件流：每阶段产出 `Event(stage, progress, page_id)`，由接入层转成各协议形态。

---

## 8. 翻译子系统

接口形态刻意简单：`translate(texts, source_lang, target_lang) -> list[str]`，一次调用翻译一批，顺序一一对应。

**登记表**（`translators/registry.py`）——同一 id 决定：网页下拉取值、兼容层认不认识、工厂造哪个实现：

| 引擎                    | 凭据                                                        | 默认端点 / 模型                                             |
| --------------------- | --------------------------------------------------------- | ----------------------------------------------------- |
| `baidu`               | `BAIDU_APP_ID` + `BAIDU_SECRET_KEY`                       | 百度 AI 翻译                                              |
| `chatgpt`             | `OPENAI_API_KEY`                                          | `OPENAI_API_BASE` / `OPENAI_MODEL`（gpt-4o-mini）       |
| `deepseek`            | `DEEPSEEK_API_KEY`                                        | `DEEPSEEK_API_BASE` / `DEEPSEEK_MODEL`（deepseek-chat） |
| `custom_openai`       | `CUSTOM_OPENAI_API_BASE` + `CUSTOM_OPENAI_API_KEY`（可空）    | `CUSTOM_OPENAI_MODEL`                                 |
| `gemini`              | `GEMINI_API_KEY` + `GEMINI_MODEL`（必填）                     | `GEMINI_API_BASE`                                     |
| `zhipu`               | `ZHIPU_API_KEY` + `ZHIPU_MODEL`（必填）                       | `ZHIPU_API_BASE`                                      |
| `kimi`                | `KIMI_API_KEY` + `KIMI_MODEL`（必填）                         | `KIMI_API_BASE`                                       |
| `groq` / `atlascloud` | `GROQ_API_KEY` / `ATLASCLOUD_API_KEY`                     | `*_API_BASE` / `*_MODEL`                              |
| `aliyun`              | `ALIYUN_MT_ACCESS_KEY_ID` + `ALIYUN_MT_ACCESS_KEY_SECRET` | 官方 RPC `TranslateGeneral`；未开通时降级 web 通道               |
| `deepl`               | `DEEPL_AUTH_KEY`                                          | 自动选 free/pro（`:fx` 结尾走 free）                          |
| `youdao`              | `YOUDAO_APP_KEY` + `YOUDAO_SECRET_KEY`                    | 有道 REST                                               |
| `caiyun`              | `CAIYUN_TOKEN`                                            | 彩云 REST                                               |
| `microsoft`           | `AZURE_TRANSLATOR_KEY`                                    | Azure Translator REST                                 |
| `papago`（默认关闭）        | 不需要 key                                                   | 需 `IMAGESMITH_ENABLE_PAPAGO=1`                        |
| `sakura`              | `SAKURA_API_BASE`                                         | `SAKURA_MODEL`                                        |
| `none`                | 不需要                                                       | 只排版、不翻译                                               |

- **兜底链**：`translator_fallback`（逗号分隔）；主源抛异常或整批返回空才换源
- **视觉直译**：配 `IMAGESMITH_<厂商>_VISION_MODEL` 才出现「视觉」档；`vision: true/false` 可显式覆盖
- **思考默认关闭**：统一带 `thinking: disabled`；要开用 `IMAGESMITH_<厂商>_EXTRA_JSON`
- **未实现**：12 个离线模型（要 torch + GB 级权重，与镜像体积冲突）、`*_2stage`

---

## 9. 擦字子系统

决策表（`models/signals.py`，在擦除前用原图一次性算好）：

1. `m_std ≥ 15`（透底）→ **lama**
2. `det_cls=2` 且 textured（压图字/白描边字）→ **lama**
3. 无 mask 且 textured → **lama**
4. 有 mask、`m_std < 15`、interior_clean（均匀实底）→ **flat**（平涂）
5. 兜底 → **lama**
- 擦除模型优先 `lg_lama_qdq.onnx`（OV 需走 `convert_model` 加载），缺了/失败回退 `lama_manga.onnx`
- `inpaint_max_edge=512` 限制 ROI 最长边，防 OOM
- 掩码来自：Koharu mask / CTD seg / det 概率图（并集互补盲区）

---

## 10. 排版子系统

- **气泡内接框**（不是文字框）：文字框会把字号卡死、竖排冲出气泡；内接框是「永不跨气泡」的结构性保证
- **字号二分**：`render.py` 二分查找最大可容字号，不是按行框估
- **避头尾**（kinsoku）：行首/列首不能是句读（`render.py` 87/239/312）
- **描边/字色**：按原文采样（`halo` 极性、`fg_color`/`bg_color`）；深色气泡自动反色
- **竖排**：列从右往左；相切气泡整句切开、按原文比例分回
- **拟声词/压图字**：默认保持原文（不擦不写），`translate_onomatopoeia` 可开

---

## 11. 目录结构

```
imagesmith/
├── adapters/     接入层（http / cli / compat）
├── core/         内核（pipeline / merge / paragraph / ir / events / mem / terms）
├── models/       模型（onnx_ocr / inpaint / bubble / signals / backend / registry / tile）
├── layout/       排版（render）
├── translators/  翻译（baidu / cloud / openai / fallback / breaker / registry）
├── config.py     配置（54 字段）
├── params.py     参数声明表
└── thresholds.py 阈值
```

---

## 12. 借物表

### 12.1 代码移植（衍生作品，GPL-3.0）

| 项目                                                                                                      | 许可      | 借用内容                                                                                                                                                 |
| ------------------------------------------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)                     | GPL-3.0 | `config.py`、`rendering/text_render.py`、`rendering/__init__.py` 排版函数、`textline_merge/__init__.py`、`translators/*.py` 接口、`server/main.py` 帧协议规格（按协议重写） |
| [frederik-uni/manga-image-translator-rust](https://github.com/frederik-uni/manga-image-translator-rust) | 见其仓库    | 模块划分思路参考（未复制代码）                                                                                                                                      |

### 12.2 模型（权重）

| 模型                          | 存放                                | 来源                                                                                                                                                                                                      | 许可                          |
| --------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| 气泡检测 RT-DETR-v2 int8        | `.bubble_models/detector.onnx`    | [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)                                                                                                   | Apache-2.0                  |
| PP-OCRv6_manga det/rec + 字典 | `.ocr_models_manga/`              | [PaddlePaddle](https://github.com/PaddlePaddle/PaddleOCR) → ONNX（[mg-chao/paddle-ocr-rs](https://github.com/mg-chao/paddle-ocr-rs)）                                                                     | Apache-2.0                  |
| 韩文 rec                      | `.ocr_models_manga/ko_rec.onnx`   | [PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx)                                                                                     | Apache-2.0                  |
| **LGLaMa（int8 QDQ）**         | `.inpaint_models/lg_lama_qdq.onnx` | [neavo/LGLaMa-ONNX](https://huggingface.co/neavo/LGLaMa-ONNX)（与下方 LaMa 同权重，int8 QDQ 导出，85MB）                                                                                                  | MIT                         |
| LaMa（lama_manga，回退）         | `.inpaint_models/lama_manga.onnx` | [neavo/lama-large-fp32-unified-webgpu](https://huggingface.co/neavo/lama-large-fp32-unified-webgpu)（WebGPU 导出；本仓库插 Cast(f64↔f32) 补丁）                                                                    | MIT                         |
| comic-text-detector         | `.ctd/ctd.onnx`                   | [mayocream/comic-text-detector-onnx](https://huggingface.co/mayocream/comic-text-detector-onnx)（HF 镜像，字节一致已比对；来源 [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector) 为 GPL-3.0） | Apache-2.0（声明）/ 原项目 GPL-3.0 |
| Koharu（YOLO26s-seg）         | `.koharu/koharu.onnx`             | [Liiesl/bubble-segment-onnx](https://huggingface.co/Liiesl/bubble-segment-onnx) ← 来源 [mayocream/koharu-yolo26s](https://huggingface.co/mayocream/koharu-yolo26s)                                        | **AGPL-3.0**                |

**废案**：`aot.onnx`（[ogkalu/aot-inpainting](https://huggingface.co/ogkalu/aot-inpainting)，实测效果不可用，已从代码、界面与模型目录移除，旧配置 `aot` 映射到模型档）、`.ocr_models/`（通用 PP-OCRv6，代码无引用）。

> 许可说明：项目整体 GPL-3.0；`koharu.onnx` 为 AGPL-3.0。用户口径「只开源不商用」→ AGPL-3.0 不构成约束。

### 12.3 算法思想参考（未复制代码）

| 项目                                                        | 许可         | 参考内容                                       |
| --------------------------------------------------------- | ---------- | ------------------------------------------ |
| [koharu-rs/koharu](https://github.com/koharu-rs/koharu)   | Apache-2.0 | `koharu-renderer` 的竖排布局、CJK 标点避头尾、二分最大字号思路 |
| [mg-chao/snow-apps](https://github.com/mg-chao/snow-apps) | 见其仓库       | PP-OCRv6 ONNX 资产与推理路径参考                    |

### 12.4 字体

| 字体                 | 许可          |
| ------------------ | ----------- |
| Noto Sans CJK（简繁日） | SIL OFL 1.1 |
| Noto Serif CJK     | SIL OFL 1.1 |

---

## 13. 许可与声明

- 本项目以 **GPL-3.0** 发布，永久开源，不会闭源。
- 因移植 manga-image-translator 的排版与配置代码，本项目构成其衍生作品，必须沿用 GPL-3.0。
- **本项目由 AI 重构**：代码由 AI 代理在人类指导下生成，原始项目 manga-image-translator 为人类作品。README 顶部显著标注这一事实，不得暗示与原作者的隶属或背书关系。

---

## 14. 安全模型

部署形态是**个人电脑 / 家庭 LAN / NAS 上的 Docker**，不是公网多租户服务。

**默认姿态（已实现）**：

| 项                 | 默认              | 行为                                                 |
| ----------------- | --------------- | -------------------------------------------------- |
| `host`            | `127.0.0.1`     | 只监听回环（compose 是 8000:8000 所有网卡）                    |
| `max_queue`       | 32              | 满了 503，不把任务堆进内存                                    |
| `cors_origins`    | `*`             | 默认放行任意来源（ComicRead 开箱可用）；`allow_credentials=False` |
| `debug_endpoints` | `false`         | `/debug/*` 不注册（`save_debug: true` 才开）              |
| 上传/像素上限           | 32MB / 50MP     | 超限 400（流式入口错误帧）                                    |
| 密钥                | 仅 `.env` / 环境变量 | 不进仓库、不进日志                                          |

**对外暴露配方**（不要直接把 uvicorn 端口映射到公网）：反向代理 + TLS + 认证（Caddy/nginx + Basic Auth）→ 只让反代端口对外；`/debug/*` 保持关闭。

**已知缺口**：无应用层 API key、无限流、无 TLS——定位是个人/家用 LAN 工具。
