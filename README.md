# ImageSmith

<p><strong>简体中文</strong> · <a href="README.EN.md">English</a></p>

> **本项目由 AI 重构。**
> 本仓库的代码由 AI 代理（DeepSeek Harness）在人类指导下重写生成。
> 原始项目为 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）——
> 一个由人类开发者长期维护的漫画翻译工具。本项目**基于它的架构与部分源码移植**，
> 与其作者无隶属关系，也不代表其背书。完整来源清单见 [DESIGN.md](DESIGN.md#12-借物表)。

一个可嵌入任何工作流的**图像文字翻译管线**。

- **不只漫画**：漫画、条漫、游戏截图、说明书
- **不只一个入口**：既能被 ComicRead 之类的阅读器直接调用，也能伪装成 OpenAI Images 接口供只支持图片 AI 的产品使用；内核不含任何协议专属逻辑
- **不只云端**：能接传统翻译 API，也能接 LLM
- 许可：**GPL-3.0**

## 目录

- [效果](#效果)
- [界面](#界面)
- [快速开始](#快速开始)
- [开发](#开发)
- [环境变量](#环境变量)
  - [常用](#常用)
  - [翻译器与密钥](#翻译器与密钥)
  - [并发与性能](#并发与性能)
- [接口](#接口)
- [已验证客户端](#已验证客户端)
- [技术栈](#技术栈)
- [文档](#文档)
- [借物表（摘要）](#借物表摘要)
- [许可](#许可)

## 效果

四页示例（DeepSeek 翻译，1280 宽）：左原文，右 ImageSmith 输出。（示例不会经常更新，不完全代表当前效果）

<table>
  <thead>
    <tr>
      <th align="center" width="50%">Original</th>
      <th align="center" width="50%">ImageSmith</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <a href="docs/sample-01-before.png"><img alt="01 Original" src="docs/sample-01-before.png" /></a>
      </td>
      <td align="center" width="50%">
        <a href="docs/sample-01-after.png"><img alt="01 Output" src="docs/sample-01-after.png" /></a>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <a href="docs/sample-14-before.png"><img alt="14 Original" src="docs/sample-14-before.png" /></a>
      </td>
      <td align="center" width="50%">
        <a href="docs/sample-14-after.png"><img alt="14 Output" src="docs/sample-14-after.png" /></a>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <a href="docs/sample-18-before.jpg"><img alt="18 Original" src="docs/sample-18-before.jpg" /></a>
      </td>
      <td align="center" width="50%">
        <a href="docs/sample-18-after.png"><img alt="18 Output" src="docs/sample-18-after.png" /></a>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <a href="docs/sample-24-before.png"><img alt="24 Original" src="docs/sample-24-before.png" /></a>
      </td>
      <td align="center" width="50%">
        <a href="docs/sample-24-after.png"><img alt="24 Output" src="docs/sample-24-after.png" /></a>
      </td>
    </tr>
  </tbody>
</table>

更多示例与各阶段耗时见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

> 示例图片版权归原作者所有，仅用于展示本工具的处理效果；如有侵权请联系删除。

## 界面

打开 `http://[IP]:8000/`（或 `/ui`）就是单页 UI：拖放/粘贴图片、看阶段进度、拖动分割线对比原文与译文。页面是单个静态 HTML，无 Node、无构建。

![界面](docs/ui-shot.png)

设置气泡（高级选项 + 视觉开关 + 重置参数）与英文界面：

| ![设置](docs/ui-shot-settings.png) | ![设置（英文）](docs/ui-shot-en-settings.png)   |
| -------------------------------- | ----------------------------------------- |
| ![English](docs/ui-shot-en.png)  | ![高级选项（英文）](docs/ui-shot-en-advanced.png) |

高级选项：

![高级选项](docs/ui-shot-advanced.png)

## 快速开始

```bash
docker run -d --name imagesmith \
  -p 8000:8000 \
  -e BAIDU_APP_ID=xxx -e BAIDU_SECRET_KEY=yyy \
  xcyzj/imagesmith:latest
```

或者 docker compose（见 [DEPLOY.md](DEPLOY.md)）：

```bash
cp .env.example .env        # 填密钥
docker compose up -d
```

镜像自带 6 项模型（约 470MB），**开箱即用**；要换模型/覆盖，见 [DEPLOY.md](DEPLOY.md)。

## 开发

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q     # 243 passed，全离线
```

## 环境变量

所有开关都能从**配置文件**或**环境变量**设置（优先级：内置默认 < 配置文件 < `IMAGESMITH_CONFIG` < `IMAGESMITH_<字段>` < 请求/命令行参数）。

配置文件：`config/imagesmith.yml`（完整字段见 `imagesmith.example.yml`）。

### 常用

| 变量                               | 默认      | 说明                              |
| -------------------------------- | ------- | ------------------------------- |
| `IMAGESMITH_TRANSLATOR`          | `baidu` | 翻译器                             |
| `IMAGESMITH_TARGET_LANG`         | `zh`    | 目标语言（zh / zh-TW / en / ja / ko） |
| `IMAGESMITH_SOURCE_LANG`         | `auto`  | 源语言                             |
| `IMAGESMITH_TRANSLATOR_FALLBACK` | 空       | 兜底链（逗号分隔，如 `baidu,deepl`）       |

### 翻译器与密钥

| translator                   | 需要的环境变量                                                   | 默认端点 / 模型                                                    |
| ---------------------------- | --------------------------------------------------------- | ------------------------------------------------------------ |
| `baidu`                      | `BAIDU_APP_ID` + `BAIDU_SECRET_KEY`                       | 百度 AI 翻译                                                     |
| `chatgpt`（别名 `openai`）       | `OPENAI_API_KEY`                                          | `OPENAI_API_BASE` / `OPENAI_MODEL`（gpt-4o-mini）              |
| `deepseek`                   | `DEEPSEEK_API_KEY`                                        | `DEEPSEEK_API_BASE` / `DEEPSEEK_MODEL`（deepseek-chat）        |
| `custom_openai`（别名 `ollama`） | `CUSTOM_OPENAI_API_BASE`（必填）+ `CUSTOM_OPENAI_API_KEY`（可空） | `CUSTOM_OPENAI_MODEL`（qwen2.5:7b）                            |
| `gemini`（别名 `google`）        | `GEMINI_API_KEY` + `GEMINI_MODEL`（必填）                     | `GEMINI_API_BASE`                                            |
| `zhipu`（别名 `glm`）            | `ZHIPU_API_KEY` + `ZHIPU_MODEL`（必填）                       | `ZHIPU_API_BASE`                                             |
| `kimi`（别名 `moonshot`）        | `KIMI_API_KEY` + `KIMI_MODEL`（必填）                         | `KIMI_API_BASE`                                              |
| `groq` / `atlascloud`        | `GROQ_API_KEY` / `ATLASCLOUD_API_KEY`                     | `*_API_BASE` / `*_MODEL`                                     |
| `aliyun`（别名 `alimt`）         | `ALIYUN_MT_ACCESS_KEY_ID` + `ALIYUN_MT_ACCESS_KEY_SECRET` | 走官方 RPC `TranslateGeneral`；未开通时降级到 web 通道                    |
| `deepl`                      | `DEEPL_AUTH_KEY`                                          | 自动选 free/pro（key 以 `:fx` 结尾走 free）                           |
| `youdao`                     | `YOUDAO_APP_KEY` + `YOUDAO_SECRET_KEY`                    | `https://openapi.youdao.com/api`                             |
| `caiyun`                     | `CAIYUN_TOKEN`                                            | `https://api.interpreter.caiyunai.com/v1/translator`         |
| `microsoft`（别名 `azure`）      | `AZURE_TRANSLATOR_KEY`                                    | `AZURE_TRANSLATOR_ENDPOINT`；区域资源另配 `AZURE_TRANSLATOR_REGION` |
| `papago`（默认关闭）               | 不需要 key                                                   | 需 `IMAGESMITH_ENABLE_PAPAGO=1` 才出现                           |
| `sakura`                     | `SAKURA_API_BASE`（必填）                                     | `SAKURA_MODEL`（sakura-v1.1）                                  |
| `none`                       | 不需要                                                       | 只排版、不翻译                                                      |

- 没配密钥的引擎在页面上**不显示**；请求里点名不认识的引擎返回 400 `unsupported_translator`
- **视觉直译**（可选）：`IMAGESMITH_<厂商>_VISION_MODEL`（如 `IMAGESMITH_DEEPSEEK_VISION_MODEL`）配上才有「视觉」档；`IMAGESMITH_VISION_MAX_EDGE` 默认 1024
- 思考默认关闭（`thinking: disabled`），要开用 `IMAGESMITH_<厂商>_EXTRA_JSON`

### 并发与性能

| 环境变量                        | 默认   | 说明                                  |
| --------------------------- | ---- | ----------------------------------- |
| `IMAGESMITH_MAX_CONCURRENT` | `1`  | 同时处理的页数。调高会同时占用更多 CPU 与内存           |
| `IMAGESMITH_THREADS`        | `0`  | 每页 ONNX Runtime 线程数；`0` = 自动（占满物理核） |
| `IMAGESMITH_MAX_QUEUE`      | `32` | 排队上限，超出直接返回 503                     |

- 并发 > 1 且没显式设 `threads` 时自动分配：`threads = max(2, 逻辑核 // (2 × 并发))`
- 4 核机器上并发几乎没有收益；内存随并发线性增长，小内存机器保持默认 `1`
- 单页内部有「翻译 ∥ 擦除」自动重叠（默认开启）；完全串行排查问题设 `IMAGESMITH_NO_OVERLAP=1`

## 接口

| 方法   | 路径                                          | 用途                                                                                                                                                          |
| ---- | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GET  | `/healthz`                                  | 健康检查（含 `rss_mb`）                                                                                                                                            |
| GET  | `/v1/models`                                | 模型列表：`gpt-image-1`（OpenAI Images 客户端用）、`image-translate`、`image-translate-bubble`                                                                           |
| GET  | `/v1/capabilities`                          | 声明表 + 当前默认值（参数类型/范围/枚举/标签、翻译器与擦字器可用性、上传上限）                                                                                                                  |
| POST | `/translate/with-form/image/stream`         | **ComicRead** 帧流：multipart `image` + `config`(manga-image-translator JSON)；帧 = 1 字节状态 + 4 字节大端长度 + 载荷                                                                          |
| POST | `/translate/with-form/image`                | 同上，一次性返回 PNG                                                                                                                                                |
| POST | `/web/translate/stream`                 | 网页 UI 专用帧流：同 ComicRead；翻译后保存原图+译图到 `web_results/`（滚动 30 套） |
| GET  | `/web/results`                             | 网页历史列表（`limit` / `offset`，默认 10） |
| GET  | `/web/results/{name}`                      | 网页历史图片 |
| POST | `/v1/images/edits`                          | **OpenAI Images** 协议：multipart `image` 或 `image[]`（也支持 JSON + data URL）；prompt 写 "translate to English" 可改目标语言；返回 `{"created":..,"data":[{"b64_json":..}]}` |
| POST | `/v1/images/generations`                    | 不支持文生图：固定 400 `unsupported_capability`                                                                                                                      |
| GET  | `/`、`/ui`                                   | 单页 UI；`Accept: application/json` 时返回服务信息 JSON                                                                                                               |
| GET  | `/debug/list`、`/debug/{in,out,meta}/{name}` | 抓包结果（`save_debug: true` 时落盘）                                                                                                                                |



## 已验证客户端

| 客户端 | 协议 | 说明 |
|---|---|---|
| [ComicRead](https://github.com/hymbz/ComicReadScript) | `/translate/with-form/image/stream`（帧流） | 直接可用；**默认配置是给 manga-image-translator 调的**（detection_size 1024 / box_threshold 0.8），建议改成我们的配置（detection_limit 2048 / box_threshold 0.45） |
| [Flare](https://github.com/flaresocialapp/Flare) | `/v1/images/edits`（OpenAI Images） | 需要反向代理（HTTPS）：Android 默认禁止明文 HTTP（cleartext），直连 `http://` 会被系统拦；前面加 Caddy/nginx 提供 TLS 即可 |

## 技术栈

| 层        | 选择                                                                                                                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 语言 / 运行时 | **Python ≥3.10**（镜像用 3.12），单进程，无 Node、无数据库、无消息队列                                                                                                                          |
| HTTP 服务  | **FastAPI** + uvicorn，pydantic v2，python-multipart                                                                                                                        |
| 图像 / 推理  | numpy、opencv-python-headless、onnxruntime、Pillow；**不依赖 torch**                                                                                                             |
| 翻译       | 百度 / 阿里云 / DeepL / 有道 / 彩云 / 微软 Azure（+ Papago 实验性）+ 一套 OpenAI 兼容客户端（ChatGPT / DeepSeek / Gemini / 智谱 GLM / Kimi / Groq / AtlasCloud / Sakura / Ollama），`urllib` 直连不引 SDK |
| 前端       | **无构建链**：内置单页 UI（一个静态 HTML + 原生 JS）与 `/docs`（FastAPI Swagger）                                                                                                             |
| 测试       | pytest + FastAPI `TestClient`（httpx），**243 个离线用例**，不加载模型、不需要密钥                                                                                                            |
| 打包       | Docker（`python:3.12-slim` + `fonts-noto-cjk`），镜像自带模型（约 1GB）                                                                                                               |



## 文档

| 文件                                       | 内容                                                        |
| ---------------------------------------- | --------------------------------------------------------- |
| [DESIGN.md](DESIGN.md)                   | 定位、架构、接入层、配置、模型、管线、翻译、擦字、排版、借物表、安全模型 |
| [DEPLOY.md](DEPLOY.md)                   | Docker 部署、模型、配置、端口与反向代理、常见问题                              |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | 更多示例、各阶段耗时                                                |

## 借物表（摘要）

- **代码移植**：[zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)（GPL-3.0）——配置模型、排版、文本行合并、翻译器
- **模型权重**：[PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）、[韩文 PP-OCRv5 rec](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx)（Apache-2.0）、[气泡检测 RT-DETR](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)（Apache-2.0）、[LGLaMa](https://huggingface.co/neavo/LGLaMa-ONNX) / [LaMa](https://huggingface.co/neavo/lama-large-fp32-unified-webgpu)（MIT，CPU 兼容补丁）、[comic-text-detector](https://huggingface.co/mayocream/comic-text-detector-onnx)（HF 镜像，原项目 GPL-3.0）、[Koharu YOLO26s-seg](https://huggingface.co/Liiesl/bubble-segment-onnx)（AGPL-3.0）
- **算法参考**：[koharu-rs/koharu](https://github.com/koharu-rs/koharu)（Apache-2.0）——竖排布局与避头尾思路（未复制代码）

逐条许可与借用范围见 [DESIGN.md §12 借物表](DESIGN.md#12-借物表)。

## 许可

GPL-3.0。因移植[zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)部分代码，本项目构成其衍生作品。
