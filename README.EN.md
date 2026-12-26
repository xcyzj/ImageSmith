# ImageSmith

<p><a href="README.md">简体中文</a> · <strong>English</strong></p>

> **This project was refactored by AI.**
> The code in this repository was rewritten by an AI agent (DeepSeek Harness) under human guidance.
> The original project is [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) (GPL-3.0) —
> a manga translation tool long maintained by human developers. This project **ports its architecture and parts of its source code**;
> it has no affiliation with, and is not endorsed by, the original authors. For the full list of sources, see [DESIGN.md](DESIGN.md#12-借物表).

An **image text-translation pipeline** that drops into any workflow.

- **Not just manga**: manga, webtoons, game screenshots, manuals
- **Not just one entry point**: callable directly by readers like ComicRead, and also able to pose as an OpenAI Images endpoint for products that only support image AI; the core contains no protocol-specific logic
- **Not just cloud**: works with traditional translation APIs and LLMs alike
- License: **GPL-3.0**

## Contents

- [Results](#results)
- [Web UI](#web-ui)
- [Quick start](#quick-start)
- [Development](#development)
- [Environment variables](#environment-variables)
  - [Common](#common)
  - [Translators and credentials](#translators-and-credentials)
  - [Concurrency and performance](#concurrency-and-performance)
- [API](#api)
- [Verified clients](#verified-clients)
- [Tech stack](#tech-stack)
- [Documentation](#documentation)
- [Attribution (summary)](#attribution-summary)
- [License](#license)

## Results

Four-page sample (translated with DeepSeek, 1280 px wide): original on the left, ImageSmith output on the right. (Samples are not updated often and may not reflect the current output.)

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

More examples and per-stage timings: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

> Sample images are the copyright of their original authors and are shown only to demonstrate this tool's output. Please contact us for removal if any rights are infringed.

## Web UI

Open `http://[IP]:8000/` (or `/ui`) for the single-page UI: drag and drop or paste images, watch stage progress, and drag a divider to compare the original with the translation. The page is a single static HTML file — no Node, no build step.

![Web UI](docs/ui-shot.png)

The settings bubble (advanced options + visual toggles + reset) and the English UI:

| ![Settings](docs/ui-shot-settings.png) | ![Settings (EN)](docs/ui-shot-en-settings.png)   |
| -------------------------------- | ----------------------------------------- |
| ![English](docs/ui-shot-en.png)  | ![Advanced options (EN)](docs/ui-shot-en-advanced.png) |

Advanced options:

![Advanced options](docs/ui-shot-advanced.png)

## Quick start

```bash
docker run -d --name imagesmith \
  -p 8000:8000 \
  -e BAIDU_APP_ID=xxx -e BAIDU_SECRET_KEY=yyy \
  xcyzj/imagesmith:latest
```

Or Docker Compose (see [DEPLOY.md](DEPLOY.md)):

```bash
cp .env.example .env        # fill in your keys
docker compose up -d
```

The image ships with 6 models (~470 MB) and is **ready out of the box**; to swap or override models, see [DEPLOY.md](DEPLOY.md).

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q     # 243 passed, fully offline
```

## Environment variables

All options can be set from a **config file** or **environment variables** (precedence: built-in defaults < config file < `IMAGESMITH_CONFIG` < `IMAGESMITH_<field>` < request/CLI arguments).

Config file: `config/imagesmith.yml` (for the full field list, see `imagesmith.example.yml`).

### Common

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `IMAGESMITH_TRANSLATOR` | `baidu` | Translator engine |
| `IMAGESMITH_TARGET_LANG` | `zh` | Target language (zh / zh-TW / en / ja / ko) |
| `IMAGESMITH_SOURCE_LANG` | `auto` | Source language |
| `IMAGESMITH_TRANSLATOR_FALLBACK` | empty | Fallback chain (comma-separated, e.g. `baidu,deepl`) |

### Translators and credentials

| translator | Required environment variables | Default endpoint / model |
| ---------- | ------------------------------ | ------------------------ |
| `baidu` | `BAIDU_APP_ID` + `BAIDU_SECRET_KEY` | Baidu AI Translate |
| `chatgpt` (alias `openai`) | `OPENAI_API_KEY` | `OPENAI_API_BASE` / `OPENAI_MODEL` (gpt-4o-mini) |
| `deepseek` | `DEEPSEEK_API_KEY` | `DEEPSEEK_API_BASE` / `DEEPSEEK_MODEL` (deepseek-chat) |
| `custom_openai` (alias `ollama`) | `CUSTOM_OPENAI_API_BASE` (required) + `CUSTOM_OPENAI_API_KEY` (optional) | `CUSTOM_OPENAI_MODEL` (qwen2.5:7b) |
| `gemini` (alias `google`) | `GEMINI_API_KEY` + `GEMINI_MODEL` (required) | `GEMINI_API_BASE` |
| `zhipu` (alias `glm`) | `ZHIPU_API_KEY` + `ZHIPU_MODEL` (required) | `ZHIPU_API_BASE` |
| `kimi` (alias `moonshot`) | `KIMI_API_KEY` + `KIMI_MODEL` (required) | `KIMI_API_BASE` |
| `groq` / `atlascloud` | `GROQ_API_KEY` / `ATLASCLOUD_API_KEY` | `*_API_BASE` / `*_MODEL` |
| `aliyun` (alias `alimt`) | `ALIYUN_MT_ACCESS_KEY_ID` + `ALIYUN_MT_ACCESS_KEY_SECRET` | Uses the official RPC `TranslateGeneral`; falls back to the web channel when not enabled |
| `deepl` | `DEEPL_AUTH_KEY` | Automatically selects free/pro (keys ending in `:fx` use free) |
| `youdao` | `YOUDAO_APP_KEY` + `YOUDAO_SECRET_KEY` | `https://openapi.youdao.com/api` |
| `caiyun` | `CAIYUN_TOKEN` | `https://api.interpreter.caiyunai.com/v1/translator` |
| `microsoft` (alias `azure`) | `AZURE_TRANSLATOR_KEY` | `AZURE_TRANSLATOR_ENDPOINT`; regional resources also need `AZURE_TRANSLATOR_REGION` |
| `papago` (disabled by default) | No key needed | Only appears when `IMAGESMITH_ENABLE_PAPAGO=1` |
| `sakura` | `SAKURA_API_BASE` (required) | `SAKURA_MODEL` (sakura-v1.1) |
| `none` | None | Typesetting only, no translation |

- Engines without credentials are **hidden in the UI**; naming an unknown engine in a request returns 400 `unsupported_translator`
- **Visual literal translation** (optional): the "vision" tier is only available when `IMAGESMITH_<vendor>_VISION_MODEL` is set (e.g. `IMAGESMITH_DEEPSEEK_VISION_MODEL`); `IMAGESMITH_VISION_MAX_EDGE` defaults to 1024
- Thinking is off by default (`thinking: disabled`); enable it with `IMAGESMITH_<vendor>_EXTRA_JSON`

### Concurrency and performance

| Environment variable | Default | Description |
| -------------------- | ------- | ----------- |
| `IMAGESMITH_MAX_CONCURRENT` | `1` | Pages processed at once. Higher values use more CPU and memory |
| `IMAGESMITH_THREADS` | `0` | ONNX Runtime threads per page; `0` = automatic (all physical cores) |
| `IMAGESMITH_MAX_QUEUE` | `32` | Queue limit; requests beyond it get an immediate 503 |

- When concurrency > 1 and `threads` is not set explicitly, it is assigned automatically: `threads = max(2, logical_cores // (2 × concurrency))`
- On a 4-core machine concurrency brings almost no benefit; memory grows linearly with concurrency, so keep the default `1` on small-memory machines
- Within a single page, translation and inpainting overlap automatically (on by default); set `IMAGESMITH_NO_OVERLAP=1` for fully serial execution when debugging

## API

| Method | Path | Purpose |
| ------ | ---- | ------- |
| GET | `/healthz` | Health check (includes `rss_mb`) |
| GET | `/v1/models` | Model list: `gpt-image-1` (for OpenAI Images clients), `image-translate`, `image-translate-bubble` |
| GET | `/v1/capabilities` | Declaration table + current defaults (parameter types/ranges/enums/labels, translator and inpainter availability, upload limit) |
| POST | `/translate/with-form/image/stream` | **ComicRead** frame stream: multipart `image` + `config` (manga-image-translator JSON); frame = 1-byte status + 4-byte big-endian length + payload |
| POST | `/translate/with-form/image` | Same as above, returns a single PNG |
| POST | `/web/translate/stream` | Web UI frame stream: same as ComicRead; saves the original and translated images to `web_results/` (rolling 30 sets) |
| GET | `/web/results` | Web history list (`limit` / `offset`, default 10) |
| GET | `/web/results/{name}` | Web history image |
| POST | `/v1/images/edits` | **OpenAI Images** protocol: multipart `image` or `image[]` (JSON + data URLs also supported); a prompt of "translate to English" changes the target language; returns `{"created":..,"data":[{"b64_json":..}]}` |
| POST | `/v1/images/generations` | No text-to-image: always 400 `unsupported_capability` |
| GET | `/`, `/ui` | Single-page UI; returns service info JSON when `Accept: application/json` |
| GET | `/debug/list`, `/debug/{in,out,meta}/{name}` | Captured payloads (written to disk when `save_debug: true`) |

## Verified clients

| Client | Protocol | Notes |
| ------ | -------- | ----- |
| [ComicRead](https://github.com/hymbz/ComicReadScript) | `/translate/with-form/image/stream` (frame stream) | Works out of the box; **the default config is tuned for manga-image-translator** (detection_size 1024 / box_threshold 0.8). We recommend our config instead (detection_limit 2048 / box_threshold 0.45) |
| [Flare](https://github.com/flaresocialapp/Flare) | `/v1/images/edits` (OpenAI Images) | Needs a reverse proxy (HTTPS): Android blocks cleartext HTTP by default, so a direct `http://` connection is blocked by the system; put Caddy/nginx in front to provide TLS |

## Tech stack

| Layer | Choice |
| ----- | ------ |
| Language / runtime | **Python ≥3.10** (image uses 3.12), single process, no Node, no database, no message queue |
| HTTP server | **FastAPI** + uvicorn, pydantic v2, python-multipart |
| Image / inference | numpy, opencv-python-headless, onnxruntime, Pillow; **no torch dependency** |
| Translation | Baidu / Aliyun / DeepL / Youdao / Caiyun / Microsoft Azure (+ experimental Papago), plus an OpenAI-compatible client set (ChatGPT / DeepSeek / Gemini / Zhipu GLM / Kimi / Groq / AtlasCloud / Sakura / Ollama), all via direct `urllib` calls with no SDKs |
| Frontend | **No build chain**: built-in single-page UI (one static HTML + vanilla JS) and `/docs` (FastAPI Swagger) |
| Testing | pytest + FastAPI `TestClient` (httpx), **243 offline cases**, no model loading and no keys needed |
| Packaging | Docker (`python:3.12-slim` + `fonts-noto-cjk`), models bundled in the image (~1 GB) |

## Documentation

| File | Contents |
| ---- | -------- |
| [DESIGN.md](DESIGN.md) | Positioning, architecture, entry layers, configuration, models, pipeline, translation, inpainting, typesetting, attribution, security model |
| [DEPLOY.md](DEPLOY.md) | Docker deployment, models, configuration, ports and reverse proxy, FAQ |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | More examples and per-stage timings |

## Attribution (summary)

- **Code ported**: [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) (GPL-3.0) — config models, typesetting, text-line merging, translators
- **Model weights**: [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0), [Korean PP-OCRv5 rec](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx) (Apache-2.0), [bubble detection RT-DETR](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) (Apache-2.0), [LaMa](https://huggingface.co/neavo/lama-large-fp32-unified-webgpu) (MIT, CPU compatibility patch), [comic-text-detector](https://huggingface.co/mayocream/comic-text-detector-onnx) (HF mirror, original project GPL-3.0), [Koharu YOLO26s-seg](https://huggingface.co/Liiesl/bubble-segment-onnx) (AGPL-3.0)
- **Algorithm reference**: [koharu-rs/koharu](https://github.com/koharu-rs/koharu) (Apache-2.0) — vertical layout and line-breaking (kinsoku) ideas; no code copied

Per-item licenses and scope of use: [DESIGN.md §12 Attribution](DESIGN.md#12-借物表).

## License

GPL-3.0. Because parts of [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) were ported, this project constitutes a derivative work of it.
