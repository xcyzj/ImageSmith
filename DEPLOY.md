# 部署（Docker / 飞牛 DS）

## 目录长这样

```
ImageSmith/
├─ Dockerfile
├─ docker-compose.yml
├─ .env                  ← 密钥（自己填，不进仓库）
├─ config/imagesmith.yml  ← 服务端默认配置
├─ models/
│  ├─ .ocr_models_manga/  PP-OCRv6_manga det/rec + ppocrv6_dict.txt
│  │                      （可选）ko_rec.onnx + ko_dict.txt = 韩文 OCR
│  ├─ .inpaint_models/    aot.onnx
│  └─ .bubble_models/     detector.onnx
├─ imagesmith/            代码
└─ requirements.txt
```

模型没有烤进镜像，走挂载（`./models:/app/assets`）；镜像是纯运行时 + 中日文字体。

韩文 OCR 是可选的：把 `ko_rec.onnx`（13.4MB）与 `ko_dict.txt` 同时放进 `.ocr_models_manga/` 就会自动加载，不需要改配置；缺一个就只跑日文（日志会 warning）。det 与日文共用，竖排按 JP 胜出的旋转方向再读一遍。回滚直接删这两个文件。

## 起服务

```bash
cd /vol1/1000/Docker/ImageSmith
cp .env.example .env      # 填 BAIDU_APP_ID / BAIDU_SECRET_KEY（或任一 LLM 的 key）
docker compose up -d --build
docker compose logs -f
```

默认口令与暴露面（2026-11-09 起）：

- **密钥只从 `.env` 来**。compose 不再给百度 appid/key 默认值；不填就只能翻译器降级（输出=原图）。
- **端口**：仓库里的 `docker-compose.yml`（自用）直接映射 `"8000:8000"`，LAN 设备可连；`imagesmith.example.yml` 与服务端默认仍是 `127.0.0.1`。要上公网时把 compose 的 ports 改回 `"127.0.0.1:8000:8000"` 并走下面的「对外暴露」。
- 容器内必须听 `0.0.0.0`（端口映射的前提），由 compose 的 `IMAGESMITH_HOST` 显式设置；命令行直接跑 `imagesmith serve` 时默认仍是 `127.0.0.1`。
- 服务端默认值只读：客户端每次请求带的 config 只影响这次任务，不改服务端配置（DESIGN §6.4 / §19.3）。
- **ComicRead 是浏览器脚本、天然跨源**，所以 CORS 默认 `*` 开箱可用，不用配。要收紧再把它设成逗号分隔的具体 origin（白名单之外不回 ACAO 头）；代价自己权衡：任何网页都能借用户浏览器调本服务（无 cookie 凭据）。

拉不到 docker.io 时给基础镜像换源：

```bash
BASE_IMAGE=docker.1ms.run/library/python:3.12-slim docker compose up -d --build
```

## 接口

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/` | 浏览器（Accept 含 text/html）给单页 UI，其余给 JSON |
| GET | `/ui` | 单页 UI（永远返回页面） |
| GET | `/healthz` | 健康检查（含队列、内存、密钥是否注入） |
| GET | `/v1/models` | 伪模型列表（image-translate） |
| POST | `/v1/images/generations` | 400 `unsupported_capability`（只做图片翻译，不做文生图） |
| POST | `/translate/with-form/image/stream` | ComicRead 帧流（multipart: image + config） |
| POST | `/translate/with-form/image` | 同上，一次性返回 PNG |
| POST | `/v1/images/edits` | 伪装 OpenAI Images（multipart: image + prompt） |
| GET | `/debug/list`、`/debug/{in,out,meta}/{name}` | 抓包查看；**默认不注册**，需 `save_debug` 或 `debug_endpoints` 打开 |

自测：

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/models
# 真图翻译（把 test.jpg 换成任意漫画页）
curl -s -X POST http://127.0.0.1:8000/v1/images/edits \
  -F "image=@test.jpg" -F "prompt=translate to Chinese" \
  -F "response_format=b64_json" -o out.json
```

ComicRead：脚本里把「自定义服务器 URL」填 `http://<NAS-IP>:8000`（根路径，不要填 `/ui`），配置键沿用 MMT 的写法
（`translator/detector/ocr/inpainter/box_threshold...` 都会被宽容解析，不认识的键忽略，永不报错）。

「翻译服务」下拉是 ComicRead 自己抓的：它 `GET /`、用正则从 HTML 里抠 `validTranslators` 数组。
所以根路径默认回 HTML（只列当前 `available` 的翻译器），`Accept: application/json` 时才回 JSON。
下拉里 `deepseek`/`deepseek-vision` 可能显示原始 id——ComicRead 的本地化表只有 9 个老名字，不是我们没返回。

## 常用开关（yml 或环境变量都能改）

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `IMAGESMITH_TARGET_LANG` | zh | 目标语言 |
| `IMAGESMITH_TRANSLATOR` | baidu | baidu / chatgpt / deepseek / custom_openai / groq / atlascloud / sakura / none；详见 README「翻译器与密钥」，未知值请求返回 400 |
| `IMAGESMITH_HOST` | 127.0.0.1 | 监听地址；Docker 里 compose 显式设为 0.0.0.0（端口映射需要） |
| `IMAGESMITH_PORT` | 8000 | 监听端口 |
| `IMAGESMITH_DETECTION_LIMIT` | 2048 | 检测时长边上限，越大越准越慢 |
| `IMAGESMITH_MAX_CONCURRENT` | 1 | 并发页数 |
| `IMAGESMITH_MAX_QUEUE` | 32 | 排队上限；满了三个入口都返回 503 `queue_full` |
| `IMAGESMITH_CORS_ORIGINS` | `*` | 跨源：`*`=放行任意来源（ComicRead 默认可用）；逗号分隔则按白名单收紧；空串=不注册 CORS 中间件 |
| `IMAGESMITH_THREADS` | 4 | ONNX 线程数 |
| `IMAGESMITH_BUBBLE_DETECTOR` | auto | auto / always / off |
| `IMAGESMITH_INPAINTER` | auto | auto / flat / aot / none |
| `IMAGESMITH_<ID>_VISION_MODEL` | 空 | 该厂商的视觉模型。配上之后登记表里**多出一档 `<id>-vision`**（如 `deepseek-vision`「DeepSeek 视觉」）；纯文本档仍不发图，请求可显式写 `vision: true/false` 覆盖。没配则视觉档不出现，点名请求 → 400 `unsupported_vision` |
| `DEEPSEEK_MODEL` / `OPENAI_MODEL` 等 | deepseek-chat / gpt-4o-mini | 各厂商文本模型（MMT 同名的环境变量，不用加前缀） |
| `IMAGESMITH_VISION_MAX_EDGE` | 1024 | 送给视觉模型的图片长边（夹紧 256–2048）；越大越准、token 越多 |
| `IMAGESMITH_<ID>_EXTRA_JSON` | 空 | 逃生口：原样并进 /chat/completions 请求体的 JSON。思考已强制关闭（代码默认），一般不用配；想开思考或传别家私有字段才用，写 `null` 可删键。`IMAGESMITH_TRANSLATOR_EXTRA_JSON` 是全局版 |
| `IMAGESMITH_TRANSLATE_ONOMATOPOEIA` | true | 气泡内拟声词是否翻译；气泡外的恒保持原文 |
| `IMAGESMITH_STITCH_BUBBLES` | true | 相切气泡拼句翻译 |
| `IMAGESMITH_FONT_SIZE_READABLE` | 12 | 字号可读下限 |
| `IMAGESMITH_SAVE_DEBUG` | false | 落盘原图/译图/识别结果（联调用）；同时会注册 `/debug/*` |
| `IMAGESMITH_DEBUG_ENDPOINTS` | false | 只开 `/debug/*` 只读端点、不落盘（默认关，安全考虑） |
| `IMAGESMITH_DEBUG_DIR` | debug | 落盘目录（已挂载 ./debug:/app/debug） |
| `IMAGESMITH_ORT_ARENA` | true | ONNX 内存 arena；true 快 5~10%（每页结束会 malloc_trim 还堆） |
| `IMAGESMITH_INPAINT_MAX_EDGE` | 512 | 擦字 ROI 最长边上限（内存随面积超线性增长） |
| `MALLOC_ARENA_MAX` / `MALLOC_TRIM_THRESHOLD_` | 2 / 131072 | glibc 更早归还空闲堆 |

## 调试与联调（抓包）

先把 `IMAGESMITH_SAVE_DEBUG=true`（落盘 + 顺带开端点）或 `IMAGESMITH_DEBUG_ENDPOINTS=true`（只开端点）写进 `.env` 并重启。**默认两者都关**，此时 `/debug/*` 直接 404——这些端点无鉴权，同网段可读全部抓包图。
开了之后，每翻一页会在宿主机 `./debug/` 下留三份东西：

- `<name>_in.bin` —— ComicRead 送上来的**原始字节**（前后对比的"前"）
- `<name>_out.png` —— 我们返回的**译图**（"后"）
- `<name>.json` —— 这次请求的原始 config、生效配置、以及每个文字块的识别结果
  （`rect` / `direction` / `source` / `target` / `prob` / `kind` / `font_size`）

HTTP 直接取（不用进容器）：

```bash
curl http://<NAS-IP>:8000/healthz                    # 健康 + 密钥是否注入了
curl http://<NAS-IP>:8000/debug/list?limit=20        # 最近 20 页的清单（含识别块数与耗时）
curl -o in.png  http://<NAS-IP>:8000/debug/in/<name>
curl -o out.png http://<NAS-IP>:8000/debug/out/<name>
curl http://<NAS-IP>:8000/debug/meta/<name>          # 逐块识别文本，用于召回率统计
```

`<name>` 形如 `20261108-214233-118`（时间戳），从 `/debug/list` 里拿。

用途：① ComicRead 真机翻页后，我直接取该页 before/after 对比；② `/debug/meta` 里的
`regions` 与人工标注对照，算小字/拟声词的漏检率；③ 队列行为用 `/debug/list` 的
`elapsed` 序列验证。`./debug` 会持续增长，联调完可以 `rm -rf debug/*`。

### 内存水位线

`/healthz` 现在带 `rss_mb`（毫秒级、无依赖），翻几页后看它就知道会不会顶到内存上限：

```bash
curl -s http://<NAS-IP>:8000/healthz | python -c "import json,sys;d=json.load(sys.stdin);print(d['rss_mb'],'MB', d['ort_arena'], d['inpaint_max_edge'])"
```

两个开关的作用范围（实测，1600×1200 的擦字 ROI）：

| 配置 | 峰值内存 | 单次擦除 |
|---|---|---|
| 无上限（旧默认） | 1689 MB | 9.95 s |
| roi ≤768 | 474 MB | 2.88 s |
| **roi ≤512（现在的默认）** | **270 MB** | **1.67 s** |

策略：**允许短时高占用，只要求跑完落回去**。所以 arena 保持开启（速度），
每页处理完调用 `malloc_trim(0)` 把空闲堆还给系统（`imagesmith/core/mem.py`，几毫秒）。

小气泡（<512px）完全不受影响；只有压在画面上的大块拟声词/旁白会被先缩小再放大回去。

## 对外暴露（可选，默认不做）

默认只听 `127.0.0.1`。要让公网/异地访问，**不要直接映射 uvicorn 端口**，按顺序套一层：

1. **反向代理 + TLS + Basic Auth**（Caddy / nginx / OAuth2 Proxy）：只有反代端口对外，uvicorn 仍只听回环；
2. **或隧道 + 身份层**（Cloudflare Tunnel + Access）：不开放入站端口；frp 只做端口转发，必须自己再套认证；
3. 反代层做 **per-IP 限流**（应用层只有队列上限）；
4. `/debug/*` 保持关闭；有反代/固定站点时把 `IMAGESMITH_CORS_ORIGINS` 收成具体 origin（默认 `*` 是给 ComicRead 免配置留的）；
5. 应用层 API key（`IMAGESMITH_API_KEY` + Bearer）**尚未实现**，见 DESIGN §19.4 的待办。

## 预期

- 镜像 400–600MB（MMT 是 15GB）
- 单页 1.5–3s（本地算力 0.9–1.7s，其余是翻译接口往返）；MMT 同图 16–23s（你的配置）/ 57–63s（默认配置）
## 构建常见问题（网络）

- **拉不到 python:3.12-slim** → `BASE_IMAGE=docker.1ms.run/library/python:3.12-slim docker compose up -d --build`
- **pip 慢/超时** → 在 Dockerfile 的 `pip install` 前加一行：
  `RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple`
- **apt 慢**（装 fonts-noto-cjk）→ 若 NAS 已配国内 debian 源一般没问题；不行就把 `apt-get update` 换成
  `sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && apt-get update`
- 构建失败时把 `docker compose logs` / 构建日志发我，我按报错改。
## 备注：镜像源已预置

`.env` 里已经写好（NAS 上已确认能拉到）：

```ini
BASE_IMAGE=docker.1ms.run/library/python:3.12-slim
APT_MIRROR=mirrors.aliyun.com
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
```

换别的源直接改 .env 重跑 `docker compose up -d --build` 即可，不用动 Dockerfile。

## 客户端参数：哪些生效、哪些忽略

ComicRead 每次请求都会带一份 MMT 风格的 config。我们**全部宽容解析**：认识的生效，
不认识的不报错，但会记日志并写进 `/debug/meta` 的 `ignored_config_keys`。

生效的键：

| 客户端下发 | 我们的字段 | 说明 |
|---|---|---|
| `translator.translator` | `translator` | 登记表的 id 或别名（baidu / chatgpt / deepseek / custom_openai / groq / atlascloud / sakura / none；`openai`→chatgpt、`original`→none） |
| `translator.target_lang` | `target_lang` | CHS/CHT/ENG/JPN/KOR 与 zh/en/ja/ko 都认 |
| `detector.detection_size` / `detection_size` | `detection_limit` | 客户端发了就用客户端的 |
| `box_threshold` / `detector.box_threshold` | `box_threshold` | 同上 |
| `detector.text_threshold` | `detect_threshold` | |
| `unclip_ratio` / `detector.unclip_ratio` | `unclip_ratio` | |
| `mask_dilation_offset` | `mask_dilation` | 实际膨胀量还会按区域尺度封顶 |
| `translate_onomatopoeia` / `translate_sfx` | `translate_onomatopoeia` | 气泡内拟声词是否翻译；气泡外恒保持原文 |
| `render.direction` | `direction` | auto / horizontal / vertical |
| `inpainter.inpainter` | `inpainter` | none / original → 不擦字 |
| `inpainter.inpainting_size` / `inpainting_size` | `inpaint_max_edge` | 擦除 ROI 长边；超过 2048 会被硬上限截断（防 OOM） |

有意忽略的键（理由写在 `_IGNORED`，随请求记进 `/debug/meta`）：
`kernel_size`、`detector.detector`、`ocr`、`ocr.ocr`、
`upscaler`、`colorizer`、`force_simplified_chinese`、`verbose`。

### 默认值与优先级

优先级：**请求参数 > 环境变量 > config/imagesmith.yml > 内置默认**。
客户端显式下发的值一律照办，默认值只在客户端没发时生效；唯一例外是 `inpaint_max_edge` 的防 OOM 硬上限 2048。

```yaml
detection_limit: 2048   # 内置默认；1024 时斜排小字会被切成竖条，2048 才读全
box_threshold: 0.45     # 内置默认（manga det 配套值；通用 A 模型才用 0.6）
unclip_ratio: 2.3       # 内置默认
```

注意：ComicRead 自己默认下发 1024px / 阈值 0.8（那是为 MMT 省时间调的），
那组值会被原样采用；要吃到 2048/0.45，请在 ComicRead 里把"文本扫描清晰度"调到 2048、
"文本框阈值"调到 0.45。当前服务端默认值随时可从 `/healthz` 的 `detection_limit`、
`box_threshold`、`unclip_ratio` 看到。

### 单页 UI 下发什么（diff）

上面的映射表不是手写的：它是 `imagesmith/params.py` 声明表的产物（`tests/test_params.py` 逐条校验），`GET /v1/capabilities` 也由同一张表生成。

网页默认**一个参数都不发**：它只把你在页面上改过的项放进 `config`，其余键由服务端默认值决定。所以：

- 服务端改了默认值（配置文件/环境变量），页面刷新即跟随，不用清缓存；
- 页面存在浏览器里的只是 diff（`localStorage` 键 `imagesmith.ui.diff.v1`），换机器/换浏览器互不影响；
- 「重置参数」清空 diff，回到服务端默认值（等价于新客户端第一次打开）；
- 页面的可调范围、枚举、中英标签、以及翻译器/擦字器是否可用（缺密钥/缺模型会标灰并给原因）都以 `/v1/capabilities` 为准，前端没有第二份；
- 默认页只显示声明表标了 `basic` 的 8 项（每个只画图标+值，参数名在 tooltip 里），右上角齿轮里勾「高级选项」才显示全部 22 项（每组自适应多列网格，横向铺开；状态存 `imagesmith.ui.advanced`）；语言按钮（`imagesmith.ui.lang`）在齿轮左边，中英文覆盖静态文案、参数标签、枚举项与阶段名；
- `/debug/*` 没开时（默认）「同步结果」按钮直接禁用，不请求 404 接口。

要确认某个键当前的实际默认值：`curl http://127.0.0.1:8000/v1/capabilities`，或看 `/healthz` 的摘要字段。