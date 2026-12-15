# 部署

## Docker（推荐）

镜像自带 6 项模型（约 390MB），拉下来就能跑。

### 方式 A：docker run

```bash
docker run -d --name imagesmith \
  -p 8000:8000 \
  -e BAIDU_APP_ID=xxx -e BAIDU_SECRET_KEY=yyy \
  -v "$PWD/config:/config:ro" \
  xcyzj/imagesmith:latest
```

### 方式 B：docker compose

```bash
mkdir -p config
cp imagesmith.example.yml config/imagesmith.yml
cp .env.example .env      # 填密钥
docker compose up -d
```

打开 `http://127.0.0.1:8000/`。

## 模型

镜像已含 6 项模型（OCR / 擦字 / 气泡 / CTD / Koharu / 字体），开箱即用。

要覆盖（换模型 / 自己下载）：取消 `docker-compose.yml` 里 `./models:/app/assets:ro` 的注释，模型放到 `models/`：

```bash
python scripts/download_models.py --dest models
```

## 配置

- 配置文件：`config/imagesmith.yml`（完整字段见 `imagesmith.example.yml`）
- 环境变量：`IMAGESMITH_<字段名大写>`（如 `IMAGESMITH_TARGET_LANG=en`）
- 密钥：`.env`（见 `.env.example`）
- 优先级：内置默认 < 配置文件 < 环境变量 < 请求参数

## 端口与反向代理

- 容器内监听 `0.0.0.0:8000`；`ports` 决定对外暴露（默认 `8000:8000`）
- 项目**无鉴权、无 TLS**，只建议内网使用；公网暴露请自行加反向代理（HTTPS）与鉴权

## 常见问题

- **模型缺失**：确认镜像完整（或 `models/` 挂载非空）
- **翻译报错**：检查 `.env` 里对应翻译器的密钥
- **内存**：单页峰值约 270MB（`inpaint_max_edge=512`）；并发调高前先看内存
