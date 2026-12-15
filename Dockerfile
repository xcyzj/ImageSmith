# ImageSmith —— 图像文字翻译服务
# 设计：镜像自带模型（下载脚本从 GitHub Release 拉模型包，约 390MB），开箱即用；
#      也可挂载 /app/assets 覆盖（例如换别的模型）。镜像总计约 1GB。
#
# 构建参数（都可从 .env / docker compose 传）：
#   BASE_IMAGE      基础镜像；国内拉不动 docker.io 时用镜像站，例如
#                   docker.1ms.run/library/python:3.12-slim
#   APT_MIRROR      debian 源镜像站，例如 mirrors.aliyun.com
#   PIP_INDEX_URL   pip 源，例如 https://mirrors.aliyun.com/pypi/simple
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG APT_MIRROR=
ARG PIP_INDEX_URL=

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    IMAGESMITH_CONFIG_FILE=/config/imagesmith.yml

# 中日文字体（不装的话排版只能退回 DejaVu，中日文会变方块）
RUN if [ -n "$APT_MIRROR" ]; then \
      sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
    fi \
 && apt-get update \
 && apt-get install -y --no-install-recommends fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN if [ -n "$PIP_INDEX_URL" ]; then \
      pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

COPY imagesmith ./imagesmith
COPY scripts ./scripts
COPY imagesmith.example.yml ./
COPY README.md DESIGN.md DEPLOY.md ./

# 模型随镜像：从 GitHub Release 拉模型包（6 项，约 390MB）解压到 /app/assets
RUN python scripts/download_models.py --dest /app/assets

# 配置挂载；模型已在镜像里，挂载 /app/assets 可覆盖
VOLUME ["/config"]
EXPOSE 8000

# 非 root 运行
RUN useradd -m -u 10001 imagesmith && chown -R imagesmith:imagesmith /app
USER imagesmith

# 容器内必须听 0.0.0.0 才能被端口映射转发；对外暴露范围由宿主机绑定决定
# （compose 默认 127.0.0.1:8000:8000；直接 docker run -p 则是所有网卡，请自己加 127.0.0.1:）
CMD ["python", "-m", "imagesmith", "serve", "--host", "0.0.0.0", "--port", "8000"]
