# CPU image: API + MCP server + media pipeline with the mock backend. Runs on a laptop (incl. an 8 GB M1).
# BASE lets you swap registries if Docker Hub rate-limits you, e.g. --build-arg BASE=mirror.gcr.io/library/python:3.12-slim
ARG BASE=python:3.12-slim
FROM ${BASE}

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY patchbay ./patchbay
RUN pip install --no-cache-dir ".[api,mcp]" && useradd -m -u 1000 patchbay \
    && mkdir -p /data/outputs /data/patches && chown -R patchbay /data
USER patchbay

ENV PATCHBAY_BACKEND=mock \
    PATCHBAY_OUTPUT_DIR=/data/outputs \
    PATCHBAY_PATCH_DIR=/data/patches
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["patchbay-api", "--host", "0.0.0.0", "--port", "8000"]
