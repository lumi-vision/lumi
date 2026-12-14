FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS dependencies

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-compile --index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0+cpu torchvision==0.28.0+cpu
COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --no-compile -r /opt/requirements.txt && pip check
# The web client uses the v1 SDK. The explanation server needs the v2 SDK.
RUN python -m venv --system-site-packages /opt/mcp \
    && /opt/mcp/bin/pip install --no-cache-dir --no-compile mcp==2.3.0 \
    && /opt/mcp/bin/pip check

FROM dependencies AS player
ENV PYTHONPATH=/opt/lumi/resources:/opt/lumi/models \
    LUMI_B2_PYTHON=/usr/local/bin/python LUMI_B2_DEVICE=cpu \
    LUMI_FFMPEG=/usr/bin/ffmpeg LUMI_FFPROBE=/usr/bin/ffprobe \
    LUMI_B2_FFMPEG_DIR=/usr/bin IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    LUMI_HOST=127.0.0.1 LUMI_PORT=8000 LUMI_PUBLIC=0 \
    LUMI_MCP_URL=http://127.0.0.1:8000/mcp LUMI_PIPELINE_MCP_URL=http://127.0.0.1:8000/mcp \
    LUMI_ENGINE_CACHE_DIR=/opt/lumi/data/web_player/engine-cache \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /opt/lumi
RUN useradd --create-home --uid 10001 lumi && install -d -o lumi -g lumi /opt/lumi/data
COPY resources/ resources/
COPY models/ models/
COPY docker/start.sh docker/health.py docker/
USER lumi
WORKDIR /opt/lumi/resources
VOLUME ["/opt/lumi/data"]
EXPOSE 8765
HEALTHCHECK --interval=20s --timeout=6s --start-period=60s --retries=3 \
    CMD ["python", "../docker/health.py"]
CMD ["bash", "../docker/start.sh"]
