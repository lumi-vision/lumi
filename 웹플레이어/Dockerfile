FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LUMI_DATA_DIR=/data
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server ./server
COPY subtitle_mcp ./subtitle_mcp
COPY --from=lumi-mcp / ./hazard_mcp
COPY --from=lumi-rag / ./hazard_rag
COPY web ./web
RUN useradd -m -u 10001 lumi && mkdir /data && chown lumi:lumi /data /app
USER lumi
EXPOSE 8765
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
