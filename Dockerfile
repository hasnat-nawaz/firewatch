# FireWatch-PK API image. Multi-stage: build the Python packages in one stage, copy only the result
# into a slim runtime with a non-root user. Contains code + the production model only (no training data).

FROM python:3.14-slim AS builder
COPY requirements-api.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r requirements-api.txt

FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 app
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY data_pipeline/__init__.py data_pipeline/config.py data_pipeline/grid.py data_pipeline/fires.py data_pipeline/
COPY model_pipeline/__init__.py model_pipeline/settings.py model_pipeline/data.py model_pipeline/recommend.py model_pipeline/
COPY api/ api/
COPY models/current.json models/
COPY models/production/ models/production/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
