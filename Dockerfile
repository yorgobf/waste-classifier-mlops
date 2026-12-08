# syntax=docker/dockerfile:1
# Waste classifier inference API.
#
#   docker build -t waste-classifier .
#   docker run --env-file .env -p 8000:8000 waste-classifier
#
# No model and no data are baked in: at startup the app downloads the model the registry's alias
# points to (MODEL_NAME@MODEL_ALIAS), using the MLflow credentials passed in at runtime.

# ---- Stage 1: install dependencies into a virtual environment -------------------------------
FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements first: this layer is rebuilt only when they change, not on every
# code change. requirements-serve.txt pulls CPU-only torch from download.pytorch.org (far smaller
# than the default CUDA build).
# The cache mount keeps pip's downloads between builds (outside the image), so a build that fails
# halfway on a slow connection doesn't start from zero, and it adds nothing to the image size.
COPY requirements-serve.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements-serve.txt

# ---- Stage 2: runtime image -------------------------------------------------------------------
FROM python:3.11-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# A non-root user: if the app is ever compromised, it can't modify the image or the system.
RUN useradd --create-home --uid 10001 app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY waste/ waste/
COPY backend/ backend/
COPY frontend/ frontend/

# The commit this image was built from (docker build --build-arg GIT_SHA=...), shown by /health.
# Declared last so a new commit only rebuilds these tiny layers. It is stored twice: as an ENV and
# in a file, because some platforms (Render, for prebuilt images) start the container with only
# their own environment variables, and a file in the image can't be dropped that way.
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA
RUN echo "$GIT_SHA" > /app/BUILD_SHA

USER app

EXPOSE 8000

# /health only says the process is alive. Platforms that route traffic (Render) should use /ready,
# which turns 200 once the model is loaded. slim has no curl, so use Python for the check.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

# backend.main reads $PORT and starts uvicorn without its access log (we write JSON request logs).
CMD ["python", "-m", "backend.main"]
