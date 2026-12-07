"""FastAPI inference service.

    uvicorn backend.main:app --port 8000      # or: python -m backend.main (reads PORT)

Endpoints:
    POST /predict     image upload -> {label, confidence, top3, bin, probabilities, model_version}
    GET  /model-info  name, alias, version and run id of the model being served
    GET  /ready       503 until the model is loaded, then 200 (the deploy health check)
    GET  /health      200 while the process is alive
    GET  /            the static frontend (frontend/)

The model loads in a background thread at startup, so /health answers at once and /ready flips to
200 only when the model can actually serve. If loading fails, /ready stays 503 and the error is
logged, so the platform keeps the previous healthy instance serving.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from torch import nn

from backend import model_loader
from backend.inference import predict_image
from backend.log import configure_logging
from backend.model_loader import ModelInfo
from backend.settings import Settings
from waste.preprocessing import ImageTooLargeError, InvalidImageError, load_image

try:  # local development: read .env. In Docker, variables come from --env-file / the platform.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("backend")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
# Decoded-size limit: a small, highly compressible upload can still expand to a huge image.
MAX_IMAGE_PIXELS = 40_000_000
QUIET_PATHS = {"/health", "/ready"}  # polled by health checks: logged at DEBUG only

Loader = Callable[[Settings], tuple[nn.Module, ModelInfo]]


class ModelState:
    """What the API knows about the model. Written once by the loader thread."""

    def __init__(self) -> None:
        self.model: nn.Module | None = None
        self.info: ModelInfo | None = None
        self.error: str | None = None
        self.ready = False


def create_app(settings: Settings | None = None, loader: Loader | None = None) -> FastAPI:
    """Build the app. Tests pass their own settings and loader (e.g. a slow or failing one)."""
    settings = settings or Settings.from_env()
    loader = loader or model_loader.load_model
    state = ModelState()

    def load_in_background() -> None:
        start = time.perf_counter()
        try:
            model, info = loader(settings)
        except Exception as exc:
            state.error = f"{type(exc).__name__}: {exc}"
            logger.exception("model loading failed")
            return
        state.model, state.info, state.ready = model, info, True
        logger.info(
            "model loaded",
            extra={
                "model_name": info.name,
                "model_alias": info.alias,
                "model_version": info.version,
                "run_id": info.run_id,
                "model_uri": info.uri,
                "load_seconds": round(time.perf_counter() - start, 2),
            },
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        source = settings.model_uri or f"models:/{settings.model_name}@{settings.model_alias}"
        logger.info(
            "starting; loading model", extra={"model_source": source, "git_sha": settings.git_sha}
        )
        threading.Thread(target=load_in_background, name="model-loader", daemon=True).start()
        yield

    app = FastAPI(title="Waste Classifier", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.model_state = state

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.log = {}  # endpoints add fields here (predicted class, ...)
        start = time.perf_counter()

        # Reject oversized uploads from the header, before the body is read and parsed.
        length = request.headers.get("content-length", "")
        # Allow some room for the multipart envelope around the file.
        too_large = length.isdigit() and int(length) > settings.max_upload_bytes + 64 * 1024
        if request.url.path == "/predict" and too_large:
            response = too_large_response(settings)
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "unhandled error",
                    extra={"request_id": request_id, "path": request.url.path},
                )
                raise

        response.headers["X-Request-ID"] = request_id
        level = logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO
        logger.log(
            level,
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                **request.state.log,
            },
        )
        return response

    def require_ready() -> None:
        if not state.ready:
            raise HTTPException(503, "model is not loaded yet")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "git_sha": settings.git_sha}

    @app.get("/ready")
    def ready(response: Response) -> dict:
        if state.ready:
            return {"status": "ready", "model_version": state.info.version}
        response.status_code = 503
        # The error details are in the logs; don't expose internals to the public.
        return {"status": "error" if state.error else "loading"}

    @app.get("/model-info")
    def model_info() -> dict:
        require_ready()
        return asdict(state.info)

    @app.post("/predict")
    def predict(request: Request, file: Annotated[UploadFile, File()]) -> dict:
        # A plain `def` endpoint: FastAPI runs it in a thread pool, so the CPU-heavy model call
        # doesn't block the event loop (and /health keeps answering during a prediction).
        require_ready()
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"file is larger than {settings.max_upload_mb:g} MB")
        if not data:
            raise HTTPException(400, "the uploaded file is empty")
        try:
            image = load_image(data, max_pixels=MAX_IMAGE_PIXELS)
        except ImageTooLargeError as exc:
            raise HTTPException(413, str(exc)) from exc
        except InvalidImageError as exc:
            raise HTTPException(
                415, "the file is not an image that can be read (use JPEG, PNG or WebP)"
            ) from exc

        result = predict_image(state.model, image)
        result["model_version"] = state.info.version
        request.state.log.update(
            {
                "predicted": result["label"],
                "confidence": round(result["confidence"], 4),
                "model_version": state.info.version,
                "image_size": f"{image.width}x{image.height}",
            }
        )
        return result

    # Last, so the API routes above take precedence over static files.
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


def too_large_response(settings: Settings) -> JSONResponse:
    return JSONResponse(
        {"detail": f"file is larger than {settings.max_upload_mb:g} MB"}, status_code=413
    )


app = create_app()


if __name__ == "__main__":
    import os

    import uvicorn

    # access_log=False: our middleware already writes one JSON line per request.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), access_log=False)
