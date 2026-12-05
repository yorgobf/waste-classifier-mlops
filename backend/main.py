"""FastAPI application.

TODO (Phase 3):
- lifespan: load the model once at startup (backend.model_loader).
- POST /predict   -> {label, confidence, top3, bin, model_version}
- GET  /model-info -> model name, alias, version, run id
- GET  /ready     -> 503 until the model is loaded, then 200
- GET  /health    -> process is alive
- Mount frontend/ as static files at "/".
- Config from environment variables: PORT, MAX_UPLOAD_MB, LOG_LEVEL.
- One JSON log line per request on stdout.
"""
