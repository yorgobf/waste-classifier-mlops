# Waste Classifier MLOps

A web app that classifies a photo of waste into one of the 9 [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste)
classes (Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash,
Vegetation) and tells you which bin it goes in: **recycling**, **compost** or **landfill**.

The model is a PyTorch MobileNetV3 trained with transfer learning. Around it is an MLOps pipeline: DVC (Azure
Blob) for data versions, MLflow on DagsHub for experiment tracking and the model registry, Docker, GitHub
Actions for CI/CD and continuous training, and Render for hosting. See [docs/PLAN.md](docs/PLAN.md) for the
full plan.

## Try it

**Live:** https://waste-classifier-mlops.onrender.com: drop in a photo, or use one of the
[sample images](docs/samples/) (one per class, from the held-out eval split).

```bash
curl -F "file=@docs/samples/glass.jpg" https://waste-classifier-mlops.onrender.com/predict
curl https://waste-classifier-mlops.onrender.com/model-info     # which model version is serving
```

The free Render instance sleeps after 15 minutes without traffic, so the first request can take about a
minute.

## Architecture

The **backend** (`backend/`) is a FastAPI service that loads the model the registry's `champion` alias points
to at startup and exposes `/predict`, `/model-info`, `/ready` and `/health`; it also serves the frontend's
static files. The **frontend** (`frontend/`) is a plain HTML/JS client with no build step that talks to the
backend only over HTTP with `fetch()`, so it could move to its own container later. Image preprocessing lives in
the shared `waste/` package and is used by both training (`ml/`) and serving, so the two never drift apart.

## Repository layout

```
waste/      shared labels + preprocessing (training AND serving)
ml/         splits, data validation, training, evaluation, promotion, rollback
backend/    FastAPI inference API
frontend/   static web client
tests/      pytest suite
scripts/    smoke_test.py: checks a running instance (CI, staging, production)
data/       DVC pointer files only
docs/       plan, sample images
```

## Getting started

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # then fill in the values
ruff check .
pytest
```

## Run the app locally

With `MLFLOW_TRACKING_URI` and its credentials in `.env`, the app serves `models:/$MODEL_NAME@$MODEL_ALIAS`:

```bash
uvicorn backend.main:app --port 8000     # then open http://localhost:8000
```

`MODEL_NAME=waste-classifier` (the default) is the production model; `MODEL_ALIAS=champion` serves the
version continuous training last promoted.

| Endpoint | What it returns |
|---|---|
| `POST /predict` | form field `file` (an image) → `{label, confidence, top3, bin, probabilities, model_version}` |
| `GET /model-info` | name, alias, version, run id and URI of the served model (503 until loaded) |
| `GET /ready` | 200 once the model is loaded, 503 before (or if loading failed) |
| `GET /health` | 200 while the process is alive, with the `git_sha` the image was built from |

```bash
curl -F "file=@photo.jpg" http://localhost:8000/predict
```

Uploads are limited to `MAX_UPLOAD_MB` (413 if larger); files that aren't images get a 415. Every request
writes one JSON line to stdout with its request id, latency and, for predictions, the class, confidence and
model version.

## Run it in Docker

```bash
docker build -t waste-classifier .
docker run --env-file .env -p 8000:8000 waste-classifier          # serves the registry alias
```

The image holds no model, data or secrets: the model is downloaded from the registry at startup, and
credentials come from `--env-file` (or the hosting platform). To run without a registry, e.g. in CI, mount the
tiny test model and point `MODEL_URI` at it:

```bash
python -m tests.fixtures.make_test_model build/test-model
docker run -e MODEL_URI=/model -v "$PWD/build/test-model:/model:ro" -p 8000:8000 waste-classifier
```

The image is `python:3.11-slim` with CPU-only PyTorch, built in two stages and run as a non-root user.
It is about 1.7 GB, mostly PyTorch (about 700 MB). With the test model loaded the app uses about 310 MB RAM.

## Branch flow

```
feature/*  ──PR──▶  dev  ──PR──▶  staging  ──PR──▶  main
```

Branch each feature from `dev`. `dev`, `staging` and `main` are protected: changes only arrive through pull
requests with one approving review, with no force pushes or deletions.

## Workflows

Details, manual equivalents, rollback and troubleshooting: [DEPLOYMENT.md](DEPLOYMENT.md).

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | pull request into `dev`, `staging` or `main` | `lint` (ruff), `test` (pytest, no secrets), `docker` (build the image, run it with a tiny test model, smoke-test `/ready`, `/model-info` and `/predict`). All three are required checks. |
| `staging.yml` | push to `staging` | Build the image tagged with the commit SHA, run it in the runner against the real DagsHub registry, and smoke-test that it serves the current champion. |
| `deploy.yml` | push to `main` | Build and push `ghcr.io/<owner>/<repo>:<sha>`, trigger the Render deploy hook for that image, wait until production serves the new commit, then smoke-test it live and check `model_version` equals the champion. |
| `train.yml` | manual (`workflow_dispatch`), input `dataset_version` = `data-v1` / `data-v2` / `data-v2-bad` / `data-broken` | Pull that data version with DVC, validate it (a broken dataset stops here), then `ml.ct`: re-score the champion, apply the retraining rule, train a candidate, apply the promotion rule (floor 0.80, +0.02). If promoted: register it, tag it `approved=true`, move `champion`, restart Render and verify the live version. A rejected candidate ends green with the reason in the run summary. |
| `rollback.yml` | manual (`workflow_dispatch`), input `version` (+ optional `reason`, `model_name`) | `ml.rollback`: refuse unless that version is tagged `approved=true` (a refusal ends red and changes nothing), move `champion` to it and record `rolled_back_from` / `rollback_reason` on the version, then restart Render and wait until production serves that version and smoke-test it. Also used to roll forward again. |

## Demo results (production model `waste-classifier`)

All runs on GitHub's CPU runners, scored on the same 712 held-out eval images (macro-F1):

| Run | Workflow input | Outcome | Production serves |
|---|---|---|---|
| Initial release | Train `data-v1` | promoted v1, macro-F1 0.8607 ("no champion yet") | v1 |
| New data | Train `data-v2` | promoted v2, 0.9203 (+0.0597 over 0.8607) | **v2** |
| Bad data | Train `data-v2-bad` | rejected: 0.8260, −0.0943 vs the champion (above the 0.80 floor, caught by the comparison) | v2 (kept) |
| Broken data | Train `data-broken` | stopped at data validation, nothing trained | v2 (kept) |
| Rollback | Rollback `version=1` | champion → v1, Render restarted, verified live in 86 s | v1 |
| Roll forward | Rollback `version=2` | champion → v2, verified live in 65 s | **v2** |

A training run takes about 6–8 minutes on the runner (8 epochs, about 40 s each); a rollback takes about
1.5–2 minutes, since nothing is rebuilt or retrained.
