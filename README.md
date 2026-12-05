# Waste Classifier MLOps

A web app that classifies a photo of waste into one of the 9 [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste)
classes (Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash,
Vegetation) and tells you which bin it goes in: **recycling**, **compost** or **landfill**.

The model is a PyTorch MobileNetV3 trained with transfer learning. Around it is an MLOps pipeline: DVC (Azure
Blob) for data versions, MLflow on DagsHub for experiment tracking and the model registry, Docker, GitHub
Actions for CI/CD and continuous training, and Render for hosting. See [docs/PLAN.md](docs/PLAN.md) for the
full plan.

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
data/       DVC pointer files only
```

## Getting started

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # then fill in the values
ruff check .
pytest
```

## Branch flow

```
feature/*  ──PR──▶  dev  ──PR──▶  staging  ──PR──▶  main
```

Branch each feature from `dev`. `dev`, `staging` and `main` are protected: changes only arrive through pull
requests with one approving review, with no force pushes or deletions.

## Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | TODO | TODO |
| `staging.yml` | TODO | TODO |
| `deploy.yml` | TODO | TODO |
| `train.yml` | TODO | TODO |
| `rollback.yml` | TODO | TODO |
