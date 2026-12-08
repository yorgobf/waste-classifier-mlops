# CLAUDE.md

Context and rules for every Claude Code session in this repository.

## Project

University MLOps final project (group of 3). A web app that classifies a photo of waste into one of the
9 RealWaste classes and says which bin it goes in (recycling / compost / landfill). The full plan is in
[docs/PLAN.md](docs/PLAN.md); read it before starting a phase.

- **Model:** PyTorch, MobileNetV3 transfer learning, CPU-only.
- **Backend:** FastAPI (`backend/`). Serves the model and the static frontend files.
- **Frontend:** static HTML/JS client (`frontend/`), no build step; calls the API with `fetch()`.
- **Experiment tracking / registry:** MLflow on DagsHub. Production loads `models:/<MODEL_NAME>@<MODEL_ALIAS>`
  (alias `champion`), never a fixed file.
- **Data versioning:** DVC with an Azure Blob remote.
- **Packaging / CI/CD / CT:** Docker, GitHub Actions (CI, staging, deploy, continuous training, rollback).
- **Hosting:** Render.

## Rules

- **Stack:** Python 3.11, PyTorch CPU-only (wheels from https://download.pytorch.org/whl/cpu), FastAPI,
  pytest, ruff.
- **One preprocessing module.** Image preprocessing lives ONLY in `waste/preprocessing.py` and is imported by
  both training (`ml/`) and serving (`backend/`). Never re-implement resize/normalize elsewhere; that causes
  training/serving skew.
- **Config via environment variables (twelve-factor).** Never hardcode URIs, tokens or paths. Whenever a new
  variable is added, add it to `.env.example` in the same change. The real `.env` is never committed and is
  only loaded via `python-dotenv` or `docker --env-file` (so values in it are unquoted). Do not read or print
  `.env`.
- **Never commit** data, model files (`*.pt`, `mlruns/`), `.env` or credentials. Data is tracked with DVC only
  (`data/` holds `.dvc` pointer files).
- **Frontend/backend separation.** They are separate folders in this one repo. The frontend talks to the
  backend only through the HTTP API (`/predict`, `/model-info`), so it could move to its own container later.
  No backend imports or server-side templating in the frontend.
- **The user does ALL git commits, tags, pushes and pull requests.** Claude never runs `git commit`,
  `git tag`, `git push`, `gh pr create`, `gh pr merge`, or anything else that changes git history or the
  remote (enforced by deny rules in `.claude/settings.local.json`). Read-only git commands (status, diff,
  log), `git checkout`/`git switch`, `git pull` and `git add` are allowed. When a commit, tag or push is
  needed, Claude STOPS, prints the exact commands in one copy-pasteable block with a suggested commit
  message, and waits until the user replies "done" before continuing.
- **Branch flow:** `feature/*` branched from `dev` → PR into `dev` → PR `dev` → `staging` → PR `staging` →
  `main`. Never commit directly to `dev`, `staging` or `main`.
- **Quality gate:** every change comes with tests where it makes sense; `ruff check .` and `pytest` must pass
  before opening a PR.
- **Teaching:** after each task, briefly explain what was done and why; the team is learning MLOps.

## Layout

```
waste/      shared code used by training AND serving (labels, preprocessing)
ml/         data splits, validation, training, evaluation, promotion, rollback
backend/    FastAPI inference API (+ serves frontend/)
frontend/   static client (index.html, app.js, style.css)
tests/      pytest suite; tests/fixtures/ for sample images and test models
scripts/    ops tooling (smoke_test.py, stdlib only: used by CI, staging and deploy workflows)
data/       DVC pointer files only
docs/       project plan
```

## Commands

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .
pytest
```
