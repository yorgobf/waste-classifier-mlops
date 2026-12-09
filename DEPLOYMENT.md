# Deployment

How the waste classifier gets from a commit (or a new dataset version) to production, how to do each
step by hand, and what to do when something goes wrong.

**Production:** https://waste-classifier-mlops.onrender.com (Render web service, free tier).

```
                    ┌──────────── GitHub Actions ─────────────┐
 feature/* ─PR─▶ dev ─PR─▶ staging ─PR─▶ main                  │
               ci.yml    staging.yml    deploy.yml             │      train.yml / rollback.yml
                                            │ push image       │      (started by hand)
                                            ▼                  │             │ move alias
                                    GHCR  ghcr.io/…:<sha>      │             ▼
                                            │ deploy hook      │    DagsHub MLflow registry
                                            ▼                  │    models:/<name>@champion
                                    Render (container) ◀───────┴── loads the champion at startup
                                                                            ▲
                                    Azure Blob (DVC) ── data-v* ──▶ train.yml
```

The image contains **code only**. The model is downloaded from the registry when the app starts
(`models:/$MODEL_NAME@champion`), and data never leaves training. So there are two independent ways
production changes:

| What changes | How it reaches production | Workflow |
|---|---|---|
| Code | new image, built from the commit, tagged with its SHA | `deploy.yml` (push to `main`) |
| Model | the `champion` alias moves; Render restarts the same image | `train.yml` (promotion) or `rollback.yml` |

## Environments and triggers

| Workflow | Trigger | Environment | What it does |
|---|---|---|---|
| `ci.yml` | PR into `dev`, `staging` or `main` | GitHub runner | `lint` (ruff), `test` (pytest, no secrets), `docker` (build the image, run it with a tiny test model, smoke-test it). Required checks. |
| `staging.yml` | push to `staging` | GitHub runner | Build the image tagged with the commit SHA, run it against the **real** DagsHub registry, wait until it serves the current champion, smoke-test it. |
| `deploy.yml` | push to `main` (or by hand) | Render (production) | Push `ghcr.io/<owner>/<repo>:<sha>` and `:latest` to GHCR, call the Render deploy hook with that exact SHA tag, wait until `/health` reports the new commit and `/ready` the champion's version, smoke-test live. |
| `train.yml` | by hand, input `dataset_version` | GitHub runner + Render | Continuous training (below). If a model is promoted for the production name: restart Render and verify the new version live. |
| `rollback.yml` | by hand, input `version` | GitHub runner + Render | Rollback (below): only to an `approved` version, then restart Render and verify. |

`deploy.yml`, `train.yml`'s redeploy and `rollback.yml`'s redeploy share the concurrency group
`production`, so a code deploy and a model change never overlap. `train.yml` and `rollback.yml` share
`training`, so two runs never move the alias at the same time.

`scripts/smoke_test.py` (stdlib only) is the same check everywhere: `/health`, `/ready`, `/model-info`,
and a real `/predict` with a generated image. `--expect-sha`, `--expect-model` and `--expect-version`
make it **wait** until the new code / model is actually being served, so a green run means "verified
live", not just "deploy requested". The model is identified by name **and** version: when production
switched from `waste-classifier-dev` to `waste-classifier`, the old instance's "version 1" would
otherwise have passed for the new "version 1".

### GitHub configuration

Settings → Secrets and variables → Actions (repository level):

| Name | Kind | Used by |
|---|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | secret | staging, deploy, train, rollback |
| `AZURE_STORAGE_CONNECTION_STRING` | secret | train (`dvc pull`) |
| `RENDER_DEPLOY_HOOK` | secret | deploy, train, rollback (if empty, the Render steps are skipped with a notice) |
| `PROD_URL` | secret | deploy, train, rollback (smoke test target) |
| `MODEL_NAME` | variable | the registered model production serves (default `waste-classifier`) |

Images are pushed with the built-in `GITHUB_TOKEN` (`packages: write`); no extra secret is needed.

### Render configuration

- **Service type:** Web Service from an **existing image**, `ghcr.io/<owner>/<repo>:latest`. The deploy
  hook's `imgURL` parameter (used to pick the SHA tag) only works for image-backed services; a service
  built from the Git repo rejects it with HTTP 400.
- **Health check path:** `/ready` (not `/health`), so Render only sends traffic to an instance whose model
  is loaded.
- **Environment:** `MODEL_NAME`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
  `MLFLOW_TRACKING_PASSWORD`. Optional: `MODEL_ALIAS` (default `champion`), `LOG_LEVEL`,
  `MAX_UPLOAD_MB`. Render sets `PORT` itself. `GIT_SHA` comes from the image.

## Configuration (environment variables)

All configuration is read from the environment ([.env.example](.env.example) lists every variable).
Locally, `.env` is loaded with python-dotenv or `docker --env-file`; in GitHub Actions the values come
from secrets and variables; on Render from the service's environment. Nothing is hardcoded, and the
image contains no secrets.

| Variable | Read by | Meaning |
|---|---|---|
| `MODEL_NAME`, `MODEL_ALIAS` | backend, train, rollback | serve `models:/MODEL_NAME@MODEL_ALIAS` (default `waste-classifier@champion`) |
| `MODEL_URI` | backend | load this model instead of the alias (CI and tests only; empty in staging/production) |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | backend, ml | DagsHub MLflow server and credentials |
| `MLFLOW_EXPERIMENT_NAME` | ml | experiment training runs are logged to |
| `AZURE_STORAGE_CONNECTION_STRING` | dvc | access to the Azure Blob remote |
| `QUALITY_FLOOR`, `MIN_IMPROVEMENT`, `RETRAIN_DROP_THRESHOLD` | ml.ct | promotion gates / retraining rule (defaults 0.80 / 0.02 / 0.05) |
| `MIN_IMAGES_PER_CLASS` | ml.validate_data | data contract |
| `RAW_DATA_DIR` | ml.make_splits | raw RealWaste download (local only) |
| `GIT_SHA` | backend | commit the image was built from, shown by `/health` (set by the Dockerfile) |
| `PORT`, `MAX_UPLOAD_MB`, `LOG_LEVEL` | backend | server settings |

## Reproducing a deployment by hand

Everything a workflow does can be done from a terminal. From the repository root, with `.env` filled in:

**1. Run exactly what staging runs** (the image against the real registry):

```bash
sha=$(git rev-parse HEAD)
docker build --build-arg GIT_SHA=$sha -t waste-classifier:$sha .
docker run --rm --env-file .env waste-classifier:$sha python -m backend.model_loader   # which version is the champion?
docker run -d --name app --env-file .env -p 8000:8000 waste-classifier:$sha
python scripts/smoke_test.py http://localhost:8000 --expect-sha $sha --expect-version <champion version>
docker rm -f app
```

**2. Deploy that image to production** (what `deploy.yml` does). Needs a GitHub token with
`write:packages` and the Render deploy hook URL (Render → service → Settings → Deploy Hook):

```bash
image=ghcr.io/<owner>/<repo>
echo "$GHCR_TOKEN" | docker login ghcr.io -u <github-user> --password-stdin
docker tag waste-classifier:$sha $image:$sha && docker tag waste-classifier:$sha $image:latest
docker push $image:$sha && docker push $image:latest
encoded=$(python -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$image:$sha")
curl -X POST "$RENDER_DEPLOY_HOOK&imgURL=$encoded"
python scripts/smoke_test.py "$PROD_URL" --expect-sha $sha --expect-model waste-classifier \
    --expect-version <champion version> --timeout 900
```

To redeploy an **older** commit, repeat step 2's hook call with that commit's SHA tag (every image stays
in GHCR), or run the Deploy workflow by hand on that commit.

**3. Check what production runs:**

```bash
curl $PROD_URL/health       # {"status":"ok","git_sha":"<commit>"}
curl $PROD_URL/model-info   # name, alias, version, run_id of the served model
```

## Continuous training and promotion

`train.yml` (Actions → Train → Run workflow) with a dataset version (`data-v1`, `data-v2`,
`data-v2-bad`, `data-broken`, which are git tags of `data/realwaste.dvc`):

1. `git checkout <tag> -- data/realwaste.dvc`, then `dvc pull` from Azure Blob.
2. **Validate** (`ml.validate_data`): the data contract (only the 9 known classes, at least
   `MIN_IMAGES_PER_CLASS` per class in train and in eval, every file a readable image, `manifest.csv`
   matches the files and their hashes, no image in both train and eval). A broken dataset **stops
   here**: red run, nothing trained, production untouched.
3. **Re-score the champion** on this dataset's eval split, so both models are compared on the same images.
4. **Retraining rule** (`ml/config.py`): retrain if there is no champion, the dataset version changed, or
   the champion re-scores more than 0.05 below its logged macro-F1. Otherwise: *skipped* (green).
5. **Train a candidate** with `ml.train` (logged to MLflow with git SHA, dataset version, DVC hash,
   parameters, metrics, the model and its artifacts).
6. **Promotion rule** (`ml/promotion.py`): eval macro-F1 ≥ 0.80 (quality floor) **and** at least +0.02
   over the champion.
   - **promoted:** register the version, tag it `approved=true` (plus `dataset_version`, `eval_macro_f1`,
     `promoted_at`, `promotion_reason`), move `champion` to it, restart Render, wait until production
     serves that version and smoke-test it.
   - **rejected:** the candidate is not registered, the champion stays, the reason is in the run
     summary and on the candidate run's `ct_*` tags. A rejection is a correct outcome, so the run is green.

The `model_name` input trains into another registered name (e.g. `waste-classifier-ct-test`) without
touching production; the Render restart only happens for the production name.

Reproduce by hand (same commands as the workflow):

```bash
git checkout data-v2 -- data/realwaste.dvc && dvc pull data/realwaste.dvc
python -m ml.validate_data data/realwaste
python -m ml.ct --data-dir data/realwaste --model-name waste-classifier --output ct.json \
    -- --epochs 8 --unfreeze-blocks 2 --lr 3e-4
```

## Rollback

`rollback.yml` (Actions → Rollback → Run workflow), input `version` (and an optional `reason`):

1. `ml.rollback` **refuses** unless that version is tagged `approved=true`, i.e. it once passed the
   promotion gates. A refused rollback (unknown, unapproved or non-numeric version) ends red and
   changes nothing.
2. Moves `champion` to the version and records `rolled_back_at`, `rolled_back_from`,
   `rollback_reason` and the GitHub run link on that version in the registry.
3. Restarts Render (same image, no rebuild) and waits until production serves the version, then
   smoke-tests it.

The same workflow rolls **forward** again. No retraining and no new image are needed, so a rollback
takes about a minute plus the Render restart.

By hand:

```bash
python -m ml.rollback --model-name waste-classifier --version 1 --reason "v2 misclassifies glass"
curl -X POST "$RENDER_DEPLOY_HOOK"
python scripts/smoke_test.py "$PROD_URL" --expect-model waste-classifier --expect-version 1 --timeout 900
```

To roll back **code** instead of the model, redeploy an older image tag (see "Reproducing a deployment
by hand") or revert the commit and let it flow through `dev` → `staging` → `main`.

## Troubleshooting: the app does not become ready after a model change

**Symptom:** after a promotion or rollback, the workflow's smoke test keeps printing "waiting" and
times out; Render shows the deploy as in progress and then failed/cancelled.

**What protects users meanwhile:** Render's health check path is `/ready`, which returns 503 until the
model has loaded (and stays 503 with `{"status":"error"}` if loading failed). Render only moves traffic
to a new instance once its health check passes, and cancels a deploy that does not become healthy
within 15 minutes, leaving the previous instance serving
([Render docs: zero-downtime deploys](https://render.com/docs/deploys),
[health checks](https://render.com/docs/health-checks)). So a model that fails to load does not replace
a working one during a deploy.

**But the registry is now ahead of production.** The alias points at the new version while the old
instance still serves the old one, and the next start will load the alias again. On the free tier the
service sleeps after 15 minutes without traffic and starts a fresh instance on the next request,
so the broken version would then be loaded with no old instance to fall back on. Fix it promptly:

1. **Look at the logs** (Render → service → Logs). Each log line is JSON. On startup the app logs
   `starting; loading model`, then either `model loaded` (with `model_version`) or
   `model loading failed` with the traceback. Typical causes:
   - `401` / `403` from DagsHub: wrong or expired `MLFLOW_TRACKING_*` values in Render's environment.
   - `RESOURCE_DOES_NOT_EXIST`: `MODEL_NAME` or `MODEL_ALIAS` in Render doesn't match the registry.
   - `model outputs shape ..., expected (1, 9)`: the registered model doesn't output the 9 classes.
   - `ModuleNotFoundError`: the model needs a package missing from `requirements-serve.txt`.
   - The instance restarts with no Python error: out of memory (free tier: 512 MB). Check Render →
     Metrics.
2. **Roll back to the last good version:** Actions → Rollback → `version` = the previous champion (the
   failed run's summary and the registry's `rolled_back_from` / `ct_champion_version` tags show which).
   The workflow waits until production serves it.
3. **Confirm:** `curl $PROD_URL/ready` → `{"status":"ready","model_version":"<good version>"}`.
4. Fix the cause (credentials, environment, requirements), then promote again through `train.yml`.

If production stops being ready **without** a model change, check the same logs: Render restarts an
instance whose health check fails for 60 seconds, so a crash loop shows up there as repeated
`starting; loading model` lines.

## The twelve factors

| Factor | How this project applies it |
|---|---|
| I. Codebase | One Git repo, many deploys (CI runner, staging runner, Render), branch flow `feature/*` → `dev` → `staging` → `main`. |
| II. Dependencies | Pinned in `requirements-serve.txt` / `requirements-train.txt` / `requirements-dev.txt`, installed into an isolated venv (locally and in the image). |
| III. Config | Only environment variables ([.env.example](.env.example)); secrets in GitHub secrets / Render env, never in Git or the image. |
| IV. Backing services | The MLflow registry (DagsHub) and the DVC remote (Azure Blob) are attached by URL and credentials; switching them is a config change. |
| V. Build, release, run | Build = image `ghcr.io/…:<sha>`; release = that image + Render's env + the alias's model version; run = the container. Each release is identified by `git_sha` and `model_version`. |
| VI. Processes | The app is stateless: no uploads or sessions are stored, the model is read-only and re-downloaded at startup. |
| VII. Port binding | The app serves HTTP itself (uvicorn) on `$PORT`. |
| VIII. Concurrency | Scale by running more identical containers; nothing in the app assumes a single instance. |
| IX. Disposability | Starts without the model and loads it in the background (`/ready` tells when it's done); any instance can be killed and replaced. |
| X. Dev/prod parity | The same image runs in CI, staging and production; the same preprocessing module serves training and inference. |
| XI. Logs | One JSON line per request/event to stdout; Render collects them. |
| XII. Admin processes | One-off tasks are scripts run from the same codebase: `ml.ct`, `ml.rollback`, `ml.registry`, `scripts/smoke_test.py`. |
