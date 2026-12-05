# Waste Classifier: MLOps Final Project Plan

**Project:** A web app that classifies a photo of waste into one of 9 material types and says which bin it goes in.
**Stack:** PyTorch (MobileNetV3 transfer learning) · FastAPI · Docker · GitHub Actions · MLflow (DagsHub) · DVC (Azure Blob) · Render
**Dataset:** [RealWaste, UCI ML Repository](https://archive.ics.uci.edu/dataset/908/realwaste): 4,752 images, 9 classes, CC BY 4.0

The plan has three tracks that run side by side (**ML**, **App** and **DevOps**) and meet at a few points.

> **Approach:** build one thin version of the whole system end to end early, even with a dummy model, then improve each part. Don't leave deployment and CI for the last week.

---

## How the pieces fit together (MLOps in one paragraph)

- **DVC** versions the data: Git stores small pointer files, and Azure stores the images.
- **MLflow tracking** records every training run: code version, data version, parameters, metrics and the model.
- **MLflow registry** gives models version numbers. The `champion` alias points to the version approved for production.
- **The app** always loads whatever `champion` points to, never a fixed file.
- **GitHub Actions** automates the rest:
  - **CI/CD** tests and deploys code changes.
  - **CT** (continuous training) handles new data: it validates, retrains, compares, and promotes only if the new model is better.
- **Rollback** is just moving the alias back to an older version.

---

## Phase 0: Setup (all three, first 2 days)

1. **Create the GitHub repo** with `main`, `staging` and `dev`. Turn on branch protection now: no direct pushes and at least 1 review. The required CI checks get added in Phase 5.
2. **Create the accounts now**, because quotas and billing can block you later:
   - **DagsHub:** create the repo and copy the MLflow tracking URI and token.
   - **Azure:** a storage account and a blob container for DVC. Check whether you have student credits.
   - **Render:** an account.
   - **GHCR** (GitHub's image registry): no setup needed.
3. **Put all secrets in GitHub → Settings → Secrets:**
   - `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`
   - `AZURE_STORAGE_CONNECTION_STRING`
   - `RENDER_DEPLOY_HOOK`, `PROD_URL`
4. **Create the repo skeleton** in the first PR to `dev`:

```
waste/          shared code: labels.py, preprocessing.py   ← used by BOTH training and serving
ml/             make_splits.py, validate_data.py, train.py, evaluate.py, promotion.py, rollback.py
app/            main.py, model_loader.py, static/index.html
tests/          fixtures/ (sample images), test_*.py
data/           DVC pointer files only
requirements-serve.txt  requirements-train.txt  requirements-dev.txt
Dockerfile  .dockerignore  README.md  DEPLOYMENT.md
```

> The shared `waste/preprocessing.py` matters. If training and serving resize or normalize images differently, the live model silently performs worse. This problem is called **training/serving skew**.

**Done when:** each person has opened and merged one `feature/*` → `dev` PR.

---

## Phase 1: Data and DVC (ML track)

1. **Download RealWaste from UCI.** Record the URL, download date and license (CC BY 4.0) right away.
2. **Write `ml/make_splits.py`.** It uses a fixed seed and stratified sampling (each split keeps the class proportions):
   - Split off the **held-out evaluation set (15%) first**. It never changes in any version.
   - **v1** = 60% of the remaining images. **v2** = all of them.
   - **v2-bad** = v2 with about 30% of the training labels shuffled, for the "champion kept" demo.
   - **broken** = v2 plus a corrupt file and an unknown label folder, for the validation-failure demo.
   - Write a `manifest.csv` with `path, label, sha256, split`.
   - Optionally resize images to 256px to keep storage small. Document this as preprocessing.
3. **Write `ml/validate_data.py`**, which checks the data contract:
   - every image decodes
   - every label is one of the 9 classes
   - each class has at least a minimum number of images
   - no hash appears in both training and evaluation

   It exits with an error code on failure, so the workflow stops.
4. **Set up DVC with Azure:**

```bash
dvc init
dvc remote add -d azure azure://<container>/dvcstore
dvc remote modify --local azure connection_string "<...>"   # --local = not committed
dvc add data/realwaste
git add data/realwaste.dvc .gitignore && git commit -m "data v1"
dvc push && git tag data-v1
```

   Then replace the folder contents with v2, run `dvc add` again, commit, `dvc push`, and tag `data-v2`. Do the same for `data-v2-bad` and `data-broken`.

   **How it works:** Git stores a small `.dvc` file holding a hash, and Azure stores the images. Checking out a tag and running `dvc pull` gives you exactly that version of the data.

5. **Write `ml/README_data.md`:** source, license, snapshot date, what changed between v1 and v2, the split design, and the Git tag plus DVC hash for each version.

**Done when:** a teammate on a fresh clone runs `git checkout data-v1 && dvc pull` and gets the v1 images.

---

## Phase 2: Training in PyTorch with MLflow (ML track, starts once v1 exists)

1. **Set up the dataset and transforms.** Training uses augmentation (`RandomResizedCrop`, flip, `ColorJitter`). Evaluation uses only `Resize` → `CenterCrop` → `Normalize`, imported from `waste/preprocessing.py`. Keeping these separate is a requirement in the brief.
2. **Pick the model:** `torchvision.models.mobilenet_v3_large` (or `efficientnet_b0`) with pretrained weights.
   - Freeze the backbone and replace the classifier with a 9-class layer.
   - Train only the head for a few epochs. That's practical on a CPU GitHub runner.
   - Hold out about 10% of the *training* images for validation and early stopping. **Never use the held-out evaluation set for this.**
3. **Time a training run on CPU early.** If it takes more than about 15 minutes, cut epochs or image size. A faster option is to compute the backbone features once per dataset version and train only the head on them.
4. **Write `ml/evaluate.py`.** It loads any model, scores it on the held-out set, and returns macro-F1, accuracy, per-class F1 and a confusion matrix.
5. **Log everything to MLflow in `train.py`:**
   - **Tags:** `git_sha`, `dataset_version`, `dvc_md5` (read it from the `.dvc` file)
   - **Params:** learning rate, epochs, backbone, image size, seed
   - **Metrics:** macro-F1, accuracy, per-class F1
   - **Artifacts:** confusion matrix PNG, classification report, `labels.json`
   - **Model:** `mlflow.pytorch.log_model(model, "model", signature=...)`
6. **Make at least 2 runs:** the v1 baseline (head only), and a tuned candidate (for example the last block unfrozen or a different learning rate).
7. **Set the gates now, before any comparison:**
   - Primary metric: **macro-F1, where higher is better.**
   - Quality floor: set it a little below what the baseline achieves.
   - Minimum improvement: **+0.02** macro-F1 over the champion.

   Write these in `ml/README_experiments.md` along with why macro-F1 matters for the app: the classes are uneven, and accuracy would hide weak classes.
8. **Register a model by hand** as `waste-classifier` and set its `champion` alias. This unblocks the App track. Before the final demo, reset the registry or use a fresh model name so CT does the real initial release.

**Done when:** DagsHub shows 2 runs with all the logged fields, and `models:/waste-classifier@champion` exists.

---

## Phase 3: Inference service (App track, in parallel with Phases 1–2)

1. **Load the model at startup** in `app/model_loader.py`, inside FastAPI's `lifespan` (code that runs once when the server starts):

```python
client = MlflowClient()
mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)   # alias → concrete version
model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{mv.version}")
model.eval(); state.version = mv.version; state.ready = True
```

   Add a `MODEL_URI` environment variable that overrides this, so tests and CI can load a local test model.

2. **Add the endpoints:**
   - `POST /predict` takes an image upload and returns `{label, confidence, top3, bin, model_version}`.
   - `GET /model-info` returns the model name, alias, version and run ID.
   - `GET /ready` returns 503 until the model is loaded, then 200.
   - `GET /health` checks the process is alive.
3. **Handle input safely:** open the image with PIL and `.convert("RGB")`, enforce a size limit, reject files that aren't images, and run the shared eval transforms with `torch.no_grad()`.
4. **Build the frontend** as `static/index.html`: an upload or camera input, the predicted class, a confidence bar, the top 3, the bin (recycling / compost / landfill), and "Model vN" in the footer.
5. **Read all config from environment variables:**
   - MLflow: `MLFLOW_TRACKING_URI`, credentials, `MODEL_NAME`, `MODEL_ALIAS`
   - Server: `PORT`, `MAX_UPLOAD_MB`, `LOG_LEVEL`

   Nothing should be hardcoded (this is one of the twelve factors).
6. **Write JSON logs to stdout:** one line per request with request ID, latency, predicted class, confidence and model version.
7. **Write the tests (`pytest`).** Fixtures create a **local file-based MLflow registry in a temp folder** with a tiny random-weight model, so CI never touches DagsHub.
   - `test_predict.py`: JPG, PNG, grayscale and transparent PNG all return 9 probabilities that add up to 1, plus correct fields and the model version.
   - `test_bad_input.py`: a text file, an empty file, a corrupt JPEG and an oversized file all return 4xx with a clear message.
   - `test_model_loading.py`: register v1 as champion and v2 as a newer candidate. The app must load v1, and `/ready` must be 503 before loading finishes.
   - `test_promotion.py` (with the ML track): the candidate passes, fails the floor, fails the improvement gate, or ties.

**Done when:** `uvicorn app.main:app` runs locally against DagsHub, shows the champion version, and `pytest` passes.

---

## Phase 4: Docker (DevOps track)

1. **Write the Dockerfile:**
   - multi-stage build on `python:3.11-slim`
   - install **CPU-only PyTorch**:
     ```
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     ```
     This is far smaller than the default CUDA build.
   - install only `requirements-serve.txt`
   - run as a non-root user and listen on `${PORT}`
   - add a `HEALTHCHECK` on `/health`
   - **don't put a model in the image**; it's downloaded from MLflow at startup
2. **Write `.dockerignore`:** `data/`, `.dvc/cache`, `ml/`, `tests/`, notebooks, `.env`, `.git`, `mlruns/`.
3. **Test locally:** `docker build`, then `docker run --env-file .env -p 8000:8000`, then upload an image. Note the image size for the slides.

**Done when:** the container serves predictions locally and contains no data or secrets.

---

## Phase 5: CI (DevOps track)

Create `.github/workflows/ci.yml`, triggered on pull requests to `dev`, `staging` and `main`:

1. `ruff check`, which is the linting step.
2. `pytest`.
3. `docker build`.
4. Start the container with the **test model** (mount the fixture model and set `MODEL_URI`). Wait for `/ready`, POST a sample image to `/predict`, and check the JSON.
5. Then set these jobs as **required checks** in branch protection, so a red PR can't merge.

**Done when:** a PR with a failing test is blocked from merging.

---

## Phase 6: Staging and production deploys (DevOps track)

> **Deploy an early version to Render in week 1**, even with the Phase-2 manual champion. Finding hosting problems early is the point of building end to end first.

1. **`staging.yml`** (push to `staging`): build the image tagged `:<commit-sha>`, run it in Actions against the real registry, and smoke-test `/ready`, `/model-info` and `/predict`.
2. **`deploy.yml`** (push to `main`):
   1. Build and push `ghcr.io/<org>/<repo>:<sha>`.
   2. Call the Render deploy hook so it pulls that image.
   3. Poll `PROD_URL/ready` until it returns 200, with a timeout.
   4. Make a real `/predict` call and check that `model_version` equals the version the champion alias points to in the registry.
3. **Configure the Render service:** environment variables come from Render's dashboard, and the health-check path is `/ready`.

   **Watch memory.** Render's free tier has little RAM, and PyTorch with a MobileNet is close to the limit. Check memory usage on the first deploy. If it crashes, move to a paid instance or Azure Container Apps.
4. **Write `DEPLOYMENT.md`:** which branch triggers which job, how to reproduce a deployment by hand, and the twelve factors (one short paragraph each, including the ones that only partly apply).
5. **Write the README:** the branch flow (`feature/*` → `dev` → `staging` → `main`) and every workflow trigger.

**Done when:** merging to `main` updates the live URL with no manual steps, and the smoke test passes.

---

## Phase 7: Continuous-training workflow (all three; this is the core of the project)

Put the promotion logic in **`ml/promotion.py` as a plain function**, `should_promote(champion_f1, candidate_f1, floor, min_gain) -> (bool, reason)`. Plain functions are easy to unit-test.

Create **`train.yml`**, triggered by `workflow_dispatch` with an input `dataset_version` (a choice of `data-v1`, `data-v2`, `data-v2-bad` or `data-broken`). Add a `concurrency` group so two training runs can't overlap.

1. **Fetch:** check out the repo, run `git checkout <tag> -- data/realwaste.dvc`, then `dvc pull`. Cache pip and torchvision weights between runs.
2. **Validate:** run `validate_data.py`. If it fails, the job stops and nothing in production changes.
3. **Score the champion:** look up `@champion`. If there's none, this is the **first release**: train a baseline, check the floor, and promote. Otherwise, score the champion on the held-out set.
4. **Apply the retraining rule:** retrain if this dataset version is newer than the one the champion was trained on, or if the champion's macro-F1 dropped by more than a set threshold.
5. **Train the candidate** on the selected training split, then score it on **the same** held-out images.
6. **Decide:**
   - **Pass:** register the new version, tag it `approved=true`, and move `champion` to it. Log the decision and reason to the MLflow run.
   - **Fail:** register it without the approved tag (or don't register it), keep the champion, log the reason, and **end the workflow successfully**. A rejected model is the system working correctly, not an error.
7. **Refresh and verify:** call the Render deploy hook (the restarted app re-resolves the alias). Wait for `/ready`, then check that `/model-info` shows the new version and that a live `/predict` works.
8. Write a GitHub **step summary** with the champion and candidate scores, the decision and the version. It makes a good screenshot for the slides.

**Done when:** all four dataset choices behave as expected.

---

## Phase 8: Rollback

1. **`rollback.yml`** (`workflow_dispatch`, input `version`):
   1. Check that the version is tagged `approved`.
   2. Move `champion` to it.
   3. Redeploy.
   4. Verify `/model-info` and make a live prediction.
2. **Document "the app doesn't become ready after a model change"** in `DEPLOYMENT.md`. With a health check set, Render should keep the old instance serving when the new one fails, but confirm that in Render's docs. Then run rollback to the last good version and check the logs.

---

## Phase 9: Final demo runs, docs and presentation (all)

1. **Reset the registry** (or switch to a fresh model name), then run in order:
   1. `data-v1`: initial release, champion becomes v1.
   2. `data-v2`: retrains and gets promoted, so production shows v2.
   3. `data-v2-bad`: the champion is kept, with the reason logged.
   4. `data-broken`: the run stops at validation.
   5. Rollback to v1, then roll forward to v2.

   Take screenshots and screen-record everything in case the live demo fails.
2. **Check that the production URL serves an approved model and shows its version**, then add sample images to the repo for the grader.
3. **Build the slides** around the instructor's 8 criteria:

| Criterion | What to show |
|---|---|
| 1. What the app does | Photo → material class → which bin |
| 2. App running | Live upload on the production URL, version in the footer |
| 3. The model | MobileNetV3 transfer learning, RealWaste (9 classes, CC BY 4.0), macro-F1, confusion matrix |
| 4. Infrastructure | Diagram: browser → FastAPI container on Render → MLflow/DagsHub registry; DVC → Azure Blob; GitHub Actions in the middle |
| 5. Deployment workflows and tests | PR checks, staging, main deploy plus smoke test; the 4 test files and their edge cases |
| 6. Training and model deployment | The `train.yml` input → validate → compare → promote → redeploy, plus rollback |
| 7. Dockerfile | Slim base, CPU-only torch, non-root, no model or data inside, image size |
| 8. Logging and monitoring | JSON logs in Render, MLflow run history, optional `/metrics` |

---

## Who does what

| | ML (Person A) | App (Person B) | DevOps (Person C) |
|---|---|---|---|
| Phase 0 | Azure + DVC init | DagsHub | Repo, branches, protection, Render |
| Phases 1–4 | Data, splits, validation, training, MLflow | FastAPI, frontend, tests, logging | Dockerfile, CI, early deploy |
| Phases 5–6 | `promotion.py` + its tests | Test fixtures for CI | Staging and production workflows, DEPLOYMENT.md |
| Phases 7–8 | **All three together** | | |
| Phase 9 | Model slides | App demo | Infrastructure and workflow slides |

**Every step is a `feature/*` PR into `dev`, reviewed by another teammate.** Contributions are graded from the PR history.

---

## Checklist of required deliverables

- [ ] Working HTTPS production URL + sample input images
- [ ] App loads `@champion`, shows its version (`/model-info`), `/ready` only after the model is loaded
- [ ] At least 3 automated test files with several edge cases each, plus promotion-rule tests
- [ ] Branch flow `feature/*` → `dev` → `staging` → `main` with protected branches and required checks
- [ ] Slim `Dockerfile` + `.dockerignore` (no data, no secrets, no baked model)
- [ ] `ci.yml`, `staging.yml`, `deploy.yml`, `train.yml`, `rollback.yml`
- [ ] Images tagged by commit SHA; secrets supplied at runtime
- [ ] DVC with Azure remote; at least 2 dataset versions (v1, v2), plus v2-bad and broken for the demos
- [ ] At least 2 MLflow runs with Git SHA, dataset version, DVC hash, params, metrics, model, artifacts
- [ ] `README.md`, `DEPLOYMENT.md` (twelve factors, triggers, reproduce a deployment), `ml/README_data.md`, `ml/README_experiments.md`
- [ ] Demos: initial release, v2 promotion, champion kept, rollback