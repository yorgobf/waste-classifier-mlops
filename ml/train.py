"""Train the MobileNetV3 waste classifier on one dataset version and log one MLflow run.

    python -m ml.train --run-name baseline
    python -m ml.train --run-name tuned --unfreeze-blocks 2 --lr 3e-4 \
        --register-as waste-classifier-dev

MLflow settings come from the environment (.env is loaded): MLFLOW_TRACKING_URI,
MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD and MLFLOW_EXPERIMENT_NAME
(default "waste-classifier").

Model selection: the epoch with the best validation macro-F1 (validation = 10% of the TRAIN split)
is kept, with early stopping after --patience epochs without improvement. That model is scored
ONCE on the held-out eval split; the eval split never influences training or model selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from torch import nn

from ml.data import DEFAULT_VAL_FRACTION, build_loaders
from ml.evaluate import evaluate, save_confusion_matrix, scalar_metrics
from ml.make_splits import sha256_file
from ml.model import BACKBONE, build_model, count_trainable, set_train_mode
from waste.labels import CLASSES
from waste.preprocessing import CROP, RESIZE

DEFAULT_EXPERIMENT = "waste-classifier"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_info() -> dict[str, str]:
    """Commit SHA and whether CODE has uncommitted changes. *.dvc pointer files are excluded:
    the data version is recorded separately (dataset_version / dvc_md5 tags)."""

    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    try:
        sha = run("git", "rev-parse", "HEAD")
        dirty = bool(run("git", "status", "--porcelain", "--", ".", ":(exclude)*.dvc"))
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": "unknown", "git_dirty": "unknown"}
    return {"git_sha": sha, "git_dirty": str(dirty).lower()}


def data_info(data_dir: Path) -> dict[str, str]:
    """Dataset version (VERSION file), DVC md5 and file count (data/<name>.dvc), manifest hash."""
    data_dir = Path(data_dir)
    info = {"dataset_version": "unknown", "dvc_md5": "unknown", "data_nfiles": "unknown"}
    if (data_dir / "VERSION").is_file():
        info["dataset_version"] = (data_dir / "VERSION").read_text().strip()
    dvc_file = data_dir.parent / f"{data_dir.name}.dvc"
    if dvc_file.is_file():
        out = yaml.safe_load(dvc_file.read_text())["outs"][0]
        info["dvc_md5"] = str(out.get("md5", "unknown"))
        info["data_nfiles"] = str(out.get("nfiles", "unknown"))
    if (data_dir / "manifest.csv").is_file():
        info["manifest_sha256"] = sha256_file(data_dir / "manifest.csv")
    return info


def tracking_location() -> str:
    """Where runs go, without credentials. If MLFLOW_TRACKING_URI is unset, MLflow silently
    writes to a local ./mlruns folder; printing this makes that visible at the start of a run."""
    from urllib.parse import urlparse

    import mlflow

    uri = mlflow.get_tracking_uri()
    parsed = urlparse(uri)
    if parsed.scheme in ("http", "https"):
        return f"{parsed.scheme}://{parsed.hostname}{parsed.path}"
    return f"LOCAL {uri} (MLFLOW_TRACKING_URI is not set to a server)"


def pip_requirements() -> list[str]:
    """Minimal requirements for the logged model ("+cpu" local suffixes dropped)."""
    return [
        f"torch=={torch.__version__.split('+')[0]}",
        f"torchvision=={torchvision.__version__.split('+')[0]}",
    ]


def train_one_epoch(model, loader, optimizer, loss_fn) -> float:
    set_train_mode(model)
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the waste classifier and log an MLflow run.")
    p.add_argument("--data-dir", type=Path, default=Path("data/realwaste"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--unfreeze-blocks", type=int, default=0)
    p.add_argument("--patience", type=int, default=3, help="early stopping on val macro-F1")
    p.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--run-name")
    p.add_argument("--register-as", help="register the logged model under this name")
    p.add_argument(
        "--weights",
        choices=["DEFAULT", "none"],
        default="DEFAULT",
        help="'none' = random init (tests only)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    from dotenv import load_dotenv

    load_dotenv()
    import mlflow
    import mlflow.pytorch
    from mlflow.models import infer_signature

    args = parse_args(argv)
    set_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT
    print(f"MLflow tracking: {tracking_location()}  experiment: {experiment}", flush=True)
    mlflow.set_experiment(experiment)

    loaders = build_loaders(
        args.data_dir, args.batch_size, args.val_fraction, args.seed, args.num_workers
    )
    model = build_model(None if args.weights == "none" else "DEFAULT", args.unfreeze_blocks)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags({**git_info(), **data_info(args.data_dir)})
        mlflow.log_params(
            {
                "lr": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "unfreeze_blocks": args.unfreeze_blocks,
                "patience": args.patience,
                "seed": args.seed,
                "backbone": BACKBONE,
                "weights": args.weights,
                "resize": RESIZE,
                "crop": CROP,
                "val_fraction": args.val_fraction,
                "n_train": len(loaders["train"].dataset),
                "n_val": len(loaders["val"].dataset),
                "n_eval": len(loaders["eval"].dataset),
                "trainable_params": count_trainable(model),
            }
        )

        start = time.perf_counter()
        best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn)
            val = evaluate(model, loaders["val"])
            seconds = time.perf_counter() - t0
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_macro_f1": val["macro_f1"],
                    "val_accuracy": val["accuracy"],
                    "epoch_seconds": seconds,
                },
                step=epoch,
            )
            print(
                f"epoch {epoch}/{args.epochs}  train_loss {train_loss:.4f}  "
                f"val_loss {val['loss']:.4f}  val_macro_f1 {val['macro_f1']:.4f}  {seconds:.0f}s",
                flush=True,
            )
            if val["macro_f1"] > best_f1:
                best_f1, best_state, best_epoch, stale = (
                    val["macro_f1"],
                    copy.deepcopy(model.state_dict()),
                    epoch,
                    0,
                )
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"early stopping: no val improvement for {args.patience} epochs")
                    break
        train_seconds = time.perf_counter() - start

        model.load_state_dict(best_state)
        model.eval()
        result = evaluate(model, loaders["eval"])  # the ONLY use of the eval split
        mlflow.log_metrics({f"eval_{k}": v for k, v in scalar_metrics(result).items()})
        mlflow.log_metrics(
            {"train_seconds": train_seconds, "best_epoch": best_epoch, "best_val_macro_f1": best_f1}
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            save_confusion_matrix(result["confusion_matrix"], tmp / "confusion_matrix.png")
            (tmp / "classification_report.txt").write_text(result["classification_report"])
            (tmp / "labels.json").write_text(json.dumps(list(CLASSES), indent=2))
            for name in ("confusion_matrix.png", "classification_report.txt", "labels.json"):
                mlflow.log_artifact(str(tmp / name))

        example = torch.zeros(1, 3, CROP, CROP).numpy()
        with torch.no_grad():
            signature = infer_signature(example, model(torch.from_numpy(example)).numpy())
        mlflow.pytorch.log_model(
            model,
            "model",
            signature=signature,
            input_example=example,
            pip_requirements=pip_requirements(),
        )

        version = None
        if args.register_as:
            mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", args.register_as)
            version = str(mv.version)
            print(f"registered {args.register_as} version {version}")

    summary = {
        "run_id": run.info.run_id,
        "eval_macro_f1": result["macro_f1"],
        "eval_accuracy": result["accuracy"],
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "registered_version": version,
    }
    print(
        f"\nrun {summary['run_id']}  eval macro-F1 {summary['eval_macro_f1']:.4f}  "
        f"accuracy {summary['eval_accuracy']:.4f}  best epoch {best_epoch}  "
        f"time {train_seconds / 60:.1f} min"
    )
    return summary


if __name__ == "__main__":
    main()
    sys.exit(0)
