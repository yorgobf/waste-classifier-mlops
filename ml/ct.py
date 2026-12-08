"""Continuous training: one train-compare-promote decision for one dataset version.

    python -m ml.ct --data-dir data/realwaste --model-name waste-classifier \
        --output ct.json --summary ct.md -- --epochs 8 --unfreeze-blocks 2 --lr 3e-4

Arguments after `--` go to ml.train unchanged. Run ml.validate_data BEFORE this: a dataset that
breaks the data contract must never reach training.

1. Find the champion (MODEL_NAME@champion). If there is one, re-score it on THIS data's eval split,
   so champion and candidate are compared on exactly the same images.
2. Retraining rule (ml.config.should_retrain): retrain if there is no champion, the dataset version
   changed, or the champion degraded. Otherwise stop: decision "skipped".
3. Train a candidate with ml.train (logged as a normal MLflow run).
4. Promotion rule (ml.promotion.should_promote): quality floor, then +MIN_IMPROVEMENT over the
   champion.
   - promoted: register the candidate, tag the version approved=true, move the alias to it
   - rejected: the candidate is NOT registered and the champion stays; the reason is logged
5. The decision is written to the candidate run's tags, a JSON file (--output) and a Markdown
   summary (--summary, e.g. $GITHUB_STEP_SUMMARY).

Rejected and skipped are normal outcomes, so the exit code is 0 for all three decisions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ml.config import Gates, load_gates, should_retrain
from ml.promotion import should_promote
from ml.registry import CHAMPION, get_champion

PROMOTED, REJECTED, SKIPPED = "promoted", "rejected", "skipped"


@dataclass(frozen=True)
class Champion:
    version: str
    run_id: str
    dataset_version: str | None
    logged_f1: float | None  # eval_macro_f1 logged when it was trained


@dataclass
class CTResult:
    model_name: str
    dataset_version: str
    decision: str  # promoted | rejected | skipped
    reason: str
    retrain_reason: str
    champion_version: str | None = None
    champion_dataset_version: str | None = None
    champion_logged_f1: float | None = None
    champion_f1: float | None = None  # re-scored now, on this data's eval split
    candidate_run_id: str | None = None
    candidate_f1: float | None = None
    new_version: str | None = None

    @property
    def serving_version(self) -> str | None:
        """The version the alias points to after this run."""
        return self.new_version if self.decision == PROMOTED else self.champion_version


# Signatures of the two expensive steps, injectable so tests can replace them.
TrainFn = Callable[[], tuple[str, float]]  # () -> (run_id, eval macro-F1)
ScoreFn = Callable[[str], float]  # model URI -> eval macro-F1 on this data


def find_champion(client, name: str, alias: str = CHAMPION) -> Champion | None:
    version = get_champion(name, alias, client)
    if version is None:
        return None
    mv = client.get_model_version(name, version)
    run = client.get_run(mv.run_id)
    return Champion(
        version=version,
        run_id=mv.run_id,
        dataset_version=run.data.tags.get("dataset_version"),
        logged_f1=run.data.metrics.get("eval_macro_f1"),
    )


def github_run_url() -> str | None:
    """Link to the GitHub Actions run, when running in one (for traceability in MLflow)."""
    server, repo, run_id = (
        os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    return f"{server}/{repo}/actions/runs/{run_id}" if server and repo and run_id else None


def run_ct(
    *,
    dataset_version: str,
    model_name: str,
    gates: Gates,
    train_fn: TrainFn,
    score_fn: ScoreFn,
    client,
    alias: str = CHAMPION,
    force: bool = False,
) -> CTResult:
    """The CT decision. Training and scoring are passed in, so this can be tested quickly."""
    import mlflow

    champion = find_champion(client, model_name, alias)
    champion_f1 = score_fn(f"models:/{model_name}/{champion.version}") if champion else None

    retrain, retrain_reason = should_retrain(
        dataset_version,
        # A champion without the tag still exists: "unknown" never equals a real version.
        (champion.dataset_version or "unknown") if champion else None,
        champion.logged_f1 if champion else None,
        champion_f1,
        gates.retrain_drop_threshold,
    )
    if force and not retrain:
        retrain, retrain_reason = True, f"forced by workflow input ({retrain_reason})"

    result = CTResult(
        model_name=model_name,
        dataset_version=dataset_version,
        decision=SKIPPED,
        reason=retrain_reason,
        retrain_reason=retrain_reason,
        champion_version=champion.version if champion else None,
        champion_dataset_version=champion.dataset_version if champion else None,
        champion_logged_f1=champion.logged_f1 if champion else None,
        champion_f1=champion_f1,
    )
    if not retrain:
        return result

    run_id, candidate_f1 = train_fn()
    promote, reason = should_promote(
        champion_f1, candidate_f1, gates.quality_floor, gates.min_improvement
    )
    result.candidate_run_id, result.candidate_f1, result.reason = run_id, candidate_f1, reason
    result.decision = PROMOTED if promote else REJECTED

    tags = {
        "ct_decision": result.decision,
        "ct_reason": reason,
        "ct_retrain_reason": retrain_reason,
        "ct_champion_version": champion.version if champion else "none",
        "ct_champion_f1": f"{champion_f1:.4f}" if champion_f1 is not None else "none",
        "ct_quality_floor": str(gates.quality_floor),
        "ct_min_improvement": str(gates.min_improvement),
    }
    if url := github_run_url():
        tags["ct_github_run"] = url
    for key, value in tags.items():
        client.set_tag(run_id, key, value)

    if promote:
        mv = mlflow.register_model(f"runs:/{run_id}/model", model_name)
        version = str(mv.version)
        version_tags = {
            "approved": "true",
            "dataset_version": dataset_version,
            "eval_macro_f1": f"{candidate_f1:.4f}",
            "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "promotion_reason": reason,
        }
        for key, value in version_tags.items():
            client.set_model_version_tag(model_name, version, key, value)
        client.set_registered_model_alias(model_name, alias, version)
        result.new_version = version
    return result


def score_model(model_uri: str, data_dir: Path, batch_size: int = 64, num_workers: int = 2):
    """Eval macro-F1 of any MLflow model on data_dir's held-out eval split."""
    import mlflow.pytorch
    from torch.utils.data import DataLoader

    from ml.data import ManifestDataset, read_manifest
    from ml.evaluate import evaluate
    from waste.preprocessing import eval_transforms

    model = mlflow.pytorch.load_model(model_uri, map_location="cpu")
    loader = DataLoader(
        ManifestDataset(read_manifest(data_dir, "eval"), eval_transforms()),
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return evaluate(model, loader)["macro_f1"]


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def summary_markdown(r: CTResult) -> str:
    icon = {PROMOTED: "✅", REJECTED: "🛑", SKIPPED: "⏭️"}[r.decision]
    before = (
        f"version {r.champion_version} (trained on `{r.champion_dataset_version}`)"
        if r.champion_version
        else "none (initial release)"
    )
    after = f"version {r.serving_version}" if r.serving_version else "none"
    lines = [
        f"## {icon} Continuous training: {r.decision}",
        "",
        f"**{r.reason}**",
        "",
        "| | |",
        "|---|---|",
        f"| Model | `{r.model_name}` |",
        f"| Dataset version | `{r.dataset_version}` |",
        f"| Retrain? | {r.retrain_reason} |",
        f"| Champion before | {before} |",
        f"| Champion eval macro-F1 | {fmt(r.champion_f1)} (logged at training: "
        f"{fmt(r.champion_logged_f1)}) |",
        f"| Candidate eval macro-F1 | {fmt(r.candidate_f1)} |",
        f"| Champion after | {after} |",
    ]
    if r.candidate_run_id:
        lines.append(f"| Candidate run | `{r.candidate_run_id}` |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    argv = sys.argv[1:] if argv is None else argv
    ct_argv, train_argv = (
        (argv[: argv.index("--")], argv[argv.index("--") + 1 :]) if "--" in argv else (argv, [])
    )
    p = argparse.ArgumentParser(description="Train, compare with the champion, maybe promote.")
    p.add_argument("--data-dir", type=Path, default=Path("data/realwaste"))
    p.add_argument("--model-name", default=os.environ.get("MODEL_NAME") or "waste-classifier")
    p.add_argument("--alias", default=CHAMPION)
    p.add_argument("--force", action="store_true", help="retrain even if the rule says no")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output", type=Path, help="write the result as JSON here")
    p.add_argument("--summary", type=Path, help="append a Markdown summary here")
    args = p.parse_args(ct_argv)

    from mlflow import MlflowClient

    from ml import train
    from ml.train import data_info

    dataset_version = data_info(args.data_dir)["dataset_version"]
    if dataset_version == "unknown":
        raise SystemExit(f"no VERSION file in {args.data_dir}: is the dataset pulled?")

    def train_fn() -> tuple[str, float]:
        summary = train.main(
            [
                "--data-dir",
                str(args.data_dir),
                "--run-name",
                f"ct-{dataset_version}",
                "--num-workers",
                str(args.num_workers),
                *train_argv,
            ]
        )
        return summary["run_id"], summary["eval_macro_f1"]

    gates = load_gates()
    print(f"CT: model {args.model_name}, dataset {dataset_version}, gates {gates}", flush=True)
    result = run_ct(
        dataset_version=dataset_version,
        model_name=args.model_name,
        gates=gates,
        train_fn=train_fn,
        score_fn=lambda uri: score_model(uri, args.data_dir, num_workers=args.num_workers),
        client=MlflowClient(),
        alias=args.alias,
        force=args.force,
    )

    data = {**asdict(result), "serving_version": result.serving_version}
    print(json.dumps(data, indent=2))
    if args.output:
        args.output.write_text(json.dumps(data, indent=2))
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(summary_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
