"""Move the registry's champion alias to an earlier (or later) approved model version.

    python -m ml.rollback --version 1             # MODEL_NAME / MODEL_ALIAS from the env
    python -m ml.rollback --version 1 --model-name waste-classifier --reason "v2 misreads glass"

The app always serves models:/<name>@<alias>, so a rollback is just "move the alias", followed by a
restart of the app (rollback.yml does that). No retraining and no new image are needed.

Safety rule: only a version tagged approved=true may become the champion. ml.ct puts that tag on
every version it promoted, so a model that never passed the promotion gates can't be served by
mistake (e.g. a typo in the version number).

Exit code 0 when the alias points to the requested version afterwards (also when it already did),
1 when the rollback is refused. Nothing in the registry changes on a refusal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ml.ct import github_run_url
from ml.registry import CHAMPION, get_champion, set_champion

APPROVED_TAG = "approved"


class RollbackRefused(Exception):
    """The requested version can't become the champion; the registry was not changed."""


@dataclass
class RollbackResult:
    model_name: str
    alias: str
    version: str
    previous_version: str | None
    changed: bool  # False when the alias already pointed to this version
    reason: str
    dataset_version: str | None = None
    eval_macro_f1: str | None = None


def rollback(
    model_name: str,
    version: str | int,
    *,
    alias: str = CHAMPION,
    reason: str = "",
    client=None,
) -> RollbackResult:
    """Point `alias` at `version` if that version is approved; raise RollbackRefused otherwise."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = client or MlflowClient()
    version = str(version).strip()
    if not version.isdigit():
        raise RollbackRefused(f"version must be a number like 1 or 2, got {version!r}")

    try:
        mv = client.get_model_version(model_name, version)
    except MlflowException as exc:
        raise RollbackRefused(f"{model_name} has no version {version}") from exc

    tags = mv.tags or {}
    if tags.get(APPROVED_TAG) != "true":
        raise RollbackRefused(
            f"{model_name} version {version} is not tagged {APPROVED_TAG}=true: "
            "only versions that passed the promotion gates can be served"
        )

    previous = get_champion(model_name, alias, client)
    result = RollbackResult(
        model_name=model_name,
        alias=alias,
        version=version,
        previous_version=previous,
        changed=previous != version,
        reason=reason,
        dataset_version=tags.get("dataset_version"),
        eval_macro_f1=tags.get("eval_macro_f1"),
    )
    if not result.changed:
        return result

    set_champion(model_name, version, alias, client)
    # Recorded on the version itself, so the registry UI shows why it is the champion again.
    audit = {
        "rolled_back_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rolled_back_from": previous or "none",
        "rollback_reason": reason or "(none given)",
    }
    if url := github_run_url():
        audit["rollback_run"] = url
    for key, value in audit.items():
        client.set_model_version_tag(model_name, version, key, value)
    return result


def summary_markdown(r: RollbackResult) -> str:
    if r.changed:
        before = r.previous_version or "none"
        head = f"## ⏪ {r.model_name}@{r.alias}: version {before} → **{r.version}**"
    else:
        head = f"## {r.model_name}@{r.alias} already points to version **{r.version}**: no change"
    lines = [
        head,
        "",
        "| | |",
        "|---|---|",
        f"| Dataset version | {r.dataset_version or '?'} |",
        f"| Eval macro-F1 (when promoted) | {r.eval_macro_f1 or '?'} |",
        f"| Reason | {r.reason or '(none given)'} |",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Move the champion alias to an approved version.")
    parser.add_argument("--version", required=True, help="registered model version, e.g. 1")
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME") or "waste-classifier")
    parser.add_argument("--alias", default=os.environ.get("MODEL_ALIAS") or CHAMPION)
    parser.add_argument("--reason", default="", help="why: stored on the version as a tag")
    parser.add_argument("--output", type=Path, help="write the result as JSON here")
    parser.add_argument("--summary", type=Path, help="append a Markdown summary here")
    args = parser.parse_args(argv)

    try:
        result = rollback(args.model_name, args.version, alias=args.alias, reason=args.reason)
    except RollbackRefused as exc:
        print(f"Rollback refused: {exc}", file=sys.stderr)
        if args.summary:
            with args.summary.open("a", encoding="utf-8") as f:
                f.write(f"## ⛔ Rollback refused\n\n{exc}\n\nThe registry was not changed.\n")
        return 1

    payload = json.dumps(asdict(result), indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(summary_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
