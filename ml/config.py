"""Promotion gates and the retraining rule: the single place CT reads them from.

Values were fixed BEFORE any CT comparison (see ml/README_experiments.md for the reasoning).
Each one can be overridden with an environment variable of the same name, e.g. in a workflow.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

PRIMARY_METRIC = "eval_macro_f1"  # logged by ml/train.py; higher is better

DEFAULT_QUALITY_FLOOR = 0.80  # absolute minimum eval macro-F1 for any model to be promoted
DEFAULT_MIN_IMPROVEMENT = 0.02  # a candidate must beat the champion by at least this much
DEFAULT_RETRAIN_DROP_THRESHOLD = 0.05  # retrain if the champion re-scores this far below its log


@dataclass(frozen=True)
class Gates:
    quality_floor: float = DEFAULT_QUALITY_FLOOR
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT
    retrain_drop_threshold: float = DEFAULT_RETRAIN_DROP_THRESHOLD


def load_gates() -> Gates:
    """Gates from the environment (QUALITY_FLOOR, MIN_IMPROVEMENT, RETRAIN_DROP_THRESHOLD)."""

    def get(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        value = float(raw) if raw else default
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
        return value

    return Gates(
        quality_floor=get("QUALITY_FLOOR", DEFAULT_QUALITY_FLOOR),
        min_improvement=get("MIN_IMPROVEMENT", DEFAULT_MIN_IMPROVEMENT),
        retrain_drop_threshold=get("RETRAIN_DROP_THRESHOLD", DEFAULT_RETRAIN_DROP_THRESHOLD),
    )


def should_retrain(
    selected_dataset_version: str,
    champion_dataset_version: str | None,
    champion_logged_f1: float | None,
    champion_current_f1: float | None,
    drop_threshold: float = DEFAULT_RETRAIN_DROP_THRESHOLD,
) -> tuple[bool, str]:
    """Retraining rule. Retrain when there is no champion, when the selected dataset version differs
    from the one the champion was trained on, or when the champion now scores more than
    drop_threshold below the eval macro-F1 logged when it was trained."""
    if champion_dataset_version is None:
        return True, "no champion yet: initial release"
    if selected_dataset_version != champion_dataset_version:
        return True, (
            f"dataset changed: champion trained on {champion_dataset_version}, "
            f"selected {selected_dataset_version}"
        )
    if champion_logged_f1 is not None and champion_current_f1 is not None:
        drop = champion_logged_f1 - champion_current_f1
        if drop > drop_threshold:
            return True, f"champion degraded: macro-F1 dropped {drop:.3f} (> {drop_threshold})"
    return False, f"champion is up to date on {selected_dataset_version} and has not degraded"
