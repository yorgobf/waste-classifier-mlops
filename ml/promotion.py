"""Promotion rule for the continuous-training workflow.

    python -m ml.promotion --candidate-f1 0.86 --champion-f1 0.82
    python -m ml.promotion --candidate-f1 0.83                      # no champion: initial release

Prints the decision as one JSON line and always exits 0: a rejected candidate is the system working
correctly, not an error. Gates come from ml.config (QUALITY_FLOOR, MIN_IMPROVEMENT env overrides).

Primary metric: eval macro-F1 on the held-out split, higher is better. Both models must be scored on
the SAME eval images for the comparison to mean anything.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from ml.config import load_gates

# Float tolerance: 0.84 - 0.82 is 0.01999... in binary floating point, and a candidate that beats
# the champion by exactly the minimum gain must pass.
EPS = 1e-9


def _check_score(name: str, value: float) -> None:
    if not isinstance(value, int | float) or math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")


def should_promote(
    champion_f1: float | None, candidate_f1: float, floor: float, min_gain: float
) -> tuple[bool, str]:
    """Decide whether the candidate replaces the champion.

    - The candidate must reach the quality floor, always (also for the initial release).
    - With no champion (champion_f1 is None), passing the floor is enough.
    - Otherwise it must beat the champion by at least min_gain. A tie or a smaller gain keeps the
      champion: swapping models for a difference that could be noise makes deployments a coin flip.
    """
    _check_score("candidate_f1", candidate_f1)
    _check_score("floor", floor)
    _check_score("min_gain", min_gain)
    if champion_f1 is not None:
        _check_score("champion_f1", champion_f1)

    if candidate_f1 < floor - EPS:
        return False, (
            f"candidate macro-F1 {candidate_f1:.4f} is below the quality floor {floor:.2f}"
        )
    if champion_f1 is None:
        return True, (
            f"initial release: no champion yet, candidate macro-F1 {candidate_f1:.4f} "
            f"passes the floor {floor:.2f}"
        )
    gain = candidate_f1 - champion_f1
    if gain < min_gain - EPS:
        return False, (
            f"candidate macro-F1 {candidate_f1:.4f} vs champion {champion_f1:.4f}: "
            f"gain {gain:+.4f} is less than the required +{min_gain:.2f}"
        )
    return True, (
        f"candidate macro-F1 {candidate_f1:.4f} beats champion {champion_f1:.4f} "
        f"by {gain:+.4f} (required +{min_gain:.2f})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the promotion rule to two eval scores.")
    parser.add_argument("--candidate-f1", type=float, required=True)
    parser.add_argument("--champion-f1", type=float, help="omit when there is no champion yet")
    args = parser.parse_args(argv)

    gates = load_gates()
    promote, reason = should_promote(
        args.champion_f1, args.candidate_f1, gates.quality_floor, gates.min_improvement
    )
    print(json.dumps({"promote": promote, "reason": reason}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
