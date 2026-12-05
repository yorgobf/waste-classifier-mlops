"""Promotion rule for the continuous-training workflow.

TODO (Phase 5/7): implement as a plain, unit-tested function:

    should_promote(champion_f1, candidate_f1, floor, min_gain) -> tuple[bool, str]

Primary metric: macro-F1 (higher is better). Minimum improvement: +0.02 over the champion.
If there is no champion yet, the candidate only has to pass the quality floor.
"""
