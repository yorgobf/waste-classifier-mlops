"""DELIBERATELY FAILING TEST: proves branch protection blocks a PR whose required checks fail.

This file must never be merged. Close the PR and delete the branch after the check.
"""


def test_ci_gate_blocks_failing_pr():
    assert 1 + 1 == 3, "this test fails on purpose to show that a red CI check blocks the merge"
