"""DEMO ONLY, never merge: a deliberately failing test to show that branch protection blocks a PR
whose required checks fail. Close the PR without merging and delete the branch afterwards."""


def test_ci_gate_blocks_failing_pr():
    assert 1 + 1 == 3, "deliberate failure: this PR must not be mergeable"
