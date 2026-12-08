"""Tests for the promotion rule (ml.promotion.should_promote) and its CLI."""

import json

import pytest

from ml.promotion import main, should_promote

FLOOR, GAIN = 0.80, 0.02


def decide(champion, candidate):
    return should_promote(champion, candidate, FLOOR, GAIN)


# --- initial release (no champion) ---


def test_initial_release_passes_floor():
    ok, reason = decide(None, 0.82)
    assert ok
    assert "initial release" in reason


def test_initial_release_exactly_at_floor():
    assert decide(None, 0.80)[0]


def test_initial_release_below_floor():
    ok, reason = decide(None, 0.79)
    assert not ok
    assert "floor" in reason


# --- candidate vs champion ---


def test_clear_improvement_promotes():
    ok, reason = decide(0.82, 0.86)
    assert ok
    assert "+0.0400" in reason


def test_exactly_min_gain_promotes():
    # 0.84 - 0.82 is 0.01999... in floating point; the rule must still treat it as +0.02.
    assert decide(0.82, 0.84)[0]


def test_just_under_min_gain_keeps_champion():
    ok, reason = decide(0.82, 0.8399)
    assert not ok
    assert "less than the required" in reason


def test_tie_keeps_champion():
    ok, _ = decide(0.85, 0.85)
    assert not ok


def test_worse_candidate_keeps_champion():
    # The v2-bad demo: label noise makes the candidate clearly worse.
    ok, reason = decide(0.86, 0.55)
    assert not ok
    assert "floor" in reason  # the floor is checked first and is the more telling reason


def test_better_but_below_floor_is_rejected():
    # A weak champion does not lower the bar: the floor applies to every promotion.
    ok, reason = decide(0.70, 0.78)
    assert not ok
    assert "floor" in reason


def test_gates_are_parameters():
    assert should_promote(0.82, 0.83, floor=0.5, min_gain=0.01)[0]
    assert not should_promote(0.82, 0.83, floor=0.5, min_gain=0.05)[0]
    assert not should_promote(None, 0.83, floor=0.9, min_gain=0.0)[0]


def test_zero_min_gain_promotes_tie():
    assert should_promote(0.85, 0.85, floor=0.8, min_gain=0.0)[0]


@pytest.mark.parametrize(
    ("champion", "candidate"),
    [(None, float("nan")), (None, 1.2), (None, -0.1), (float("nan"), 0.9), (1.5, 0.9)],
    ids=["nan-candidate", "candidate>1", "candidate<0", "nan-champion", "champion>1"],
)
def test_invalid_scores_raise(champion, candidate):
    # A NaN would make every comparison False and could silently "promote" or "keep" anything.
    with pytest.raises(ValueError):
        decide(champion, candidate)


# --- CLI ---


def run_cli(capsys, *argv):
    assert main(list(argv)) == 0  # always 0: a rejection is not a failure
    return json.loads(capsys.readouterr().out)


def test_cli_promote(capsys, monkeypatch):
    monkeypatch.delenv("QUALITY_FLOOR", raising=False)
    monkeypatch.delenv("MIN_IMPROVEMENT", raising=False)
    out = run_cli(capsys, "--candidate-f1", "0.86", "--champion-f1", "0.82")
    assert out["promote"] is True


def test_cli_keep_champion_exits_zero(capsys, monkeypatch):
    monkeypatch.delenv("QUALITY_FLOOR", raising=False)
    monkeypatch.delenv("MIN_IMPROVEMENT", raising=False)
    out = run_cli(capsys, "--candidate-f1", "0.83", "--champion-f1", "0.82")
    assert out["promote"] is False
    assert "less than the required" in out["reason"]


def test_cli_initial_release_and_env_gates(capsys, monkeypatch):
    monkeypatch.setenv("QUALITY_FLOOR", "0.9")
    out = run_cli(capsys, "--candidate-f1", "0.86")
    assert out["promote"] is False  # 0.86 is below the overridden floor
