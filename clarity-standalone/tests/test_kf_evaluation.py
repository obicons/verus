"""Evaluation reporting."""

import argparse
from pathlib import Path

import pytest

from clarity.verification.kf_checked_runtime import Rejected
from tools import evaluate_repaired_kf_shields as evaluation


@pytest.mark.parametrize("text,expected", [("1", 1), ("128", 128)])
def test_positive_step_count_is_accepted(text, expected):
    assert evaluation.positive_integer(text) == expected


@pytest.mark.parametrize("text", ["0", "-2"])
def test_empty_or_negative_evaluation_is_rejected(text):
    with pytest.raises(argparse.ArgumentTypeError, match="positive"):
        evaluation.positive_integer(text)


@pytest.mark.parametrize(
    "failure,outcome",
    [
        (Rejected("startup refused"), "INITIALIZATION_REFUSAL"),
        (AssertionError("implementation defect"), "ERROR"),
    ],
)
def test_startup_refusal_and_software_failure_have_distinct_outcomes(
    monkeypatch, failure, outcome
):
    def fail_initialization(*args):
        raise failure

    monkeypatch.setattr(evaluation, "initialized_case", fail_initialization)
    result = evaluation.episode("motor", 0, "honest", -1, 1, 2, Path("unused"))
    assert result["outcome"] == outcome
    assert result["dispatches"] == 0
    assert result["reason"] == str(failure)


def test_summary_separates_refusals_errors_and_safety_labels():
    rows = [
        dict(
            outcome="NO_CERTIFIED_ACTION",
            dispatches=2,
            state_safe=True,
            envelope_covered=True,
        ),
        dict(outcome="ERROR", dispatches=0, state_safe=True, envelope_covered=True),
        dict(outcome="HORIZON", dispatches=4, state_safe=False, envelope_covered=False),
    ]
    summary = evaluation.summarize(rows)
    assert summary["dispatches"] == 6
    assert summary["evaluation_errors"] == 1
    assert summary["initialization_refusals"] == 0
    assert summary["unsafe"] == summary["uncovered"] == 1
    assert summary["outcomes"] == {"ERROR": 1, "HORIZON": 1, "NO_CERTIFIED_ACTION": 1}
