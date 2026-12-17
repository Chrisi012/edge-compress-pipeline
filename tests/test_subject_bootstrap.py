"""Known subject panels for paired cluster resampling."""

import json

import pytest

from eval.subject_bootstrap import subject_bootstrap, subject_confusions


def panel(repeat=1):
    ids = [8, 8, 8, 1] * repeat
    y = [0, 0, 1, 1] * repeat
    a = subject_confusions(y, [0, 0, 1, 0] * repeat, ids, 2)
    b = subject_confusions(y, [1, 1, 0, 1] * repeat, ids, 2)
    return {"subject_confusions": {"a": a, "b": b}}


PLAN = {"pairs": {"contrast": ["a", "b"]}, "bootstrap": {"seed": 12, "resamples": 1000}}


def test_subject_draws_preserve_complete_clusters_and_pair_arms_and_seeds():
    result = subject_bootstrap([panel()], PLAN)
    assert result == subject_bootstrap([panel(10)], PLAN)
    assert result["arms_pct"]["a"]["accuracy"] == dict(estimate=75, ci_low=0, ci_high=100)
    assert result["comparisons_pp"]["contrast"]["accuracy"] == dict(
        estimate=50, ci_low=-100, ci_high=100
    )
    # Reversing model performance on seed two cancels every paired draw.
    other = panel()
    arms = other["subject_confusions"]
    arms["a"], arms["b"] = arms["b"], arms["a"]
    paired = subject_bootstrap([panel(), other], PLAN)
    for endpoint in paired["comparisons_pp"]["contrast"].values():
        assert endpoint["estimate"] == 0
        assert endpoint["ci_low"] is None and endpoint["ci_high"] is None
    json.dumps(paired, allow_nan=False)


def test_missing_single_or_inconsistent_subject_evidence():
    assert subject_bootstrap([{}], PLAN)["status"] == "pending"
    single = subject_confusions([0, 1], [1, 1], [3, 3], 2)
    one = {"subject_confusions": {"a": single, "b": single}}
    assert subject_bootstrap([one], PLAN)["reason"] == "insufficient_subjects"
    with pytest.raises(ValueError, match="unaligned"):
        subject_confusions([0, 1], [0], [1, 2], 2)
    invalid = panel()
    invalid["subject_confusions"]["b"][0][0][0] += 1
    with pytest.raises(ValueError, match="support"):
        subject_bootstrap([invalid], PLAN)
