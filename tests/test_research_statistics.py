"""Protocol decisions and uncertainty must survive strict JSON serialization."""

import json

import numpy as np
import pytest
from scipy import stats

from eval.statistics import (
    adjust_comparisons,
    adjust_margin_tests,
    holm_adjust,
    paired_comparison,
    paired_margin_test,
    summarize_metric,
)


def test_holm_includes_undefined_slots_and_updates_decisions():
    assert holm_adjust([0.04, None, 0.01, 0.03, 0.03]) == [0.12, None, 0.05, 0.12, 0.12]
    assert holm_adjust([0.9, 0.8]) == [1, 1]
    with pytest.raises(ValueError):
        holm_adjust([np.nan])
    family = [paired_comparison([1, 2, 3, 4, 5], [0] * 5) for _ in range(4)]
    assert family[0]["evidence"] == "paired_difference_detected"
    adjust_comparisons(family)
    for result in family:
        assert result["t_pvalue"] < 0.05 < result["t_pvalue_adjusted"]
        assert result["evidence"].startswith("inconclusive")
        assert result["wilcoxon_pvalue_adjusted"] == 0.25


def test_paired_standardized_effect_and_noncentral_interval():
    result = paired_comparison([1, 2, 3, 4, 5], [0] * 5)
    assert result["cohen_dz"] == pytest.approx(3 / np.sqrt(2.5))
    for key, q in (("low", 0.975), ("high", 0.025)):
        nc = result[f"cohen_dz_ci_{key}"] * np.sqrt(5)
        assert stats.nct.cdf(result["t_stat"], 4, nc) == pytest.approx(q)
    reversed_result = paired_comparison([0] * 5, [1, 2, 3, 4, 5])
    assert reversed_result["cohen_dz_ci_high"] == pytest.approx(-result["cohen_dz_ci_low"])


@pytest.mark.parametrize("n", [1, 2, 5])
def test_constant_differences_do_not_prove_equivalence(n):
    result = paired_comparison([1] * n, [1] * n)
    assert all(result[key] is None for key in ("ci_low", "ci_high", "cohen_dz", "t_pvalue"))
    assert summarize_metric([1] * n)["std"] == (None if n == 1 else 0)
    margin = paired_margin_test(result, kind="equivalence", margin_pp=1)
    assert margin["pvalue"] is None and not margin["established"]
    json.dumps([result, margin], allow_nan=False)


def test_margin_tests_respect_direction_bounds_sample_size_and_multiplicity():
    def test(deltas, kind="equivalence", margin=1):
        pair = paired_comparison(deltas, [0] * len(deltas))
        return paired_margin_test(pair, kind=kind, margin_pp=margin)

    for invalid in [None, 0, -1, True, np.nan, np.inf]:
        with pytest.raises(ValueError, match="margin"):
            test([1, 2], margin=invalid)
    narrow = test([-0.2, -0.1, 0, 0.1, 0.2])
    assert narrow["established"] and -1 < narrow["lower_95"] < narrow["upper_95"] < 1
    assert not test([-4, -2, 0, 2, 4])["established"]
    assert not test([-0.01, 0.01])["established"]
    gain = [1, 2, 3, 4, 5]
    assert not test(gain)["established"]
    assert test(gain, "non_inferiority")["established"]
    assert not test(np.negative(gain), "non_inferiority")["established"]
    borderline = test([-2, -1, 0, 1, 2], margin=1.6)
    assert borderline["established"]
    adjust_margin_tests([borderline, narrow | {"pvalue": None}])
    assert not borderline["established"] and borderline["pvalue_adjusted"] > 0.05
