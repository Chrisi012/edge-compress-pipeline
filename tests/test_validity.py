"""Audit F10 reproductions with deterministic arrays and no research data."""

import numpy as np
import pytest

from eval.statistics import adjust_comparisons, paired_comparison, paired_margin_test


def test_strict_alpha_survives_holm():
    result = paired_comparison([1, 2, 3, 4, 5], [0] * 5, alpha=0.01)
    assert 0.01 < result["t_pvalue"] < 0.05
    adjust_comparisons([result])
    assert result["evidence"].startswith("inconclusive")
    with pytest.raises(ValueError, match="Mixed alpha"):
        adjust_comparisons([result, paired_comparison([1, 2], [0, 0])])
    with pytest.raises(ValueError, match="finite"):
        paired_comparison([np.inf], [1])


def test_margin_confidence_matches_test():
    pair = paired_comparison([1, 2, 3, 4, 5], [0] * 5, alpha=0.01)
    tost = paired_margin_test(pair, kind="equivalence", margin_pp=1)
    assert tost["ci_level"] == 0.98
    assert "lower_95" not in tost


def test_machine_noise_is_not_signed_rank_evidence():
    scores = np.full(6, 80.0)
    pair = paired_comparison(np.nextafter(scores, 81.0), scores)
    assert pair["wilcoxon_pvalue"] is None
    assert pair["deltas"] == [0] * 6


def test_margin_uses_strict_alpha_in_both_directions():
    pair = paired_comparison([-2, -1, 0, 1, 2], [0] * 5, alpha=0.01)
    for kind in ("equivalence", "non_inferiority"):
        result = paired_margin_test(pair, kind=kind, margin_pp=1.6)
        assert 0.01 < result["pvalue"] < 0.05 and not result["established"]
        if kind == "non_inferiority":
            assert result["ci_level"] == 0.99 and result["ci_high"] is None


def test_rank_before_rounding():
    from eval.run_ablation import _make_row, select_best_candidate_on_validation

    def candidate(name, f1, size):
        row = _make_row(
            name,
            1,
            2,
            dict(
                resources=dict(artifact_bytes=size, representation="deployment"),
                compliance=dict(feasible=True, status="estimated_feasible"),
            ),
            1,
            dict(accuracy=0.8, macro_f1=f1),
            train_time_sec=0,
            cumulative_time_sec=0,
            train_epochs=0,
            cumulative_train_epochs=0,
            estimated_train_gflops=0,
            cumulative_train_gflops=0,
        )
        return dict(row, flash_kb=size / 1024)

    rows = [candidate("smaller", 0.8, 10), candidate("better", 0.8000001, 20)]
    result = select_best_candidate_on_validation(rows, flash_budget_kb=1, arena_budget_kb=1)
    assert result["selected_configuration"] == "better"


def test_register_actual_minmax_contrast_before_training(tmp_path):
    from eval.research import compare_arms
    from eval.run_ablation import run_ablation
    from utils.config import load_config

    cfg = load_config("configs/ci/imu_esp32_ci.yaml")
    cfg["research"] = dict(alpha=0.01)
    cfg["stages"]["quantize_qat"]["ptq"]["observer"] = "minmax"
    result = run_ablation(cfg, output_dir=tmp_path, plan_only=True)
    plan = result["analysis_plan"]
    assert not plan["claim_eligible"] and not (tmp_path / "ablation_runs").exists()
    assert plan["pairs"]["qat_vs_ptq_configured"][1] == "+ PTQ INT8 (MinMax)"
    assert plan["qat_activation"] == "MovingAverageMinMaxObserver"
    assert plan["ptq_activations"]["minmax"] == "MinMaxObserver"
    assert all(c != r for c, r in plan["pairs"].values())
    rows = [dict(configuration=arm, accuracy_pct=1.0, macro_f1_pct=1.0) for arm in plan["arms"]]
    compared = compare_arms([dict(seed=plan["seeds"][0], rows=rows)], plan)
    assert compared["qat_vs_ptq_configured"]["accuracy_pp"]["alpha"] == 0.01
    cfg["stages"]["retrain"]["epochs"] += 1
    with pytest.raises(ValueError, match="Registered"):
        run_ablation(cfg, output_dir=tmp_path, resume=True, expected_plan_sha256=result["sha256"])
    assert not (tmp_path / "ablation_runs").exists()
