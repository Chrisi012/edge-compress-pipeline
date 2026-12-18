"""Unit and smoke tests for paired statistics, compact-scratch ablation, and val-only selection."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from eval.run_ablation import (
    run_ablation,
    select_best_candidate_on_validation,
)
from eval.statistics import (
    aggregate_confusion_matrices,
    paired_comparison,
    summarize_metric,
)
from tests.test_ablation import _shrink_cfg_for_smoke
from utils.config import load_config


def test_statistics_student_t_ci_paired_tests_and_confusion_pooling() -> None:
    """Verify exact Student-t 95% CIs, conservative evidence labels, and pooled CM math."""
    vals = [88.0, 90.0, 92.0, 90.0, 90.0]
    summary = summarize_metric(vals, confidence=0.95)
    expected_std = float(np.std(vals, ddof=1))
    expected_half = float(stats.t.ppf(0.975, df=4) * expected_std / math.sqrt(5))
    assert summary["n"] == 5
    assert summary["mean"] == pytest.approx(90.0, abs=1e-4)
    assert summary["std"] == pytest.approx(expected_std, abs=1e-4)
    assert summary["ci_half_width"] == pytest.approx(expected_half, abs=1e-4)
    assert summary["ci_low"] == pytest.approx(90.0 - expected_half, abs=1e-4)
    assert summary["ci_high"] == pytest.approx(90.0 + expected_half, abs=1e-4)

    # Single seed must not fabricate confidence intervals.
    s1 = summarize_metric([91.2])
    assert s1["ci_low"] is None and s1["ci_high"] is None and s1["std"] is None

    # Clear 5-seed paired gain should detect difference; inconclusive pair must not claim superiority.
    clear = paired_comparison([92.0, 91.5, 92.5, 91.8, 92.2], [89.0, 88.7, 89.3, 88.9, 89.1])
    assert clear["ci_excludes_zero"] is True
    assert clear["t_pvalue"] is not None and clear["t_pvalue"] < 0.05
    assert clear["evidence"] == "paired_difference_detected"

    noisy = paired_comparison([90.0, 88.0, 91.0, 89.0, 90.0], [89.8, 89.5, 90.2, 89.7, 89.9])
    assert noisy["ci_excludes_zero"] is False
    assert noisy["evidence"] == "inconclusive_ci_crosses_zero_or_p_ge_alpha"

    few_seeds = paired_comparison([95.0, 95.5, 96.0], [90.0, 90.2, 90.1])
    assert few_seeds["evidence"] == "insufficient_seeds_for_inference"

    # Pooled confusion matrix across 2 seeds
    cm1 = [[8, 2], [1, 9]]
    cm2 = [[9, 1], [2, 8]]
    pooled = aggregate_confusion_matrices([cm1, cm2], class_names=["neg", "pos"])
    assert pooled["summed_confusion_matrix"] == [[17, 3], [3, 17]]
    assert pooled["total_samples"] == 40
    assert pooled["pooled_accuracy_pct"] == pytest.approx(85.0, abs=1e-4)
    assert pooled["pooled_macro_f1_pct"] == pytest.approx(85.0, abs=1e-4)


@pytest.mark.parametrize("delta", [-1.0, 0.0, 0.1])
def test_constant_paired_differences_are_json_safe_and_inconclusive(delta: float) -> None:
    scores = [80.0, 85.5, 95.0, 91.0, 89.0]
    for n in (2, 5):
        result = paired_comparison([s + delta for s in scores[:n]], scores[:n])
        assert json.loads(json.dumps(result, allow_nan=False)) == result
        assert result["mean_delta"] == delta
        assert result["t_stat"] is None and result["t_pvalue"] is None
        assert result["evidence"] == (
            "insufficient_seeds_for_inference" if n < 5 else "inconclusive_undefined_paired_t"
        )
    varied = paired_comparison([1, 1, 1, 1, 1.000001], [0] * 5)
    assert varied["t_stat"] is not None


def test_validation_only_selection_ignores_test_metrics_and_enforces_budgets() -> None:
    """Model selection must use validation metrics + hardware budgets and never read test data."""

    class _ForbiddenTestMetric:
        def __float__(self) -> float:
            raise AssertionError("Held-out test metric must never be accessed during selection!")

    candidates = [
        {
            "configuration": "Baseline FP32",
            "val_accuracy_pct": 99.9,
            "val_macro_f1_pct": 99.9,
            "flash_kb": 130.0,
            "peak_sram_kb": 16.0,
            "accuracy_pct": _ForbiddenTestMetric(),
        },
        {
            "configuration": "+ Retrain (CE + KD)",
            "val_accuracy_pct": 92.0,
            "val_macro_f1_pct": 91.5,
            "flash_kb": 300.0,  # exceeds 256 KB flash budget!
            "peak_sram_kb": 8.0,
            "accuracy_pct": _ForbiddenTestMetric(),
        },
        {
            "configuration": "Compact From Scratch (FP32)",
            "val_accuracy_pct": 90.5,
            "val_macro_f1_pct": 90.2,
            "flash_kb": 42.0,
            "peak_sram_kb": 8.0,
            "accuracy_pct": _ForbiddenTestMetric(),
        },
        {
            "configuration": "+ QAT INT8",
            "val_accuracy_pct": 91.0,
            "val_macro_f1_pct": 91.2,
            "flash_kb": 13.8,
            "peak_sram_kb": 2.0,
            "accuracy_pct": _ForbiddenTestMetric(),
        },
    ]
    sel = select_best_candidate_on_validation(
        candidates, flash_budget_kb=256.0, arena_budget_kb=64.0
    )
    assert sel["selection_split"] == "val"
    assert sel["selected_configuration"] == "+ QAT INT8"
    assert sel["selected_within_budgets"] is True
    candidates[-1]["hardware"] = {
        "compliance": {"feasible": False, "checks": {"flash_bytes": {"value": 14000}}}
    }
    selected = select_best_candidate_on_validation(
        candidates, flash_budget_kb=256, arena_budget_kb=64
    )
    assert selected["selected_configuration"] == "Compact From Scratch (FP32)"
    blocked = select_best_candidate_on_validation(
        candidates[-1:], flash_budget_kb=256, arena_budget_kb=64
    )
    assert blocked["outcome"] == "no_feasible_solution"
    assert blocked["selected_configuration"] is None and not blocked["validation_ranking"]


def test_research_ablation_compact_scratch_paired_ci_cost_and_plot(tmp_path: Path) -> None:
    """Verify 8-variant ablation with Compact From Scratch, paired stats, cost, and plot."""
    cfg = load_config("configs/imu_esp32.yaml")
    smoke_cfg = _shrink_cfg_for_smoke(cfg, exp_name="research_ablation_smoke", qat_epochs=1)
    smoke_cfg["stages"]["train_base"]["epochs"] = 1
    smoke_cfg["stages"]["retrain"]["epochs"] = 1

    smoke_cfg.setdefault("research", {})["margins_pp"] = {
        "equivalence": {"kd_vs_ce.accuracy_pp": 0.5},
        "non_inferiority": {"qat_vs_ptq_configured.macro_f1_pp": 1.0},
    }
    out_dir = tmp_path / "ablation_research"
    plot_file = tmp_path / "ablation_plot.png"
    report = run_ablation(
        smoke_cfg,
        config_path="configs/imu_esp32.yaml",
        pruning_ratio=0.50,
        seeds=[42, 123],
        output_dir=out_dir,
        include_compact_scratch=True,
        plot_path=plot_file,
    )

    if importlib.util.find_spec("ai_edge_litert") is None:
        assert report["outcome"] == "no_feasible_solution"
        assert len(report["per_seed"]["42"]["rows"]) == 8
        assert not plot_file.exists()
        assert not (out_dir/"validation_freeze.json").exists()
        return
    assert len(report["configurations"]) == 8
    assert "Compact From Scratch (FP32)" in report["configurations"]
    assert plot_file.is_file() and plot_file.stat().st_size > 5_000

    loaded = json.loads((out_dir / "ablation_table.json").read_text(encoding="utf-8"))
    md_text = (out_dir / "ablation_table.md").read_text(encoding="utf-8")

    # Compact From Scratch must match pruned geometry exactly
    scratch_row = next(r for r in loaded["summary"] if r["configuration"] == "Compact From Scratch (FP32)")
    kd_row = next(r for r in loaded["summary"] if r["configuration"] == "+ Retrain (CE + KD)")
    assert scratch_row["params_mean"] == kd_row["params_mean"] == 8277
    assert scratch_row["macs_mean"] == kd_row["macs_mean"] == 198896
    assert scratch_row["cumulative_time_sec_mean"] > 0.0
    assert scratch_row["cumulative_train_gflops_mean"] > 0.0
    assert scratch_row["accuracy_pct_ci95_low"] is not None

    # Paired comparisons and pooled confusion matrices must be populated
    plan = json.loads((out_dir / "analysis_plan.json").read_text())
    assert plan == loaded["analysis_plan"]
    assert plan["families"]["primary"] == ["kd_vs_ce.accuracy_pp", "qat_vs_ptq_configured.accuracy_pp"]
    assert len(plan["families"]["exploratory"]) == 12
    paired = loaded["paired_comparisons"]
    assert paired["kd_vs_ce"]["accuracy_pp"]["family_size"] == 2
    assert paired["kd_vs_ce"]["macro_f1_pp"]["family_size"] == 12
    assert not paired["kd_vs_ce"]["accuracy_pp"]["equivalence"]["established"]
    assert "t p raw / Holm" in md_text and "non_inferiority" in md_text
    assert {"kd_vs_ce", "prune_kd_vs_compact_scratch", "qat_vs_ptq_configured", "qat_vs_compact_scratch"} <= set(paired.keys())
    assert loaded["pooled_confusion_matrices"]["+ QAT INT8"]["total_samples"] == 120
    assert loaded["validation_selection_summary"]["selection_split"] == "val"
    assert "Paired Statistical Comparisons" in md_text
    assert "Validation-Only Model Selection" in md_text

    # Verify per-seed checkpoint files exist and --resume reproduces identical summary
    assert (out_dir / "ablation_runs" / "seed_42" / "seed_result.json").is_file()
    assert (out_dir / "ablation_runs" / "seed_123" / "seed_result.json").is_file()
    resumed = run_ablation(
        smoke_cfg,
        config_path="configs/imu_esp32.yaml",
        pruning_ratio=0.50,
        seeds=[42, 123],
        output_dir=out_dir,
        include_compact_scratch=True,
        resume=True,
    )
    assert resumed["summary"] == report["summary"]
    smoke_cfg["research"]["margins_pp"]["equivalence"]["kd_vs_ce.accuracy_pp"] = 1.5
    with pytest.raises(ValueError, match="analysis plan"):
        run_ablation(smoke_cfg, pruning_ratio=0.50, seeds=[42, 123], output_dir=out_dir,
                     include_compact_scratch=True, resume=True)

