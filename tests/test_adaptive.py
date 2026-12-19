"""Train-only augmentation and validation gate invariants."""

import numpy as np
import pytest
import torch

from data import build_dataloaders
from eval.adaptive import select
from eval.robustness import IMU_TRAIN, VISION_TRAIN, augment_training_batch, perturb_normalized
from utils.config import load_config


@pytest.mark.parametrize("profile,policy", [("imu_esp32", IMU_TRAIN), ("gpu_sbc", VISION_TRAIN)])
def test_policy_is_reproducible_in_raw_domain(profile, policy):
    bundle = build_dataloaders(load_config(f"configs/ci/{profile}_ci.yaml"))
    x = bundle.datasets["train"].x[:32]
    original = x.clone()
    for name, value in policy.items():
        y = perturb_normalized(x.numpy(), bundle.standardizer, name, value, 82)
        assert np.isfinite(y).all() and y.shape == tuple(x.shape)
        assert not np.array_equal(y, x.numpy())
        if name == "timing_jitter":
            np.testing.assert_allclose(y[:, :, [0, -1]], x.numpy()[:, :, [0, -1]], atol=1e-5)
    out = augment_training_batch(x, bundle.standardizer, [42, 1, 1])
    assert torch.equal(out, augment_training_batch(x, bundle.standardizer, [42, 1, 1]))
    assert not torch.equal(out, augment_training_batch(x, bundle.standardizer, [42, 2, 1]))
    assert torch.equal(x, original)


def test_clean_floors_and_simple_tie_break():
    clean = dict(accuracy=90, macro_f1=88)
    simple = dict(name="ce", clean=clean, complexity=0, train_gflops=3, stress_f1_pct=60)
    complex_model = dict(simple, name="kd", complexity=1)
    rows = [
        dict(simple, name="bad", clean=dict(clean, accuracy=89.4), stress_f1_pct=85),
        dict(simple, name="bad2", clean=dict(clean, macro_f1=87), stress_f1_pct=90),
        dict(simple, name="blocked", eligible=False, stress_f1_pct=99),
    ]
    assert select(rows, simple, 0.5) is None
    assert select(rows + [complex_model, simple], simple, 0.5) is simple
    assert select([dict(complex_model, stress_f1_pct=61), simple], simple, 0.5)["name"] == "kd"
    with pytest.raises(ValueError):
        select([], simple, -1)


def test_screen_never_reads_test_and_reports_no_solution(tmp_path, monkeypatch):
    from eval import adaptive
    from tests.test_selection_integrity import guard_test_data

    cfg = load_config("configs/ci/imu_esp32_ci.yaml")
    cfg["target"]["latency_budget_ms"] = 1  # No timing evidence for this campaign.
    cfg["stages"]["retrain"]["epochs"] = 1
    bundle = build_dataloaders(cfg)
    guard = guard_test_data(bundle, monkeypatch)
    monkeypatch.setattr(adaptive, "build_dataloaders", lambda _: bundle)
    report = adaptive.run_screen(cfg, tmp_path / "study", 0.5)
    assert guard["reads"] == 0
    assert report["selected"] is None and report["outcome"] == "no_feasible_solution"
    assert len(report["recovery"]) == 20
    assert all(not row["eligible"] for row in report["exports"])
    assert {"minmax", "histogram", "percentile", "qat"} <= {
        row["name"] for row in report["comparisons"]
    }
    assert len(report["matched_controls"]) == 10
    costs = report["costs"]
    expected = costs["shared_base_gflops"] + sum(
        r.get("incremental_gflops", 0) for r in report["recovery"] + report["comparisons"]
    )
    assert costs["training_gflops"] == pytest.approx(expected)
    assert costs["total_training_epochs"] == 24
    assert 0 < costs["search_seconds"] < report["elapsed_seconds"]
    draws = report["plan"]["draw_plan"]
    seeds = [cell["seed"] for panel in draws.values() for cell in panel.values()]
    assert len(seeds) == len(set(seeds))
    assert all("confirmation_minus_selection_pp" in row for row in report["recovery"])
    for decision in report["decisions"].values():
        assert {"budget_unverified", "runtime_unavailable", "export_failed"}.intersection(
            decision["reasons"]
        )


def test_diagnostics_cannot_mask_abstention_or_veto_a_valid_graph(tmp_path, monkeypatch):
    from eval import adaptive

    def reject_fp(**kwargs):
        assert kwargs["fp16"]
        raise adaptive.ExportQualityError("diagnostic failed")

    real_run = adaptive.stage4.run

    def export(cfg, mgr, *args, **kwargs):
        if mgr.experiment_dir.name == "minmax":
            raise adaptive.ExportQualityError("selected artifact failed")
        if mgr.experiment_dir.name == "percentile":
            raise ImportError("missing runtime")
        return real_run(cfg, mgr, *args, **kwargs)

    monkeypatch.setattr(adaptive.stage4, "export_vision_fp_onnx", reject_fp)
    monkeypatch.setattr(adaptive.stage4, "run", export)
    cfg = load_config("configs/ci/gpu_sbc_ci.yaml")
    root = tmp_path / "vision"
    report = adaptive.run_screen(cfg, root, 0.5)
    assert report["recovery_outcome"] == "recovery_failed"
    assert report["selected"] is None
    assert report["diagnostic_failures"]["fp16"] == "diagnostic failed"
    decisions = report["decisions"]
    assert "export_failed" in decisions["minmax"]["reasons"]
    assert "runtime_unavailable" in decisions["percentile"]["reasons"]
    assert all("recovery_failed" in r["reasons"] for r in decisions.values())
    assert {row["name"] for row in report["exports"]} == {"histogram", "qat"}
    assert all(not d["eligible"] for d in decisions.values())
    assert (root / "qat" / report["plan"]["selected_artifact"]).exists()
    assert not (root / "qat" / "model_fp16.onnx").exists()


def test_rejection_reasons_and_confirmation_isolation():
    from eval.adaptive import _rejections

    assert _rejections(True, dict(feasible=True, status="estimated_feasible")) == []
    assert _rejections(False, dict(feasible=False, status="infeasible")) == [
        "recovery_failed",
        "budget_violation",
    ]
    assert _rejections(True, dict(feasible=False, status="unverified")) == ["budget_unverified"]
    row = dict(
        name="first",
        clean=dict(accuracy=90, macro_f1=85),
        complexity=0,
        train_gflops=1,
        stress_f1_pct=80,
        confirmation_f1_pct=0,
    )
    other = dict(row, name="second", stress_f1_pct=79, confirmation_f1_pct=100)
    assert select([row, other], row, 0.5) is row
    with pytest.raises(ValueError):
        select([dict(row, clean=dict(accuracy=90, macro_f1=float("nan")))], row, 0.5)
