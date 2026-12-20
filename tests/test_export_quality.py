"""Classification quality must be checked independently of numerical tolerances."""

import importlib

import numpy as np
import pytest

from data import build_dataloaders
from eval.pareto_sweep import run_pareto_sweep
from stages.export.integrity import ParityThresholds
from stages.export.quality import ExportQualityError, ParityAudit, enforce_quality, paired_quality
from tests.test_selection_integrity import small_config
from utils.config import validate_config

stage4 = importlib.import_module("stages.4_export_edge")


def test_small_logit_flip_and_macro_loss_fail_independent_gates():
    ref = np.array([[0, 0.001], [1, 0], [1, 0]])
    candidate = ref.copy()
    candidate[0, 0] = 0.002
    q = paired_quality(ref, candidate, [1, 0, 0], step=0.001)
    assert q["max_diff_steps"] == 2 and q["per_class_disagreements"] == [0, 1]
    assert q["p99_abs_diff"] >= q["p95_abs_diff"] > q["mean_abs_diff"]
    assert q["relative_l1"] == pytest.approx(0.002 / 2.001)
    assert q["macro_f1_drop_pp"] > q["accuracy_drop_pp"] > 33
    with pytest.raises(ExportQualityError):
        enforce_quality(q, ParityThresholds(max_metric_drop_pp=100))
    with pytest.raises(ExportQualityError):
        enforce_quality(q, ParityThresholds(min_top1_agreement_pct=60, max_metric_drop_pp=40))
    assert paired_quality(ref * 0, ref, [1, 0, 0])["relative_l1"] is None
    with pytest.raises(ValueError):
        paired_quality(ref, candidate * np.nan, [1, 0, 0])


def test_validation_probes_and_required_thresholds(tmp_path):
    cfg = small_config(tmp_path)
    bundle = build_dataloaders(cfg)
    _, labels, ids = stage4._validation_probes(bundle, 15)
    ds = bundle.datasets["val"]
    assert len(set(ids)) == 15
    for label in ds.y.unique():
        selected = ds.x[np.asarray(ids)[labels == int(label)]]
        assert selected.abs().max() == ds.x[ds.y == label].abs().max()
    with pytest.raises(ValueError, match="every validation class"):
        stage4._validation_probes(bundle, 1)
    cfg["stages"]["export_edge"]["parity"].pop("min_top1_agreement_pct")
    with pytest.raises(ValueError, match="min_top1"):
        validate_config(cfg)


def test_failed_export_is_not_ranked_or_published(tmp_path):
    cfg = small_config(tmp_path)
    cfg["stages"]["export_edge"]["parity"]["onnx_qdq_max_diff_steps"] = 1e-10
    report = run_pareto_sweep(cfg, ratios=[0.5])
    assert report["selection"]["outcome"] == "no_feasible_solution"
    assert report["rejected_exports"][0]["status"] == "infeasible"
    assert not list(tmp_path.rglob("*.onnx"))


@pytest.mark.parametrize(
    "leg", ["wrapper_to_graph", "eager_to_graph", "eager_to_wrapper", "eager_to_litert"]
)
def test_failed_classification_reports_exact_leg(leg):
    audit = ParityAudit()
    q = paired_quality([[1, 0]], [[0, 1]], [0], step=1)
    audit.compare(
        "model",
        leg,
        q,
        ParityThresholds(),
        conversion=leg in ("eager_to_graph", "eager_to_wrapper"),
    )
    with pytest.raises(ExportQualityError, match=leg) as failed:
        audit.finish_artifact()
    assert failed.value.diagnostics["comparisons"]["model"][leg] == q


def test_rejection_cannot_escape_private_staging(tmp_path):
    audit = ParityAudit(tmp_path / ".tmp_export_unit")
    with pytest.raises(ValueError, match="outside"):
        audit.finish_artifact(tmp_path / "model.onnx")
