"""Unit and integration tests for Macro-F1, per-class metrics, and confusion matrix diagnostics."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from data import build_dataloaders
from models import IMUNet
from utils import StageArtifactManager, load_config

benchmark = importlib.import_module("eval.benchmark")

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_compute_classification_metrics_exact_values() -> None:
    """Verify exact Confusion Matrix, Accuracy, Per-Class P/R/F1, and Macro-F1."""
    # Ground-truth counts: c0=4, c1=3, c2=2 (N=9)
    # CM rows: c0=[3, 1, 0], c1=[1, 1, 1], c2=[0, 0, 2]; cols=[4, 2, 3]
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 1, 1, 0, 2, 2, 2], dtype=np.int64)
    names = ["idle", "walk", "run"]

    result = benchmark.compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=3,
        class_names=names,
    )

    assert result["total_samples"] == 9
    assert result["class_names"] == names
    assert result["confusion_matrix"] == [
        [3, 1, 0],
        [1, 1, 1],
        [0, 0, 2],
    ]
    assert result["accuracy"] == pytest.approx(6.0 / 9.0, rel=1e-9)
    assert result["macro_f1"] == pytest.approx(0.65, rel=1e-9)

    per_class = result["per_class"]
    assert per_class["idle"]["precision"] == pytest.approx(0.75, rel=1e-9)
    assert per_class["idle"]["recall"] == pytest.approx(0.75, rel=1e-9)
    assert per_class["idle"]["f1"] == pytest.approx(0.75, rel=1e-9)
    assert per_class["idle"]["support"] == 4

    assert per_class["walk"]["precision"] == pytest.approx(0.50, rel=1e-9)
    assert per_class["walk"]["recall"] == pytest.approx(1.0 / 3.0, rel=1e-9)
    assert per_class["walk"]["f1"] == pytest.approx(0.40, rel=1e-9)
    assert per_class["walk"]["support"] == 3

    assert per_class["run"]["precision"] == pytest.approx(2.0 / 3.0, rel=1e-9)
    assert per_class["run"]["recall"] == pytest.approx(1.0, rel=1e-9)
    assert per_class["run"]["f1"] == pytest.approx(0.80, rel=1e-9)
    assert per_class["run"]["support"] == 2


def test_compute_classification_metrics_zero_division_and_validation() -> None:
    """Zero-support and zero-prediction classes must return 0.0 without NaNs."""
    y_true = [0, 0, 1]
    y_pred = [0, 2, 2]
    result = benchmark.compute_classification_metrics(y_true, y_pred, num_classes=4)

    assert result["accuracy"] == pytest.approx(1.0 / 3.0, rel=1e-9)
    assert result["per_class"]["class_0"]["f1"] == pytest.approx(2.0 / 3.0, rel=1e-9)
    for absent_cls in ("class_1", "class_2", "class_3"):
        stats = result["per_class"][absent_cls]
        assert stats["precision"] == 0.0
        assert stats["recall"] == 0.0
        assert stats["f1"] == 0.0
    assert result["macro_f1"] == pytest.approx((2.0 / 3.0) / 4.0, rel=1e-9)

    with pytest.raises(ValueError, match="num_classes"):
        benchmark.compute_classification_metrics([0, 1], [0, 1], num_classes=1)
    with pytest.raises(ValueError, match="equal length"):
        benchmark.compute_classification_metrics([], [], num_classes=2)
    with pytest.raises(ValueError, match="equal length"):
        benchmark.compute_classification_metrics([0, 1], [0], num_classes=2)
    with pytest.raises(ValueError, match="class indices"):
        benchmark.compute_classification_metrics([0, 2], [0, 1], num_classes=2)
    with pytest.raises(ValueError, match="class_names"):
        benchmark.compute_classification_metrics([0, 1], [0, 1], num_classes=2, class_names=["only_one"])


def test_benchmark_run_logs_diagnostics_json_and_markdown(tmp_path: Path) -> None:
    """benchmark.run must preserve existing JSON fields and emit Macro-F1 + Confusion Matrix."""
    cfg: dict[str, Any] = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["experiment"]["name"] = "diag_unit_exp"
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 100,
        "val": 40,
        "calibration": 25,
        "test": 60,
    }
    cfg["benchmark"]["warmup_runs"] = 1
    cfg["benchmark"]["timed_runs"] = 3

    bundle = build_dataloaders(cfg)
    model = IMUNet(
        in_channels=6,
        num_classes=5,
        window_length=128,
        conv_channels=(16, 32, 48),
        kernel_sizes=(7, 5, 3),
        strides=(2, 2, 2),
    )
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    mgr.bind_run(cfg, bundle)
    mgr.save_checkpoint(
        filename=cfg["stages"]["train_base"]["checkpoint_name"],
        model_state_dict=model.state_dict(),
        model_config=model.export_architecture_config(),
        stage="train_base",
        seed=42,
        extra={"standardizer": bundle.standardizer.to_dict()},
    )

    report = benchmark.run(cfg, mgr, data_bundle=bundle)
    saved = mgr.load_metrics("benchmark_report.json")
    md_text = (mgr.experiment_dir / "benchmark_table.md").read_text(encoding="utf-8")

    assert saved["experiment"] == "diag_unit_exp"
    assert saved["class_names"] == list(cfg["dataset"]["class_names"])
    assert len(saved["stages"]) == 1

    rec = report["stages"][0]
    for legacy_key in (
        "stage",
        "stage_key",
        "runtime",
        "channels",
        "params",
        "disk_flash_kb",
        "disk_size_mb",
        "size_source",
        "ckpt_disk_kb",
        "weight_flash_kb",
        "macs",
        "peak_sram_kb",
        "test_accuracy_pct",
        "cpu_latency_ms",
        "cpu_latency_p95_ms",
    ):
        assert legacy_key in rec

    assert 0.0 <= rec["accuracy"] <= 1.0
    assert rec["test_accuracy_pct"] == pytest.approx(round(100.0 * rec["accuracy"], 2))
    assert 0.0 <= rec["macro_f1"] <= 1.0
    assert rec["macro_f1_pct"] == pytest.approx(round(100.0 * rec["macro_f1"], 2))
    assert list(rec["per_class"].keys()) == list(cfg["dataset"]["class_names"])

    cm = np.asarray(rec["confusion_matrix"], dtype=np.int64)
    assert cm.shape == (5, 5)
    assert int(cm.sum()) == len(bundle.datasets["test"])
    for idx, cls_name in enumerate(cfg["dataset"]["class_names"]):
        assert rec["per_class"][cls_name]["support"] == int(cm[idx].sum())

    assert "Macro-F1 (%)" in md_text
    assert "## Classification Diagnostics" in md_text
    assert "Precision" in md_text
    assert "Recall" in md_text
    assert "**Confusion Matrix**" in md_text
    assert "True \\ Pred" in md_text


def test_evaluate_onnx_classifier_returns_diagnostics(tmp_path: Path) -> None:
    """evaluate_onnx_classifier must report macro_f1, per_class, and confusion_matrix."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["dataset"]["splits"] = {"train": 50, "val": 20, "calibration": 20, "test": 30}
    bundle = build_dataloaders(cfg)

    model = IMUNet(conv_channels=(8, 16, 24)).eval()
    onnx_path = tmp_path / "tiny_imu.onnx"
    dummy = torch.randn(1, 6, 128, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["imu_window"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    diag = benchmark.evaluate_onnx_classifier(
        onnx_path,
        bundle.test_loader,
        num_classes=5,
        class_names=cfg["dataset"]["class_names"],
    )
    assert diag["total_samples"] == 30.0
    assert 0.0 <= diag["macro_f1"] <= 1.0
    assert np.asarray(diag["confusion_matrix"]).shape == (5, 5)
    assert list(diag["per_class"].keys()) == list(cfg["dataset"]["class_names"])
