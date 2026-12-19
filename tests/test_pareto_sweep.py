"""Unit and smoke tests for min_channels pruning guard and Pareto stress-test sweep."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import torch

from eval.pareto_sweep import run_pareto_sweep
from models import IMUNet
from utils import StageArtifactManager, load_config

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_prune_min_channels_guard_prevents_layer_collapse() -> None:
    """Extreme pruning ratios must respect min_channels even with round_to alignment."""
    model = IMUNet()
    pruned = stage1.prune_imunet(
        model=model,
        target_ratio=0.92,
        iterative_steps=2,
        round_to=2,
        min_channels=4,
        input_shape=(1, 6, 128),
    )
    channels = pruned.export_architecture_config()["conv_channels"]
    assert all(c >= 4 for c in channels)
    with torch.no_grad():
        out = pruned.eval()(torch.randn(2, 6, 128))
    assert out.shape == (2, 5)

    tiny = IMUNet(conv_channels=(8, 12, 16), kernel_sizes=(7, 5, 3), strides=(2, 2, 2))
    pruned_tiny = stage1.prune_imunet(
        model=tiny,
        target_ratio=0.85,
        iterative_steps=2,
        round_to=4,
        min_channels=4,
        input_shape=(1, 6, 128),
    )
    tiny_channels = pruned_tiny.export_architecture_config()["conv_channels"]
    assert all(c >= 4 for c in tiny_channels)
    with torch.no_grad():
        out_tiny = pruned_tiny.eval()(torch.randn(1, 6, 128))
    assert out_tiny.shape == (1, 5)


def test_pareto_sweep_reuses_baseline_and_generates_reports_and_plot(
    tmp_path: Path,
) -> None:
    """Pareto sweep must reuse base_fp32.pth, sweep ratios, and emit JSON/MD/PNG."""
    cfg: dict[str, Any] = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["experiment"]["name"] = "pareto_smoke"
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 240,
        "val": 80,
        "calibration": 64,
        "test": 120,
    }
    cfg["stages"]["train_base"]["epochs"] = 6
    cfg["stages"]["retrain"]["epochs"] = 4
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 3
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 2

    mgr = StageArtifactManager("pareto_smoke", artifacts_root=tmp_path)
    stage0.run(cfg, mgr)
    base_mtime_before = mgr.checkpoint_path("base_fp32.pth").stat().st_mtime_ns

    # The most aggressive export can exceed the QDQ step limit on some
    # CPU backends. Its rejection must also be invariant to sweep order.
    ratios = (0.50, 0.70, 0.85)
    plot_out = tmp_path / "pareto_frontier.png"
    report = run_pareto_sweep(
        cfg=cfg,
        ratios=ratios,
        round_to=2,
        min_channels=4,
        plot_path=plot_out,
    )
    base_mtime_after = mgr.checkpoint_path("base_fp32.pth").stat().st_mtime_ns
    assert base_mtime_before == base_mtime_after

    assert mgr.metrics_exists("pareto_sweep.json")
    md_path = mgr.experiment_dir / "pareto_table.md"
    assert md_path.is_file()
    assert plot_out.is_file()
    assert plot_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    saved_json = mgr.load_metrics("pareto_sweep.json")
    assert "baseline_fp32" in saved_json
    md_txt = md_path.read_text(encoding="utf-8")
    points = saved_json["points"]
    failures = saved_json["rejected_exports"]
    assert [p["target_ratio"] for p in points] == list(ratios[:len(points)])
    assert len(points) >= 2
    assert [r["target_ratio"] for r in failures] == list(ratios[len(points):])
    for failure in failures:
        assert failure["status"] == "infeasible"
        assert "parity failure" in failure["reason"]
        assert failure["reason"] in md_txt
    reversed_run = run_pareto_sweep(
        cfg=cfg, ratios=ratios[::-1], round_to=2, min_channels=4, plot_path=None
    )
    assert reversed_run["points"] == points[::-1]
    assert reversed_run["rejected_exports"] == failures[::-1]
    assert reversed_run["candidate_root"] != report["candidate_root"]
    assert reversed_run["selection"]["fronts"] == report["selection"]["fronts"]
    assert reversed_run["selection"]["selected_id"] == report["selection"]["selected_id"]
    if importlib.util.find_spec("ai_edge_litert") is None:
        assert report["selection"]["selected_id"] is None
        assert all(p["rank"] is None for p in points)
    else:
        assert Path(report["selection"]["artifact"]).is_file()

    required_keys = {
        "target_ratio",
        "channels",
        "params",
        "macs",
        "int8_tflite_flash_kb",
        "peak_sram_int8_kb",
        "pruned_only_acc_pct",
        "retrained_fp32_acc_pct",
        "int8_qat_acc_pct",
    }
    for point in points:
        assert required_keys.issubset(point)
        assert all(c >= 4 for c in point["channels"])
    for key in ("params", "macs"):
        assert points[0][key] < report["baseline_fp32"][key]
    for larger, smaller in zip(points, points[1:]):
        for key in ("params", "macs", "int8_tflite_flash_kb"):
            assert smaller[key] < larger[key]
        assert smaller["peak_sram_int8_kb"] <= larger["peak_sram_int8_kb"]

    assert "0% (FP32 Base)" in md_txt
    assert "50%" in md_txt
    assert "70%" in md_txt
    assert ("Rejected ratio 0.85" if failures else "85%") in md_txt


def test_pareto_sweep_supports_gpu_sbc_target(tmp_path: Path) -> None:
    """Pareto sweep must handle gpu_sbc 2D configs and reject unknown targets loudly."""
    import pytest

    cfg: dict[str, Any] = copy.deepcopy(load_config(REPO_ROOT / "configs" / "gpu_sbc.yaml"))
    cfg["experiment"]["name"] = "pareto_gpu_smoke"
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 160,
        "val": 40,
        "calibration": 32,
        "test": 60,
    }
    cfg["dataset"]["dataloader"]["batch_size"] = 32
    cfg["stages"]["train_base"]["epochs"] = 2
    cfg["stages"]["retrain"]["epochs"] = 2
    cfg["stages"]["quantize_qat"]["ptq"]["calibration_batches"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 2
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1

    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["target"]["name"] = "unknown_mcu"
    with pytest.raises(ValueError, match="Unsupported Pareto sweep target"):
        run_pareto_sweep(cfg=bad_cfg, ratios=(0.50,), plot_path=None)

    plot_out = tmp_path / "pareto_gpu.png"
    report = run_pareto_sweep(
        cfg=cfg,
        ratios=(0.50, 0.75),
        round_to=4,
        min_channels=8,
        plot_path=plot_out,
    )
    assert report["target"] == "gpu_sbc"
    assert len(report["points"]) == 2
    p50, p75 = report["points"]
    assert all(c >= 8 for c in p75["channels"])
    assert p75["params"] < p50["params"] < report["baseline_fp32"]["params"]
    assert p75["macs"] < p50["macs"] < report["baseline_fp32"]["macs"]
    assert "onnx_int8_qdq_kb" in p50
    assert p50["deployed_size_kb"] == p50["onnx_int8_qdq_kb"]
    assert plot_out.is_file()
    assert plot_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "ONNX INT8 (KB)" in report["markdown_table"]
