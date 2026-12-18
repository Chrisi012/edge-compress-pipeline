"""Unit and smoke tests for Stage 0 deterministic FP32 base training."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import pytest
import torch

from utils import StageArtifactManager, load_config, load_imunet_from_checkpoint

stage0 = importlib.import_module("stages.0_train_base")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fast_stage0_cfg(tmp_path: Path, exp_name: str = "stage0_smoke") -> dict[str, Any]:
    """Return a compact, fast-running copy of imu_esp32.yaml for unit tests."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["experiment"]["name"] = exp_name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 300,
        "val": 100,
        "calibration": 64,
        "test": 150,
    }
    cfg["stages"]["train_base"]["epochs"] = 8
    return cfg


def test_stage0_trains_saves_arch_config_and_reloads_cleanly(tmp_path: Path) -> None:
    """Stage 0 must train IMUNet, persist base_fp32.pth/base_metrics.json, and reload."""
    cfg = _fast_stage0_cfg(tmp_path, exp_name="stage0_smoke_a")
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)

    metrics = stage0.run(cfg, mgr)

    ckpt_path = mgr.checkpoint_path("base_fp32.pth")
    metrics_path = mgr.metrics_path("base_metrics.json")
    assert ckpt_path.is_file()
    assert metrics_path.is_file()
    assert metrics["best_val_accuracy"] > 0.75
    assert metrics["total_params"] == 30_885
    assert metrics["total_macs"] == 709_088

    ckpt = mgr.load_checkpoint("base_fp32.pth")
    assert ckpt["arch_config"]["conv_channels"] == [32, 64, 96]
    assert ckpt["model_config"] == ckpt["arch_config"]

    reloaded = load_imunet_from_checkpoint(ckpt).eval()
    x = torch.randn(2, 6, 128)
    with torch.no_grad():
        out = reloaded(x)
    assert out.shape == (2, 5)


def test_stage0_training_is_deterministic_across_runs(tmp_path: Path) -> None:
    """Two Stage 0 runs with identical seed must produce identical weights and metrics."""
    cfg_a = _fast_stage0_cfg(tmp_path, exp_name="stage0_det_a")
    cfg_b = _fast_stage0_cfg(tmp_path, exp_name="stage0_det_b")
    mgr_a = StageArtifactManager("stage0_det_a", artifacts_root=tmp_path)
    mgr_b = StageArtifactManager("stage0_det_b", artifacts_root=tmp_path)

    metrics_a = stage0.run(cfg_a, mgr_a)
    metrics_b = stage0.run(cfg_b, mgr_b)

    assert metrics_a["best_val_accuracy"] == metrics_b["best_val_accuracy"]
    assert metrics_a["best_epoch"] == metrics_b["best_epoch"]

    sd_a = mgr_a.load_checkpoint("base_fp32.pth")["model_state_dict"]
    sd_b = mgr_b.load_checkpoint("base_fp32.pth")["model_state_dict"]
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), f"Mismatch in parameter {key}"


def test_stage0_disabled_loads_existing_checkpoint_without_retraining(tmp_path: Path) -> None:
    """When train_base.enabled is false, Stage 0 loads existing weights or fails if missing."""
    cfg = _fast_stage0_cfg(tmp_path, exp_name="stage0_skip")
    mgr = StageArtifactManager("stage0_skip", artifacts_root=tmp_path)

    cfg_disabled = copy.deepcopy(cfg)
    cfg_disabled["stages"]["train_base"]["enabled"] = False
    with pytest.raises(FileNotFoundError, match="base_fp32.pth"):
        stage0.run(cfg_disabled, mgr)

    initial_metrics = stage0.run(cfg, mgr)
    ckpt_mtime_before = mgr.checkpoint_path("base_fp32.pth").stat().st_mtime_ns

    resumed_metrics = stage0.run(cfg_disabled, mgr)
    ckpt_mtime_after = mgr.checkpoint_path("base_fp32.pth").stat().st_mtime_ns

    assert ckpt_mtime_before == ckpt_mtime_after
    assert resumed_metrics["best_val_accuracy"] == initial_metrics["best_val_accuracy"]
