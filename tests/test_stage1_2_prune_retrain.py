"""Unit and integration tests for Stage 1 structured pruning and Stage 2 KD recovery."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from data import build_imu_dataloaders
from utils import StageArtifactManager, load_config, load_imunet_from_checkpoint

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")
stage2 = importlib.import_module("stages.2_retrain")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fast_cfg(tmp_path: Path, exp_name: str, target_ratio: float = 0.50) -> dict[str, Any]:
    """Create a fast test config for Stage 0 -> Stage 1 -> Stage 2 verification."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["experiment"]["name"] = exp_name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 300,
        "val": 100,
        "calibration": 64,
        "test": 150,
    }
    cfg["stages"]["train_base"]["epochs"] = 8
    cfg["stages"]["prune"]["target_ratio"] = target_ratio
    cfg["stages"]["prune"]["iterative_steps"] = 2
    cfg["stages"]["retrain"]["epochs"] = 6
    return cfg


@pytest.mark.parametrize("target_ratio", [0.50, 0.80])
def test_stage1_physical_channel_pruning_and_checkpoint_reload(
    tmp_path: Path,
    target_ratio: float,
) -> None:
    """Stage 1 must physically shrink Conv/BN/Linear tensors and preserve I/O dimensions."""
    cfg = _fast_cfg(tmp_path, exp_name=f"prune_{int(target_ratio * 100)}", target_ratio=target_ratio)
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    bundle = build_imu_dataloaders(cfg)

    base_metrics = stage0.run(cfg, mgr, data_bundle=bundle)
    prune_metrics = stage1.run(cfg, mgr, data_bundle=bundle)

    assert mgr.checkpoint_exists("pruned_model.pth")
    assert mgr.metrics_exists("prune_metrics.json")

    pruned_channels = prune_metrics["after_channels"]
    assert len(pruned_channels) == 3
    assert all(c_new < c_old for c_new, c_old in zip(pruned_channels, [32, 64, 96]))
    if target_ratio == 0.50:
        assert pruned_channels == [16, 32, 48]
    elif target_ratio == 0.80:
        assert all(c_new <= 20 for c_new in pruned_channels)

    assert prune_metrics["total_params"] < base_metrics["total_params"]
    assert prune_metrics["total_macs"] < base_metrics["total_macs"]
    assert prune_metrics["peak_sram_kb_fp32"] < base_metrics["peak_sram_kb_fp32"]
    assert prune_metrics["param_reduction_pct"] > 50.0
    assert prune_metrics["mac_reduction_pct"] > 50.0

    ckpt = mgr.load_checkpoint("pruned_model.pth")
    assert ckpt["arch_config"]["conv_channels"] == pruned_channels
    reloaded = load_imunet_from_checkpoint(ckpt).eval()

    # Input sensor channels (6) and output class logits (5) must remain protected
    assert reloaded.blocks[0].conv.in_channels == 6
    assert reloaded.classifier.out_features == 5
    # Verify physical tensor shapes match narrowed widths (not zero-masking)
    assert reloaded.blocks[0].conv.weight.shape == (pruned_channels[0], 6, 7)
    assert reloaded.blocks[1].conv.weight.shape == (pruned_channels[1], pruned_channels[0], 5)
    assert reloaded.blocks[2].conv.weight.shape == (pruned_channels[2], pruned_channels[1], 3)
    assert reloaded.classifier.weight.shape == (5, pruned_channels[2])

    with torch.no_grad():
        logits = reloaded(torch.randn(3, 6, 128))
    assert logits.shape == (3, 5)


def test_compute_kd_loss_mathematical_properties() -> None:
    """Verify CE fallback when alpha=0 and zero KL divergence on matching logits."""
    student_logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 1.5, -0.3]], requires_grad=True)
    teacher_logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 1.5, -0.3]])
    targets = torch.tensor([0, 1])

    loss_ce_only, parts_ce = stage2.compute_kd_loss(
        student_logits, targets, teacher_logits=teacher_logits, alpha=0.0, temperature=4.0
    )
    expected_ce = F.cross_entropy(student_logits, targets)
    assert torch.allclose(loss_ce_only, expected_ce, atol=1e-6)
    assert parts_ce["kl_loss"] == 0.0

    loss_same, parts_same = stage2.compute_kd_loss(
        student_logits, targets, teacher_logits=teacher_logits, alpha=0.5, temperature=4.0
    )
    assert parts_same["kl_loss"] == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(loss_same, 0.5 * expected_ce, atol=1e-6)

    loss_same.backward()
    assert student_logits.grad is not None


@pytest.mark.parametrize("kd_enabled", [True, False])
def test_stage2_recovery_training_preserves_pruned_arch_and_teacher(
    tmp_path: Path,
    kd_enabled: bool,
) -> None:
    """Stage 2 must fine-tune the narrowed student, preserve arch_config, and freeze teacher."""
    cfg = _fast_cfg(tmp_path, exp_name=f"retrain_kd_{kd_enabled}", target_ratio=0.50)
    cfg["stages"]["retrain"]["distillation"]["enabled"] = kd_enabled
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    bundle = build_imu_dataloaders(cfg)

    stage0.run(cfg, mgr, data_bundle=bundle)
    teacher_sd_before = {
        k: v.clone()
        for k, v in mgr.load_checkpoint("base_fp32.pth")["model_state_dict"].items()
    }
    prune_metrics = stage1.run(cfg, mgr, data_bundle=bundle)
    retrain_metrics = stage2.run(cfg, mgr, data_bundle=bundle)

    assert mgr.checkpoint_exists("retrained_model.pth")
    assert mgr.metrics_exists("retrain_metrics.json")
    assert retrain_metrics["distillation_enabled"] is kd_enabled
    assert retrain_metrics["arch_config"]["conv_channels"] == prune_metrics["after_channels"]
    assert retrain_metrics["total_params"] == prune_metrics["total_params"]
    assert retrain_metrics["total_macs"] == prune_metrics["total_macs"]
    assert retrain_metrics["best_val_accuracy"] >= 0.80

    # Reload via arch_config cleanly
    reloaded = load_imunet_from_checkpoint(mgr.load_checkpoint("retrained_model.pth")).eval()
    assert reloaded.export_architecture_config()["conv_channels"] == prune_metrics["after_channels"]

    # Teacher weights on disk remain identical
    teacher_sd_after = mgr.load_checkpoint("base_fp32.pth")["model_state_dict"]
    for k in teacher_sd_before:
        assert torch.equal(teacher_sd_before[k], teacher_sd_after[k])

    # Disabled retrain skips computation cleanly
    cfg_skip = copy.deepcopy(cfg)
    cfg_skip["stages"]["retrain"]["enabled"] = False
    mtime_before = mgr.checkpoint_path("retrained_model.pth").stat().st_mtime_ns
    resumed = stage2.run(cfg_skip, mgr, data_bundle=bundle)
    mtime_after = mgr.checkpoint_path("retrained_model.pth").stat().st_mtime_ns
    assert mtime_before == mtime_after
    assert resumed["best_val_accuracy"] == retrain_metrics["best_val_accuracy"]
