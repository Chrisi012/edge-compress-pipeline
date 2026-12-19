"""Unit tests for YAML configs, config validation, reproducibility, and artifacts."""

from __future__ import annotations

import copy
import importlib
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from models import IMUNet, build_model
from utils import (
    CHECKPOINT_SCHEMA_VERSION,
    StageArtifactManager,
    load_config,
    load_model_from_checkpoint,
    set_deterministic_seed,
    validate_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_and_validate_imu_esp32_config() -> None:
    """Active ESP32 config must load cleanly and satisfy all structural checks."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    validate_config(cfg)
    assert cfg["target"]["name"] == "esp32"
    assert cfg["model"]["architecture"] == "imu_1d_cnn"
    assert cfg["stages"]["prune"]["target_ratio"] == 0.50
    assert cfg["stages"]["quantize_qat"]["ptq"]["observer"] == "histogram"


def test_load_and_validate_gpu_sbc_config() -> None:
    """Active GPU SBC config must validate cleanly for 2D vision TensorRT/ONNX runs."""
    cfg = load_config(REPO_ROOT / "configs" / "gpu_sbc.yaml")
    validate_config(cfg)
    assert cfg["target"]["name"] == "gpu_sbc"
    assert cfg["target"]["runtime"] == "tensorrt"
    assert cfg["model"]["architecture"] == "edge_vision_2d_cnn"
    assert all(stage["enabled"] for stage in cfg["stages"].values())
    assert cfg["stages"]["export_edge"]["export_tflite_int8"] is False
    assert cfg["stages"]["export_edge"]["generate_c_array"] is False
    assert cfg["benchmark"]["enabled"] is True


def test_validate_config_rejects_malformed_configs() -> None:
    """Config validator must fail fast on invalid hyperparameters or missing sections."""
    base_cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")

    missing_section = copy.deepcopy(base_cfg)
    del missing_section["stages"]
    with pytest.raises(ValueError, match="stages"):
        validate_config(missing_section)

    bad_ratio = copy.deepcopy(base_cfg)
    bad_ratio["stages"]["prune"]["target_ratio"] = 0.99
    with pytest.raises(ValueError, match="target_ratio"):
        validate_config(bad_ratio)

    bad_alpha = copy.deepcopy(base_cfg)
    bad_alpha["stages"]["retrain"]["distillation"]["alpha"] = 1.5
    with pytest.raises(ValueError, match="alpha"):
        validate_config(bad_alpha)

    bad_observer = copy.deepcopy(base_cfg)
    bad_observer["stages"]["quantize_qat"]["ptq"]["observer"] = "l2_norm"
    with pytest.raises(ValueError, match="observer"):
        validate_config(bad_observer)

    mismatched_conv = copy.deepcopy(base_cfg)
    mismatched_conv["model"]["kernel_sizes"] = [7, 5]
    with pytest.raises(ValueError, match="equal length"):
        validate_config(mismatched_conv)

    mismatched_channels = copy.deepcopy(base_cfg)
    mismatched_channels["model"]["in_channels"] = 3
    with pytest.raises(ValueError, match="in_channels"):
        validate_config(mismatched_channels)


@pytest.mark.parametrize("profile", ["imu_esp32", "gpu_sbc"])
@pytest.mark.parametrize("guard", ["protect_input_channels", "protect_output_logits"])
def test_pruning_cannot_disable_io_guards(profile: str, guard: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / f"{profile}.yaml")
    model = build_model(cfg)
    cfg["stages"]["prune"][guard] = False
    with pytest.raises(ValueError, match=guard):
        validate_config(cfg)
    with pytest.raises(ValueError, match="must preserve"):
        importlib.import_module("stages.1_prune").prune_model(model, 0.5, **{guard: False})


def test_set_deterministic_seed_repeatability() -> None:
    """Re-seeding with the same seed must produce identical RNG sequences."""
    set_deterministic_seed(123, deterministic=True)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.randn(4)
    th_a = torch.randn(4)

    set_deterministic_seed(123, deterministic=True)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.randn(4)
    th_b = torch.randn(4)

    assert py_a == py_b
    np.testing.assert_allclose(np_a, np_b)
    assert torch.equal(th_a, th_b)


def test_artifact_manager_roundtrip_and_upstream_resolution(tmp_path: Path) -> None:
    """Artifact manager must persist schema_version/state/metrics and resolve upstream."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    mgr = StageArtifactManager(experiment_name="unit_test_exp", artifacts_root=tmp_path)

    assert mgr.resolve_previous_checkpoint("prune", cfg) is None

    dummy_state = {"weight": torch.tensor([1.0, 2.0])}
    dummy_model_cfg = {"architecture": "imu_1d_cnn", "conv_channels": [32, 64, 96]}
    mgr.save_checkpoint(
        filename=cfg["stages"]["train_base"]["checkpoint_name"],
        model_state_dict=dummy_state,
        model_config=dummy_model_cfg,
        stage="train_base",
        metrics={"test_acc": 0.95},
        seed=42,
    )
    mgr.save_metrics(
        filename=cfg["stages"]["train_base"]["metrics_name"],
        metrics={"test_acc": 0.95},
    )

    base_ckpt_name = cfg["stages"]["train_base"]["checkpoint_name"]
    base_metrics_name = cfg["stages"]["train_base"]["metrics_name"]
    pruned_ckpt_name = cfg["stages"]["prune"]["checkpoint_name"]

    loaded_ckpt = mgr.load_checkpoint(base_ckpt_name)
    loaded_metrics = mgr.load_metrics(base_metrics_name)
    assert loaded_ckpt["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert loaded_ckpt["stage"] == "train_base"
    assert loaded_ckpt["arch_config"] == dummy_model_cfg
    assert loaded_ckpt["model_config"] == dummy_model_cfg
    assert torch.equal(loaded_ckpt["model_state_dict"]["weight"], dummy_state["weight"])
    assert loaded_metrics["test_acc"] == 0.95

    # If prune and retrain were skipped/disabled, quantize_qat resolves back to base_fp32.pth
    resolved = mgr.resolve_previous_checkpoint("quantize_qat", cfg)
    assert resolved == mgr.checkpoint_path(base_ckpt_name)

    # Once pruned_model.pth exists, quantize_qat resolves to pruned_model.pth
    mgr.save_checkpoint(
        filename=pruned_ckpt_name,
        model_state_dict=dummy_state,
        model_config={"architecture": "imu_1d_cnn", "conv_channels": [16, 32, 48]},
        stage="prune",
    )
    resolved_after_prune = mgr.resolve_previous_checkpoint("quantize_qat", cfg)
    assert resolved_after_prune == mgr.checkpoint_path(pruned_ckpt_name)


def test_checkpoint_contract_rejects_mismatched_arch_config_and_bad_schema(
    tmp_path: Path,
) -> None:
    """Loading FP32 or INT8 checkpoints must fail loudly on schema or geometry mismatches."""
    mgr = StageArtifactManager(experiment_name="contract_test", artifacts_root=tmp_path)
    model = IMUNet(conv_channels=(16, 32, 48))
    arch_cfg = model.export_architecture_config()

    mgr.save_checkpoint(
        filename="pruned.pth",
        model_state_dict=model.state_dict(),
        model_config=arch_cfg,
        stage="prune",
        seed=42,
    )
    ckpt = mgr.load_checkpoint("pruned.pth")
    assert ckpt["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    rebuilt = load_model_from_checkpoint(ckpt)
    assert rebuilt.export_architecture_config()["conv_channels"] == [16, 32, 48]

    bad_schema = copy.deepcopy(ckpt)
    bad_schema["schema_version"] = "9.9"
    with pytest.raises(ValueError, match="schema_version"):
        load_model_from_checkpoint(bad_schema)

    bad_channels = copy.deepcopy(ckpt)
    bad_channels["arch_config"]["conv_channels"] = [32, 64, 96]
    with pytest.raises(ValueError, match="channel geometry mismatch"):
        load_model_from_checkpoint(bad_channels)

    bad_in = copy.deepcopy(ckpt)
    bad_in["arch_config"]["in_channels"] = 3
    with pytest.raises(ValueError, match="channel geometry mismatch"):
        load_model_from_checkpoint(bad_in)

    # Verify contract enforcement for INT8 quantized checkpoints as well
    stage3 = importlib.import_module("stages.3_quantize_qat")
    calib_loader = [(torch.randn(4, 6, 128), torch.zeros(4, dtype=torch.long))]
    int8_model = stage3.calibrate_ptq(
        model, calib_loader, observer_type="minmax", calibration_batches=1, backend="qnnpack"
    )
    mgr.save_checkpoint(
        filename="quantized.pth",
        model_state_dict=int8_model.state_dict(),
        model_config=arch_cfg,
        stage="quantize_qat",
        extra={"backend": "qnnpack", "observer": "minmax",
               "quant_params": stage3.extract_quant_params(int8_model),
               "folded_fp32_state_dict": stage3.extract_folded_fp32_state_dict(int8_model)},
    )
    q_ckpt = mgr.load_checkpoint("quantized.pth")
    bad_q_cls = {**q_ckpt, "arch_config": {**arch_cfg, "num_classes": 7}}
    with pytest.raises(ValueError, match="classifier geometry mismatch"):
        stage3.load_quantized_model_from_checkpoint(bad_q_cls)
