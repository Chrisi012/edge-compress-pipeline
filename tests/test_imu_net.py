"""Unit tests for IMUNet tensor shapes, TFLM operators, MACs, and SRAM arena bounds."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, QuantStub

from models import (
    ConvBNActBlock,
    IMUNet,
    build_imu_net,
    compute_macs,
    estimate_peak_sram_bytes,
    profile_model,
)
from utils import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_TFLM_MODULES = (
    IMUNet,
    ConvBNActBlock,
    nn.ModuleList,
    nn.Conv1d,
    nn.BatchNorm1d,
    nn.ReLU6,
    nn.ReLU,
    nn.AvgPool1d,
    nn.Flatten,
    nn.Dropout,
    nn.Linear,
    QuantStub,
    DeQuantStub,
)


@pytest.mark.parametrize("batch_size", [1, 8, 64])
def test_imunet_forward_shapes(batch_size: int) -> None:
    """IMUNet must map (B, 6, 128) inputs to (B, 5) logits cleanly."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    model = build_imu_net(cfg).eval()
    x = torch.randn(batch_size, 6, 128, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (batch_size, 5)
    assert logits.dtype == torch.float32


def test_imunet_strict_tflm_operator_whitelist() -> None:
    """Every submodule must belong to the TFLM/ESP-DL supported operator whitelist."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    model = build_imu_net(cfg)

    for name, module in model.named_modules():
        if name == "":
            continue
        assert isinstance(module, ALLOWED_TFLM_MODULES), (
            f"Unsupported non-TFLM module '{name}' of type {type(module).__name__}"
        )
        assert not isinstance(module, nn.AdaptiveAvgPool1d)


def test_imunet_exact_analytical_baseline_metrics_and_esp32_bounds() -> None:
    """Verify exact analytical params, MACs, Flash, peak SRAM, and ESP32 budget bounds."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    model = build_imu_net(cfg)
    profile = profile_model(model, input_shape=(1, 6, 128))

    # Analytical baseline: [32, 64, 96], kernels=[7, 5, 3], strides=[2, 2, 2], T=128
    assert profile.total_params == 30_885
    assert profile.trainable_params == 30_885
    assert profile.weight_bytes_fp32 == 30_885 * 4
    assert profile.weight_bytes_int8_est == 31_284  # 30,496 INT8 weights + 197*4 INT32 biases
    assert profile.total_macs == 709_088
    assert profile.peak_activation_elements == 4_096
    assert profile.peak_sram_bytes_fp32 == 16_384  # 16.00 KB
    assert profile.peak_sram_bytes_int8 == 4_096  # 4.00 KB
    assert profile.peak_sram_layer == "blocks.1.conv"

    assert compute_macs(model, (1, 6, 128)) == 709_088
    sram_bytes, layer = estimate_peak_sram_bytes(model, (1, 6, 128), dtype_bytes=4)
    assert sram_bytes == 16_384
    assert layer == "blocks.1.conv"

    # Check against ESP32 hardware budget constraints
    target = cfg["target"]
    assert profile.peak_sram_kb_fp32 <= target["arena_budget_kb"]
    assert profile.peak_sram_kb_int8 <= target["arena_budget_kb"]
    assert profile.weight_kb_fp32 <= target["flash_budget_kb"]
    assert profile.weight_kb_int8_est <= target["flash_budget_kb"]


def test_imunet_pruned_channel_scaling() -> None:
    """50% structured channel reduction must shrink params, MACs, and SRAM analytically."""
    pruned_model = IMUNet(
        in_channels=6,
        num_classes=5,
        window_length=128,
        conv_channels=(16, 32, 48),
        kernel_sizes=(7, 5, 3),
        strides=(2, 2, 2),
        dropout=0.15,
        use_relu6=True,
    )
    profile = profile_model(pruned_model, input_shape=(1, 6, 128))

    assert profile.total_params == 8_277
    assert profile.total_macs == 198_896
    assert profile.peak_activation_elements == 2_048
    assert profile.peak_sram_bytes_fp32 == 8_192  # 8.00 KB (exactly half baseline)
    assert profile.peak_sram_bytes_int8 == 2_048  # 2.00 KB


def test_fuse_model_parity_and_mode_preservation() -> None:
    """Conv+BN fusion must preserve eval outputs, be idempotent, and reject train mode."""
    model = IMUNet()
    x = torch.randn(4, 6, 128, dtype=torch.float32)

    # profile_model must preserve train() and eval() modes
    model.train()
    profile_model(model, input_shape=(1, 6, 128))
    assert model.training is True

    with pytest.raises(RuntimeError, match="eval"):
        model.fuse_model()

    model.eval()
    # Populate non-trivial BN running stats so folding is non-identity
    with torch.no_grad():
        for block in model.blocks:
            block.bn.running_mean.uniform_(-0.5, 0.5)
            block.bn.running_var.uniform_(0.5, 2.0)
            block.bn.weight.uniform_(0.7, 1.3)
            block.bn.bias.uniform_(-0.2, 0.2)
        unfused_out = model(x)

    model.fuse_model()
    assert model._is_fused is True
    # Second call is a clean no-op
    model.fuse_model()
    with torch.no_grad():
        fused_out = model(x)

    assert torch.allclose(unfused_out, fused_out, atol=1e-5, rtol=1e-5)

    profile_model(model, input_shape=(1, 6, 128))
    assert model.training is False


def test_export_architecture_config_roundtrip() -> None:
    """Exported live architecture config must rebuild an identically shaped IMUNet."""
    pruned = IMUNet(conv_channels=(12, 24, 36), kernel_sizes=(7, 5, 3), strides=(2, 2, 2))
    arch_cfg = pruned.export_architecture_config()
    rebuilt = build_imu_net(arch_cfg)

    assert rebuilt.export_architecture_config() == arch_cfg
    assert profile_model(rebuilt).total_params == profile_model(pruned).total_params
    assert profile_model(rebuilt).total_macs == profile_model(pruned).total_macs
