"""Physical and analytical channel geometry must agree."""

import importlib

import pytest

from models import IMUNet, build_model, profile_model
from utils.config import _compute_expected_deployed_channels, load_config, validate_config

prune = importlib.import_module("stages.1_prune")


def test_survivors_aligned_even_when_floor_and_initial_width_are_not():
    widths = [10, 14, 18]
    model = IMUNet(conv_channels=widths, kernel_sizes=(7, 5, 3), strides=(2, 2, 2))
    options = dict(round_to=4, min_channels=5, target_ratio=0.8)
    actual = prune.prune_model(model, **options).export_architecture_config()
    assert (
        actual["conv_channels"] == _compute_expected_deployed_channels(widths, options) == [8] * 3
    )


def test_impossible_floor_is_rejected():
    with pytest.raises(ValueError, match="min_channels"):
        _compute_expected_deployed_channels([6], dict(target_ratio=0.5, min_channels=5, round_to=4))


@pytest.mark.parametrize("target", ["imu_esp32", "gpu_sbc"])
def test_profile_agrees_with_folded_shapes(target):
    cfg = load_config(f"configs/ci/{target}_ci.yaml")
    arch = cfg["model"]
    widths = _compute_expected_deployed_channels(arch["conv_channels"], cfg["stages"]["prune"])
    model = build_model(dict(arch, conv_channels=widths))
    n = arch.get("image_size", arch.get("window_length"))
    dims = 1 if target == "imu_esp32" else 2
    profile = profile_model(model, (1, arch["in_channels"], *([n] * dims)))
    model.eval().fuse_model()
    expected = sum(p.numel() * (4 if p.ndim == 1 else 1) for p in model.parameters())
    assert profile.weight_bytes_int8_est == expected
    assert profile.folded_params == sum(p.numel() for p in model.parameters())
    macs = model.classifier.weight.numel()
    for block in model.blocks:
        step = block.conv.stride[0]
        n = (n + step - 1) // step
        macs += block.conv.weight.numel() * n**dims
    assert profile.total_macs == macs
    cfg["target"]["mac_budget"] = macs
    validate_config(cfg)
    cfg["target"]["mac_budget"] -= 1
    with pytest.raises(ValueError, match="mac_budget"):
        validate_config(cfg)
