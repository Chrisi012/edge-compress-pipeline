"""Model architectures, multi-target builders, and resource estimators."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from models.imu_net import (
    ConvBNActBlock,
    IMUNet,
    build_imu_net,
    compute_conv1d_output_length,
)
from models.profiler import (
    LayerProfile,
    ModelProfile,
    compute_macs,
    count_parameters,
    estimate_peak_sram_bytes,
    profile_model,
)
from models.vision_net import (
    Conv2dBNActBlock,
    EdgeVisionNet,
    build_vision_net,
)


def build_model(
    cfg: dict[str, Any],
    arch_config: dict[str, Any] | None = None,
) -> nn.Module:
    """Unified factory dispatching between 1D MCU and 2D Edge GPU architectures."""
    model_cfg = arch_config if arch_config is not None else (cfg["model"] if "model" in cfg else cfg)
    arch = str(model_cfg.get("architecture", "imu_1d_cnn"))
    if arch == "imu_1d_cnn":
        return build_imu_net(model_cfg)
    if arch == "edge_vision_2d_cnn":
        return build_vision_net(model_cfg)
    raise ValueError(f"Unsupported model architecture '{arch}'")


__all__ = [
    "Conv2dBNActBlock",
    "ConvBNActBlock",
    "EdgeVisionNet",
    "IMUNet",
    "LayerProfile",
    "ModelProfile",
    "build_imu_net",
    "build_model",
    "build_vision_net",
    "compute_conv1d_output_length",
    "compute_macs",
    "count_parameters",
    "estimate_peak_sram_bytes",
    "profile_model",
]
