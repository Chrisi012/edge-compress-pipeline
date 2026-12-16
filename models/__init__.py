"""Model architectures and MCU resource estimators."""

from models.imu_net import (
    ConvBNActBlock,
    IMUNet,
    LayerProfile,
    ModelProfile,
    build_imu_net,
    compute_conv1d_output_length,
    compute_macs,
    count_parameters,
    estimate_peak_sram_bytes,
    profile_model,
)

__all__ = [
    "ConvBNActBlock",
    "IMUNet",
    "LayerProfile",
    "ModelProfile",
    "build_imu_net",
    "compute_conv1d_output_length",
    "compute_macs",
    "count_parameters",
    "estimate_peak_sram_bytes",
    "profile_model",
]
