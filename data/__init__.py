"""Dataset and multi-target DataLoader builders for edge compression experiments."""

from __future__ import annotations

from typing import Any

from data.imu_dataset import (
    CHANNEL_NAMES,
    DEFAULT_CLASS_NAMES,
    ChannelStandardizer,
    IMUDataBundle,
    IMUWindowDataset,
    RealIMUDatasetLoader,
    SyntheticIMUGenerator,
    build_imu_dataloaders,
    load_imu_from_csv_or_npz,
    subject_wise_split,
    verify_imu_split_integrity,
)
from data.vision_dataset import (
    DEFAULT_VISION_CLASS_NAMES,
    EUROSAT_CLASS_NAMES,
    IMAGE_CHANNEL_NAMES,
    ImageChannelStandardizer,
    RealVisionDatasetLoader,
    SyntheticVisionGenerator,
    VisionDataBundle,
    VisionTensorDataset,
    build_vision_dataloaders,
    compute_dhash64,
    detect_vision_duplicates,
    group_stratified_vision_split,
    load_vision_from_npz_or_folder,
    load_vision_geo_groups,
    merge_group_labels,
    stratified_vision_split,
)

IMU_DATASET_TYPES: frozenset[str] = frozenset(
    {"synthetic_imu", "imu", "real_imu", "uci_har"}
)
VISION_DATASET_TYPES: frozenset[str] = frozenset(
    {"synthetic_vision", "vision", "real_vision", "eurosat"}
)


def build_dataloaders(cfg: dict[str, Any]) -> IMUDataBundle | VisionDataBundle:
    """Unified factory dispatching between 1D IMU and 2D Vision DataLoaders."""
    ds_type = str(cfg["dataset"].get("type", "synthetic_imu")).lower()
    if ds_type in IMU_DATASET_TYPES:
        return build_imu_dataloaders(cfg)
    if ds_type in VISION_DATASET_TYPES:
        return build_vision_dataloaders(cfg)
    raise ValueError(f"Unsupported dataset.type '{ds_type}'")


__all__ = [
    "CHANNEL_NAMES",
    "DEFAULT_CLASS_NAMES",
    "DEFAULT_VISION_CLASS_NAMES",
    "EUROSAT_CLASS_NAMES",
    "IMAGE_CHANNEL_NAMES",
    "IMU_DATASET_TYPES",
    "VISION_DATASET_TYPES",
    "ChannelStandardizer",
    "IMUDataBundle",
    "IMUWindowDataset",
    "ImageChannelStandardizer",
    "RealIMUDatasetLoader",
    "RealVisionDatasetLoader",
    "SyntheticIMUGenerator",
    "SyntheticVisionGenerator",
    "VisionDataBundle",
    "VisionTensorDataset",
    "build_dataloaders",
    "build_imu_dataloaders",
    "build_vision_dataloaders",
    "compute_dhash64",
    "detect_vision_duplicates",
    "group_stratified_vision_split",
    "load_imu_from_csv_or_npz",
    "load_vision_from_npz_or_folder",
    "load_vision_geo_groups",
    "merge_group_labels",
    "stratified_vision_split",
    "subject_wise_split",
    "verify_imu_split_integrity",
]
