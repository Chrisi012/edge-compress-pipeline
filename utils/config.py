"""YAML configuration loading and structural validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from stages import STAGE_ORDER
from utils.hardware import validate_hardware

REQUIRED_TOP_SECTIONS: tuple[str, ...] = (
    "experiment",
    "target",
    "dataset",
    "model",
    "stages",
    "benchmark",
)
VALID_PTQ_OBSERVERS: frozenset[str] = frozenset({"minmax", "histogram", "percentile"})
VISION_DATASET_TYPES: frozenset[str] = frozenset(
    {"synthetic_vision", "vision", "real_vision", "eurosat"}
)
VALID_DATASET_TYPES: frozenset[str] = frozenset(
    {"synthetic_imu", "imu", "real_imu", "uci_har", *VISION_DATASET_TYPES}
)
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "calibration", "test")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a pipeline YAML configuration file into a Python dictionary.

    Args:
        path: Filesystem path to a YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a YAML mapping, got {type(data).__name__}")
    return data


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate required sections, stage flags, and hyperparameter ranges.

    Args:
        cfg: Parsed configuration dictionary.

    Raises:
        ValueError: If any required key is missing or contains invalid values.
    """
    for section in REQUIRED_TOP_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"Missing or invalid top-level section: '{section}'")

    exp = cfg["experiment"]
    if not exp.get("name") or not isinstance(exp["name"], str):
        raise ValueError("experiment.name must be a non-empty string")
    if not isinstance(exp.get("seed"), int) or exp["seed"] < 0:
        raise ValueError("experiment.seed must be a non-negative integer")
    if not isinstance(exp.get("deterministic", True), bool):
        raise ValueError("experiment.deterministic must be a boolean")

    target = cfg["target"]
    for key in ("name", "runtime"):
        if not target.get(key) or not isinstance(target[key], str):
            raise ValueError(f"target.{key} must be a non-empty string")
    for budget_key in ("sram_budget_kb", "arena_budget_kb", "flash_budget_kb"):
        val = target.get(budget_key)
        if not isinstance(val, (int, float)) or val <= 0:
            raise ValueError(f"target.{budget_key} must be a positive number")

    dataset = cfg["dataset"]
    for field, value in (("order_seed", exp.get("order_seed", exp["seed"])),
                         ("split_seed", dataset.get("split_seed", exp["seed"]))):
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} must be a non-negative integer")
    data_source_cfg = cfg.get("data", {})
    if not isinstance(data_source_cfg, dict):
        raise ValueError("data must be a mapping when provided")
    data_source = str(data_source_cfg.get("source", "synthetic")).lower()
    if data_source not in {"synthetic", "file"}:
        raise ValueError("data.source must be either 'synthetic' or 'file'")
    dataset_path = data_source_cfg.get("dataset_path")
    if data_source == "file" and (
        not isinstance(dataset_path, (str, Path)) or not str(dataset_path).strip()
    ):
        raise ValueError("data.dataset_path must be provided when data.source is 'file'")

    for key in ("num_channels", "num_classes"):
        val = dataset.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"dataset.{key} must be a positive integer")
    if dataset["num_classes"] < 2:
        raise ValueError("dataset.num_classes must be at least 2")

    ds_type = str(dataset.get("type", "synthetic_imu")).lower()
    if ds_type not in VALID_DATASET_TYPES:
        raise ValueError(
            f"dataset.type must be one of {sorted(VALID_DATASET_TYPES)}, got '{ds_type}'"
        )
    if ds_type in VISION_DATASET_TYPES:
        img_sz = dataset.get("image_size")
        if isinstance(img_sz, bool) or not isinstance(img_sz, int) or img_sz <= 0:
            raise ValueError("dataset.image_size must be a positive integer")
    else:
        win_len = dataset.get("window_length")
        if isinstance(win_len, bool) or not isinstance(win_len, int) or win_len <= 0:
            raise ValueError("dataset.window_length must be a positive integer")

    if "sample_rate_hz" in dataset and dataset["sample_rate_hz"] is not None:
        sample_rate = dataset["sample_rate_hz"]
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, (int, float))
            or float(sample_rate) <= 0.0
        ):
            raise ValueError("dataset.sample_rate_hz must be a positive number")

    if "class_names" in dataset and dataset["class_names"] is not None:
        class_names = dataset["class_names"]
        if (
            not isinstance(class_names, list)
            or len(class_names) != dataset["num_classes"]
            or any(not isinstance(name, str) or not name.strip() for name in class_names)
        ):
            raise ValueError(
                f"dataset.class_names must be a list of {dataset['num_classes']} "
                "non-empty strings matching dataset.num_classes"
            )

    splits = dataset.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("dataset.splits must be a mapping")
    for split_name in REQUIRED_SPLITS:
        count = splits.get(split_name)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"dataset.splits.{split_name} must be a positive integer")

    model = cfg["model"]
    arch = model.get("architecture")
    if not arch or not isinstance(arch, str):
        raise ValueError("model.architecture must be a non-empty string")
    if model.get("in_channels") != dataset["num_channels"]:
        raise ValueError(
            f"model.in_channels ({model.get('in_channels')}) must match "
            f"dataset.num_channels ({dataset['num_channels']})"
        )
    if model.get("num_classes") != dataset["num_classes"]:
        raise ValueError(
            f"model.num_classes ({model.get('num_classes')}) must match "
            f"dataset.num_classes ({dataset['num_classes']})"
        )
    if arch == "edge_vision_2d_cnn" and ds_type in VISION_DATASET_TYPES:
        if model.get("image_size") != dataset["image_size"]:
            raise ValueError(
                f"model.image_size ({model.get('image_size')}) must match "
                f"dataset.image_size ({dataset['image_size']})"
            )

    if arch in ("imu_1d_cnn", "edge_vision_2d_cnn"):
        conv_channels = model.get("conv_channels")
        kernel_sizes = model.get("kernel_sizes")
        strides = model.get("strides")
        if not (
            isinstance(conv_channels, list)
            and isinstance(kernel_sizes, list)
            and isinstance(strides, list)
            and len(conv_channels) > 0
            and len(conv_channels) == len(kernel_sizes) == len(strides)
        ):
            raise ValueError(
                f"{arch} requires non-empty conv_channels, kernel_sizes, and strides "
                "lists of equal length"
            )
        for name, seq in (
            ("conv_channels", conv_channels),
            ("kernel_sizes", kernel_sizes),
            ("strides", strides),
        ):
            if any(not isinstance(v, int) or v <= 0 for v in seq):
                raise ValueError(f"All entries in model.{name} must be positive integers")

    stages = cfg["stages"]
    for stage_name in STAGE_ORDER:
        if stage_name not in stages or not isinstance(stages[stage_name], dict):
            raise ValueError(f"Missing stage configuration: stages.{stage_name}")
        stage_cfg = stages[stage_name]
        if not isinstance(stage_cfg.get("enabled"), bool):
            raise ValueError(f"stages.{stage_name}.enabled must be a boolean")
        for fname_key in ("checkpoint_name", "metrics_name"):
            if not stage_cfg.get(fname_key) or not isinstance(stage_cfg[fname_key], str):
                raise ValueError(
                    f"stages.{stage_name}.{fname_key} must be a non-empty string"
                )

    prune_cfg = stages["prune"]
    for guard in ("protect_input_channels", "protect_output_logits"):
        if prune_cfg.get(guard, True) is not True:
            raise ValueError(f"stages.prune.{guard} must be true")
    ratio = prune_cfg.get("target_ratio")
    if not isinstance(ratio, (int, float)) or not (0.0 < float(ratio) < 0.95):
        raise ValueError("stages.prune.target_ratio must be in (0.0, 0.95)")
    steps = prune_cfg.get("iterative_steps", 1)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("stages.prune.iterative_steps must be an integer >= 1")

    kd_cfg = stages["retrain"].get("distillation", {})
    if kd_cfg:
        alpha = kd_cfg.get("alpha", 0.0)
        temp = kd_cfg.get("temperature", 1.0)
        if not isinstance(alpha, (int, float)) or not (0.0 <= float(alpha) <= 1.0):
            raise ValueError("stages.retrain.distillation.alpha must be in [0.0, 1.0]")
        if not isinstance(temp, (int, float)) or float(temp) <= 0.0:
            raise ValueError("stages.retrain.distillation.temperature must be > 0.0")

    ptq_cfg = stages["quantize_qat"].get("ptq", {})
    batches = ptq_cfg.get("calibration_batches", 4)
    if type(batches) is not int or batches < 0:
        raise ValueError("calibration_batches must be a non-negative integer (0 means all)")
    observer = ptq_cfg.get("observer", "histogram")
    if observer not in VALID_PTQ_OBSERVERS:
        raise ValueError(
            f"stages.quantize_qat.ptq.observer must be one of "
            f"{sorted(VALID_PTQ_OBSERVERS)}, got '{observer}'"
        )

    validate_hardware(cfg)

    bench = cfg["benchmark"]
    if not isinstance(bench.get("enabled"), bool):
        raise ValueError("benchmark.enabled must be a boolean")
