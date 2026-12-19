"""YAML configuration loading and strict structural, physical, and security validation."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stages import STAGE_ORDER
from utils.artifacts import validate_artifact_filename, validate_experiment_subpath
from utils.hardware import validate_hardware

REQUIRED_TOP_SECTIONS: tuple[str, ...] = (
    "experiment",
    "target",
    "dataset",
    "model",
    "stages",
    "benchmark",
)
VALID_TARGETS: frozenset[str] = frozenset({"esp32", "gpu_sbc"})
VALID_TARGET_RUNTIMES: dict[str, frozenset[str]] = {
    "esp32": frozenset({"tflm", "esp_dl", "esp-dl"}),
    "gpu_sbc": frozenset({"tensorrt", "onnxruntime"}),
}
VALID_PTQ_OBSERVERS: frozenset[str] = frozenset({"minmax", "histogram", "percentile"})
VALID_QUANT_BACKENDS: frozenset[str] = frozenset({"qnnpack", "fbgemm", "x86", "onednn"})
VALID_PRUNE_METHODS: frozenset[str] = frozenset({"structured_l1", "structured_l2"})
VALID_PARITY_KEYS: frozenset[str] = frozenset(
    {
        "onnx_fp32_max_abs_diff",
        "onnx_fp16_max_abs_diff",
        "onnx_qdq_max_diff_steps",
        "tflite_max_diff_steps",
        "tflite_max_mean_diff_steps",
        "min_top1_agreement_pct",
        "min_fp_top1_agreement_pct",
        "max_metric_drop_pp",
        "eval_samples",
    }
)
VISION_DATASET_TYPES: frozenset[str] = frozenset(
    {"synthetic_vision", "vision", "real_vision", "eurosat"}
)
IMU_DATASET_TYPES: frozenset[str] = frozenset({"synthetic_imu", "imu", "real_imu", "uci_har"})
VALID_DATASET_TYPES: frozenset[str] = frozenset({*IMU_DATASET_TYPES, *VISION_DATASET_TYPES})
VALID_IMU_SPLIT_POLICIES: frozenset[str] = frozenset(
    {"subject_wise", "official_subject_holdout"}
)
VALID_VISION_SPLIT_POLICIES: frozenset[str] = frozenset(
    {"stratified", "geographic_or_deduplicated", "geographic_strict"}
)
VALID_ARCHITECTURES: frozenset[str] = frozenset({"imu_1d_cnn", "edge_vision_2d_cnn"})
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "calibration", "test")
_C_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEVICE_RE = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")
_C_KEYWORDS: frozenset[str] = frozenset(
    {
        "alignas",
        "auto",
        "bool",
        "break",
        "case",
        "char",
        "class",
        "const",
        "constexpr",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "false",
        "float",
        "for",
        "if",
        "inline",
        "int",
        "long",
        "namespace",
        "nullptr",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "struct",
        "switch",
        "true",
        "unsigned",
        "void",
        "volatile",
        "while",
    }
)


def _is_strict_int(value: Any) -> bool:
    """Return True iff ``value`` is a non-boolean integer."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Return True iff ``value`` is a non-boolean finite int or float."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_sensor_axes(axes: Any) -> None:
    """Verify ``dataset.sensor_axes`` defines a right-handed 3D axis permutation."""
    if (
        not isinstance(axes, list)
        or len(axes) != 3
        or any(not _is_strict_int(a) for a in axes)
        or sorted(abs(int(a)) for a in axes) != [1, 2, 3]
    ):
        raise ValueError("dataset.sensor_axes must be a signed permutation of [1, 2, 3]")
    rotation = np.eye(3)[np.abs(axes) - 1] * np.sign(axes)[:, None]
    if float(np.linalg.det(rotation)) < 0.0:
        raise ValueError("dataset.sensor_axes must define a right-handed orientation")


def _compute_expected_deployed_channels(
    conv_channels: list[int],
    prune_cfg: dict[str, Any],
) -> list[int]:
    """Compute post-pruning channel widths matching Stage 1 min_channels & round_to guards."""
    if not bool(prune_cfg.get("enabled", True)):
        return list(conv_channels)
    ratio = float(prune_cfg["target_ratio"])
    round_unit = int(prune_cfg.get("round_to", 4))
    min_ch = int(prune_cfg.get("min_channels", 4))
    floor = ((min_ch + round_unit - 1) // round_unit) * round_unit
    if any(c < floor for c in conv_channels):
        raise ValueError(f"Cannot satisfy min_channels={min_ch} and round_to={round_unit}")
    # Match DepGraph's downward rounding of survivors, never of removed channels.
    remaining = 1 - Fraction(str(ratio))
    return [max(floor, int(c * remaining) // round_unit * round_unit) for c in conv_channels]


def _validate_analytical_shape_and_budgets(cfg: dict[str, Any], *, search: bool = False) -> None:
    """Reject collapsing receptive fields and models exceeding target hardware budgets."""
    model = cfg["model"]
    target = cfg["target"]
    stages = cfg["stages"]

    arch = str(model["architecture"])
    in_ch = int(model["in_channels"])
    num_classes = int(model["num_classes"])
    conv_channels = [int(c) for c in model["conv_channels"]]
    kernel_sizes = [int(k) for k in model["kernel_sizes"]]
    strides = [int(s) for s in model["strides"]]

    cur_dim = int(model["image_size"] if arch == "edge_vision_2d_cnn" else model["window_length"])
    dim_label = "spatial" if arch == "edge_vision_2d_cnn" else "temporal"
    for idx, (k_size, stride) in enumerate(zip(kernel_sizes, strides)):
        pad = k_size // 2
        cur_dim = (cur_dim + 2 * pad - (k_size - 1) - 1) // stride + 1
        if cur_dim < 1:
            raise ValueError(
                f"Model {dim_label} dimension collapsed (<1) at block {idx} "
                f"(kernel_size={k_size}, stride={stride})"
            )

    deployed_channels = _compute_expected_deployed_channels(conv_channels, stages["prune"])
    is_int8_deployed = bool(stages["quantize_qat"].get("enabled", True))
    dtype_bytes = int(target.get("dtype_bytes_int8", 1)) if is_int8_deployed else int(
        target.get("dtype_bytes_fp32", 4)
    )

    cur_dim = int(model["image_size"] if arch == "edge_vision_2d_cnn" else model["window_length"])
    prev_c = in_ch
    peak_elems = 0
    weight_bytes = 0
    macs = 0

    for c_out, k_size, stride in zip(deployed_channels, kernel_sizes, strides):
        pad = k_size // 2
        next_dim = (cur_dim + 2 * pad - (k_size - 1) - 1) // stride + 1
        if arch == "edge_vision_2d_cnn":
            in_elems = prev_c * cur_dim * cur_dim
            out_elems = c_out * next_dim * next_dim
            conv_weights = c_out * prev_c * k_size * k_size
        else:
            in_elems = prev_c * cur_dim
            out_elems = c_out * next_dim
            conv_weights = c_out * prev_c * k_size
        macs += conv_weights * (out_elems // c_out)
        peak_elems = max(peak_elems, in_elems + out_elems)
        if is_int8_deployed:
            weight_bytes += conv_weights + c_out * 4
        else:
            weight_bytes += (conv_weights + 2 * c_out) * 4
        prev_c = c_out
        cur_dim = next_dim

    pool_in = prev_c * cur_dim * cur_dim if arch == "edge_vision_2d_cnn" else prev_c * cur_dim
    peak_elems = max(peak_elems, pool_in + prev_c)
    peak_elems = max(peak_elems, prev_c + num_classes)

    cls_weights = prev_c * num_classes
    if is_int8_deployed:
        weight_bytes += cls_weights + num_classes * 4
    else:
        weight_bytes += (cls_weights + num_classes) * 4

    deployed_arena_kb = (peak_elems * dtype_bytes) / 1024.0
    deployed_flash_kb = weight_bytes / 1024.0
    arena_budget = float(target["arena_budget_kb"])
    flash_budget = float(target["flash_budget_kb"])

    if search:
        # A pruned candidate may fit even if the full-width training model doesn't.
        return
    macs += cls_weights
    if "mac_budget" in target and macs > target["mac_budget"]:
        raise ValueError(f"Configured deployment ({macs} MACs) exceeds target.mac_budget")
    if deployed_arena_kb > arena_budget:
        raise ValueError(
            f"Configured deployed activation footprint ({deployed_arena_kb:.2f} KB) "
            f"exceeds target.arena_budget_kb ({arena_budget:.2f} KB)"
        )
    if deployed_flash_kb > flash_budget:
        raise ValueError(
            f"Configured deployed weight footprint ({deployed_flash_kb:.2f} KB) "
            f"exceeds target.flash_budget_kb ({flash_budget:.2f} KB)"
        )


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a pipeline YAML configuration file into a Python dictionary."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a YAML mapping, got {type(data).__name__}")
    return data


def validate_real_profile(cfg):
    """Named study datasets must never silently become synthetic or random partitions."""
    ds = cfg["dataset"]
    kind = ds.get("type", "").lower()
    if kind not in {"uci_har", "eurosat"}:
        return
    if cfg.get("data", {}).get("source", "").lower() != "file":
        raise ValueError(f"{kind} requires data.source=file")
    if ds.get("split_seed") != 42:
        raise ValueError("Dataset provenance mismatch: canonical real-data split_seed must be 42")
    policy = ds.get("split_policy")
    if kind == "uci_har":
        if policy != "official_subject_holdout":
            raise ValueError("UCI-HAR dataset.split_policy must preserve official_subject_holdout")
        names = ("walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying")
    else:
        from data.vision_dataset import EUROSAT_CLASS_NAMES
        names = EUROSAT_CLASS_NAMES
        if policy not in {"geographic_or_deduplicated", "geographic_strict"}:
            raise ValueError("EuroSAT dataset.split_policy requires duplicate isolation")
        if ds.get("deduplicate") is not True or ds.get("near_duplicate_hamming", 2) != 2:
            raise ValueError("EuroSAT requires deduplicate and canonical near_duplicate_hamming=2")
    if tuple(ds.get("class_names", ())) != names or ds["num_classes"] != len(names):
        raise ValueError(f"Dataset provenance mismatch: {kind} class_names must match canonical label order")


def validate_config(cfg: dict[str, Any], *, search: bool = False) -> None:
    """Validate required sections, stage flags, compatibility, budgets, and ranges."""
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping, got {type(cfg).__name__}")

    for section in REQUIRED_TOP_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"Missing or invalid top-level section: '{section}'")

    exp = cfg["experiment"]
    artifacts_dir = exp.get("artifacts_dir", "artifacts")
    if (
        not isinstance(artifacts_dir, (str, Path))
        or not str(artifacts_dir).strip()
        or "\x00" in str(artifacts_dir)
    ):
        raise ValueError("experiment.artifacts_dir must be a valid non-empty path")
    validate_experiment_subpath(exp.get("name"), artifacts_dir)

    seed = exp.get("seed")
    if not _is_strict_int(seed) or seed < 0:
        raise ValueError("experiment.seed must be a non-negative integer")
    if not isinstance(exp.get("deterministic", True), bool):
        raise ValueError("experiment.deterministic must be a boolean")
    if "device" in exp and exp["device"] is not None:
        dev = str(exp["device"]).strip().lower()
        if not isinstance(exp["device"], str) or not _DEVICE_RE.match(dev):
            raise ValueError(
                f"experiment.device must be 'cpu', 'cuda', 'cuda:<idx>', or 'mps', got {exp['device']!r}"
            )

    target = cfg["target"]
    target_name = target.get("name")
    if not isinstance(target_name, str) or target_name not in VALID_TARGETS:
        raise ValueError(
            f"target.name must be one of {sorted(VALID_TARGETS)}, got {target_name!r}"
        )
    runtime = target.get("runtime")
    if (
        not isinstance(runtime, str)
        or not runtime.strip()
        or runtime.lower() not in VALID_TARGET_RUNTIMES[target_name]
    ):
        raise ValueError(
            f"target.runtime '{runtime}' is incompatible with target.name '{target_name}' "
            f"(expected one of {sorted(VALID_TARGET_RUNTIMES[target_name])})"
        )

    for budget_key in ("sram_budget_kb", "arena_budget_kb", "flash_budget_kb"):
        val = target.get(budget_key)
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValueError(f"target.{budget_key} must be a positive finite number")
    if float(target["arena_budget_kb"]) > float(target["sram_budget_kb"]):
        raise ValueError(
            f"target.arena_budget_kb ({target['arena_budget_kb']}) cannot exceed "
            f"target.sram_budget_kb ({target['sram_budget_kb']})"
        )
    dtype_fp32 = target.get("dtype_bytes_fp32", 4)
    dtype_int8 = target.get("dtype_bytes_int8", 1)
    if not _is_strict_int(dtype_fp32) or dtype_fp32 != 4:
        raise ValueError("target.dtype_bytes_fp32 must be integer 4")
    if not _is_strict_int(dtype_int8) or dtype_int8 != 1:
        raise ValueError("target.dtype_bytes_int8 must be integer 1")

    dataset = cfg["dataset"]
    for field, value in (
        ("order_seed", exp.get("order_seed", seed)),
        ("split_seed", dataset.get("split_seed", seed)),
    ):
        if not _is_strict_int(value) or value < 0:
            raise ValueError(f"{field} must be a non-negative integer")

    data_source_cfg = cfg.get("data", {})
    if not isinstance(data_source_cfg, dict):
        raise ValueError("data must be a mapping when provided")
    raw_source = data_source_cfg.get("source", "synthetic")
    if not isinstance(raw_source, str) or raw_source.lower() not in {"synthetic", "file"}:
        raise ValueError("data.source must be either 'synthetic' or 'file'")
    data_source = raw_source.lower()
    dataset_path = data_source_cfg.get("dataset_path")
    if data_source == "file" and (
        not isinstance(dataset_path, (str, Path))
        or not str(dataset_path).strip()
        or "\x00" in str(dataset_path)
    ):
        raise ValueError("data.dataset_path must be provided when data.source is 'file'")

    for key in ("num_channels", "num_classes"):
        val = dataset.get(key)
        if not _is_strict_int(val) or val <= 0:
            raise ValueError(f"dataset.{key} must be a positive integer")
    if dataset["num_classes"] < 2:
        raise ValueError("dataset.num_classes must be at least 2")

    raw_ds_type = dataset.get("type", "synthetic_imu")
    if not isinstance(raw_ds_type, str) or raw_ds_type.lower() not in VALID_DATASET_TYPES:
        raise ValueError(
            f"dataset.type must be one of {sorted(VALID_DATASET_TYPES)}, got {raw_ds_type!r}"
        )
    ds_type = raw_ds_type.lower()
    validate_real_profile(cfg)

    if ds_type in VISION_DATASET_TYPES:
        img_sz = dataset.get("image_size")
        if not _is_strict_int(img_sz) or img_sz <= 0:
            raise ValueError("dataset.image_size must be a positive integer")
    else:
        win_len = dataset.get("window_length")
        if not _is_strict_int(win_len) or win_len <= 0:
            raise ValueError("dataset.window_length must be a positive integer")

    if ds_type == "uci_har" and dataset["num_channels"] != 6:
        raise ValueError("dataset.num_channels must be 6 for dataset.type 'uci_har'")

    if "sample_rate_hz" in dataset and dataset["sample_rate_hz"] is not None:
        sample_rate = dataset["sample_rate_hz"]
        if not _is_finite_number(sample_rate) or float(sample_rate) <= 0.0:
            raise ValueError("dataset.sample_rate_hz must be a positive finite number")
        if ds_type == "uci_har" and float(sample_rate) != 50.0:
            raise ValueError("dataset.sample_rate_hz must be 50.0 for dataset.type 'uci_har'")

    if "sensor_axes" in dataset and dataset["sensor_axes"] is not None:
        _validate_sensor_axes(dataset["sensor_axes"])

    if not isinstance(dataset.get("normalize", True), bool):
        raise ValueError("dataset.normalize must be a boolean")

    if "split_policy" in dataset and dataset["split_policy"] is not None:
        sp = dataset["split_policy"]
        valid_sp = (
            VALID_VISION_SPLIT_POLICIES
            if ds_type in VISION_DATASET_TYPES
            else VALID_IMU_SPLIT_POLICIES
        )
        if not isinstance(sp, str) or sp.lower() not in valid_sp:
            raise ValueError(
                f"dataset.split_policy must be one of {sorted(valid_sp)} for dataset.type "
                f"'{ds_type}', got {sp!r}"
            )
    if "deduplicate" in dataset and not isinstance(dataset["deduplicate"], bool):
        raise ValueError("dataset.deduplicate must be a boolean")
    if "near_duplicate_hamming" in dataset:
        ndh = dataset["near_duplicate_hamming"]
        if not _is_strict_int(ndh) or not (0 <= ndh <= 7):
            raise ValueError("dataset.near_duplicate_hamming must be an integer in [0, 7]")
    if "geo_grid_deg" in dataset:
        ggd = dataset["geo_grid_deg"]
        if not _is_finite_number(ggd) or float(ggd) <= 0.0:
            raise ValueError("dataset.geo_grid_deg must be a positive finite number")
    geo_meta_path = data_source_cfg.get("geo_metadata_path")
    if geo_meta_path is not None and (
        not isinstance(geo_meta_path, (str, Path))
        or not str(geo_meta_path).strip()
        or "\x00" in str(geo_meta_path)
    ):
        raise ValueError("data.geo_metadata_path must be a valid non-empty path when provided")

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
        if len({name.strip() for name in class_names}) != len(class_names):
            raise ValueError("dataset.class_names must not contain duplicates")

    splits = dataset.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("dataset.splits must be a mapping")
    for split_name in REQUIRED_SPLITS:
        count = splits.get(split_name)
        if not _is_strict_int(count) or count <= 0:
            raise ValueError(f"dataset.splits.{split_name} must be a positive integer")

    dl_cfg = dataset.get("dataloader")
    if dl_cfg is not None:
        if not isinstance(dl_cfg, dict):
            raise ValueError("dataset.dataloader must be a mapping when provided")
        bsz = dl_cfg.get("batch_size", 64)
        workers = dl_cfg.get("num_workers", 0)
        if not _is_strict_int(bsz) or bsz <= 0:
            raise ValueError("dataset.dataloader.batch_size must be a positive integer")
        if not _is_strict_int(workers) or workers < 0:
            raise ValueError("dataset.dataloader.num_workers must be a non-negative integer")

    noise_cfg = dataset.get("noise")
    if noise_cfg is not None:
        if not isinstance(noise_cfg, dict):
            raise ValueError("dataset.noise must be a mapping when provided")
        if "spike_prob" in noise_cfg:
            sp = noise_cfg["spike_prob"]
            if not _is_finite_number(sp) or not (0.0 <= float(sp) <= 1.0):
                raise ValueError("dataset.noise.spike_prob must be in [0.0, 1.0]")
        for nonneg_key in (
            "accel_noise_std",
            "gyro_noise_std",
            "bias_drift_std",
            "pixel_noise_std",
            "spike_amplitude_accel",
            "spike_amplitude_gyro",
            "spike_magnitude",
        ):
            if nonneg_key in noise_cfg:
                nv = noise_cfg[nonneg_key]
                if not _is_finite_number(nv) or float(nv) < 0.0:
                    raise ValueError(f"dataset.noise.{nonneg_key} must be >= 0.0")
        for count_key in ("max_spikes_per_window", "max_spikes_per_image"):
            if count_key in noise_cfg:
                cv = noise_cfg[count_key]
                if not _is_strict_int(cv) or cv < 0:
                    raise ValueError(f"dataset.noise.{count_key} must be a non-negative integer")

    model = cfg["model"]
    arch = model.get("architecture")
    if not isinstance(arch, str) or arch not in VALID_ARCHITECTURES:
        raise ValueError(
            f"model.architecture must be one of {sorted(VALID_ARCHITECTURES)}, got {arch!r}"
        )

    if target_name == "esp32" and (arch != "imu_1d_cnn" or ds_type not in IMU_DATASET_TYPES):
        raise ValueError(
            f"Incompatible esp32 target configuration: requires architecture='imu_1d_cnn' and IMU dataset.type, "
            f"got architecture={arch!r}, dataset.type={ds_type!r}"
        )
    if target_name == "gpu_sbc" and (
        arch != "edge_vision_2d_cnn" or ds_type not in VISION_DATASET_TYPES
    ):
        raise ValueError(
            f"Incompatible gpu_sbc target configuration: requires architecture='edge_vision_2d_cnn' and vision dataset.type, "
            f"got architecture={arch!r}, dataset.type={ds_type!r}"
        )

    if not _is_strict_int(model.get("in_channels")) or model["in_channels"] != dataset["num_channels"]:
        raise ValueError(
            f"model.in_channels ({model.get('in_channels')}) must match "
            f"dataset.num_channels ({dataset['num_channels']})"
        )
    if not _is_strict_int(model.get("num_classes")) or model["num_classes"] != dataset["num_classes"]:
        raise ValueError(
            f"model.num_classes ({model.get('num_classes')}) must match "
            f"dataset.num_classes ({dataset['num_classes']})"
        )
    if arch == "edge_vision_2d_cnn":
        if not _is_strict_int(model.get("image_size")) or model["image_size"] != dataset["image_size"]:
            raise ValueError(
                f"model.image_size ({model.get('image_size')}) must match "
                f"dataset.image_size ({dataset['image_size']})"
            )
    else:
        if not _is_strict_int(model.get("window_length")) or model["window_length"] != dataset["window_length"]:
            raise ValueError(
                f"model.window_length ({model.get('window_length')}) must match "
                f"dataset.window_length ({dataset['window_length']})"
            )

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
        if any(not _is_strict_int(v) or v <= 0 for v in seq):
            raise ValueError(f"All entries in model.{name} must be positive integers")

    dropout = model.get("dropout", 0.15 if arch == "imu_1d_cnn" else 0.10)
    if not _is_finite_number(dropout) or not (0.0 <= float(dropout) < 1.0):
        raise ValueError("model.dropout must be in [0.0, 1.0)")
    if not isinstance(model.get("use_relu6", True), bool):
        raise ValueError("model.use_relu6 must be a boolean")

    stages = cfg["stages"]
    seen_ckpts: dict[str, str] = {}
    seen_metrics: dict[str, str] = {}
    for stage_name in STAGE_ORDER:
        if stage_name not in stages or not isinstance(stages[stage_name], dict):
            raise ValueError(f"Missing stage configuration: stages.{stage_name}")
        stage_cfg = stages[stage_name]
        if not isinstance(stage_cfg.get("enabled"), bool):
            raise ValueError(f"stages.{stage_name}.enabled must be a boolean")
        ckpt_fname = validate_artifact_filename(
            stage_cfg.get("checkpoint_name"),
            field_name=f"stages.{stage_name}.checkpoint_name",
        )
        metrics_fname = validate_artifact_filename(
            stage_cfg.get("metrics_name"),
            field_name=f"stages.{stage_name}.metrics_name",
        )
        if stage_name != "export_edge":
            if ckpt_fname in seen_ckpts:
                raise ValueError(
                    f"Duplicate checkpoint_name '{ckpt_fname}' in stages "
                    f"'{seen_ckpts[ckpt_fname]}' and '{stage_name}'"
                )
            seen_ckpts[ckpt_fname] = stage_name
        if metrics_fname in seen_metrics:
            raise ValueError(
                f"Duplicate metrics_name '{metrics_fname}' in stages "
                f"'{seen_metrics[metrics_fname]}' and '{stage_name}'"
            )
        seen_metrics[metrics_fname] = stage_name

    reserved = {"export_inventory.json", "hardware_report.json", "backups.json", ".export-rollback"}
    if reserved.intersection(seen_metrics.keys() | seen_ckpts.keys()):
        raise ValueError("Reserved export metadata filename")
    export_ckpt_ref = stages["export_edge"]["checkpoint_name"]
    if export_ckpt_ref not in seen_ckpts:
        raise ValueError(
            f"stages.export_edge.checkpoint_name '{export_ckpt_ref}' does not match any "
            f"upstream stage checkpoint ({sorted(seen_ckpts)})"
        )

    for key in ("compact_scratch", "robust_augmentation"):
        if type(stages["retrain"].get(key, False)) is not bool:
            raise ValueError(f"retrain.{key} must be a boolean")
    for train_stage in ("train_base", "retrain"):
        t_cfg = stages[train_stage]
        epochs = t_cfg.get("epochs", 1)
        if not _is_strict_int(epochs) or epochs < 1:
            raise ValueError(f"stages.{train_stage}.epochs must be an integer >= 1")
        lr = t_cfg.get("lr", 1e-3)
        if not _is_finite_number(lr) or float(lr) <= 0.0:
            raise ValueError(f"stages.{train_stage}.lr must be > 0.0")
        wd = t_cfg.get("weight_decay", 1e-4)
        if not _is_finite_number(wd) or float(wd) < 0.0:
            raise ValueError(f"stages.{train_stage}.weight_decay must be >= 0.0")

    prune_cfg = stages["prune"]
    for guard in ("protect_input_channels", "protect_output_logits"):
        if prune_cfg.get(guard, True) is not True:
            raise ValueError(f"stages.prune.{guard} must be true")
    prune_method = prune_cfg.get("method", "structured_l1")
    if not isinstance(prune_method, str) or prune_method.lower() not in VALID_PRUNE_METHODS:
        raise ValueError(
            f"stages.prune.method must be one of {sorted(VALID_PRUNE_METHODS)}, got {prune_method!r}"
        )
    ratio = prune_cfg.get("target_ratio")
    if not _is_finite_number(ratio) or not (0.0 < float(ratio) < 0.95):
        raise ValueError("stages.prune.target_ratio must be in (0.0, 0.95)")
    steps = prune_cfg.get("iterative_steps", 1)
    if not _is_strict_int(steps) or steps < 1:
        raise ValueError("stages.prune.iterative_steps must be an integer >= 1")
    round_to = prune_cfg.get("round_to", 4)
    if not _is_strict_int(round_to) or round_to < 1:
        raise ValueError("stages.prune.round_to must be an integer >= 1")
    min_channels = prune_cfg.get("min_channels", 4)
    if not _is_strict_int(min_channels) or min_channels < 1:
        raise ValueError("stages.prune.min_channels must be an integer >= 1")

    kd_cfg = stages["retrain"].get("distillation", {})
    if kd_cfg:
        if not isinstance(kd_cfg, dict):
            raise ValueError("stages.retrain.distillation must be a mapping")
        if "enabled" in kd_cfg and not isinstance(kd_cfg["enabled"], bool):
            raise ValueError("stages.retrain.distillation.enabled must be a boolean")
        alpha = kd_cfg.get("alpha", 0.0)
        temp = kd_cfg.get("temperature", 1.0)
        if not _is_finite_number(alpha) or not (0.0 <= float(alpha) <= 1.0):
            raise ValueError("stages.retrain.distillation.alpha must be in [0.0, 1.0]")
        if not _is_finite_number(temp) or float(temp) <= 0.0:
            raise ValueError("stages.retrain.distillation.temperature must be > 0.0")

    quant_cfg = stages["quantize_qat"]
    backend = quant_cfg.get("backend", "qnnpack")
    if not isinstance(backend, str) or backend not in VALID_QUANT_BACKENDS:
        raise ValueError(
            f"stages.quantize_qat.backend must be one of {sorted(VALID_QUANT_BACKENDS)}, got {backend!r}"
        )
    if quant_cfg.get("fold_bn", True) is not True:
        raise ValueError(
            "stages.quantize_qat.fold_bn must be true; unfolded Conv+BN quantization/export is unsupported"
        )
    ptq_cfg = quant_cfg.get("ptq", {})
    if not isinstance(ptq_cfg, dict):
        raise ValueError("stages.quantize_qat.ptq must be a mapping")
    batches = ptq_cfg.get("calibration_batches", 4)
    if not _is_strict_int(batches) or batches < 0:
        raise ValueError("calibration_batches must be a non-negative integer (0 means all)")
    observer = ptq_cfg.get("observer", "histogram")
    if not isinstance(observer, str) or observer not in VALID_PTQ_OBSERVERS:
        raise ValueError(
            f"stages.quantize_qat.ptq.observer must be one of "
            f"{sorted(VALID_PTQ_OBSERVERS)}, got {observer!r}"
        )

    qat_cfg = quant_cfg.get("qat", {})
    if not isinstance(qat_cfg, dict):
        raise ValueError("stages.quantize_qat.qat must be a mapping")
    qat_enabled = qat_cfg.get("enabled", True)
    if not isinstance(qat_enabled, bool):
        raise ValueError("stages.quantize_qat.qat.enabled must be a boolean")
    qat_lr = qat_cfg.get("lr", 2e-4)
    if not _is_finite_number(qat_lr) or float(qat_lr) <= 0.0:
        raise ValueError("stages.quantize_qat.qat.lr must be > 0.0")
    qat_wd = qat_cfg.get("weight_decay", 1e-4)
    if not _is_finite_number(qat_wd) or float(qat_wd) < 0.0:
        raise ValueError("stages.quantize_qat.qat.weight_decay must be >= 0.0")
    if qat_enabled:
        qat_epochs = qat_cfg.get("epochs", 12)
        if not _is_strict_int(qat_epochs) or qat_epochs < 1:
            raise ValueError("stages.quantize_qat.qat.epochs must be an integer >= 1 when QAT is enabled")
        freeze_bn = qat_cfg.get("freeze_bn_after_epoch", min(6, qat_epochs))
        freeze_obs = qat_cfg.get("freeze_observer_after_epoch", min(8, qat_epochs))
        if not _is_strict_int(freeze_bn) or not (0 <= freeze_bn <= qat_epochs):
            raise ValueError(
                f"stages.quantize_qat.qat.freeze_bn_after_epoch ({freeze_bn}) must be in [0, {qat_epochs}]"
            )
        if not _is_strict_int(freeze_obs) or not (0 <= freeze_obs <= qat_epochs):
            raise ValueError(
                f"stages.quantize_qat.qat.freeze_observer_after_epoch ({freeze_obs}) must be in [0, {qat_epochs}]"
            )
    elif "epochs" in qat_cfg:
        qat_epochs = qat_cfg["epochs"]
        if not _is_strict_int(qat_epochs) or qat_epochs < 0:
            raise ValueError("stages.quantize_qat.qat.epochs must be >= 0")

    export_cfg = stages["export_edge"]
    export_flags: dict[str, bool] = {}
    for flag_key, default_val in (
        ("export_onnx", True),
        ("export_onnx_fp16", False if target_name == "esp32" else True),
        ("export_tensorrt_qdq", False),
        ("export_tflite_int8", True if target_name == "esp32" else False),
        ("generate_c_array", True if target_name == "esp32" else False),
    ):
        flag_val = export_cfg.get(flag_key, default_val)
        if not isinstance(flag_val, bool):
            raise ValueError(f"stages.export_edge.{flag_key} must be a boolean")
        export_flags[flag_key] = flag_val

    if target_name == "gpu_sbc" and (
        export_flags["export_tflite_int8"] or export_flags["generate_c_array"]
    ):
        raise ValueError(
            "stages.export_edge.export_tflite_int8 and generate_c_array must be false for target 'gpu_sbc'"
        )
    if target_name == "esp32" and (
        export_flags["export_onnx_fp16"] or export_flags["export_tensorrt_qdq"]
    ):
        raise ValueError(
            "stages.export_edge.export_onnx_fp16 and export_tensorrt_qdq must be false for target 'esp32'"
        )
    if export_cfg["enabled"] and not (
        export_flags["export_onnx"]
        or export_flags["export_tflite_int8"]
        or export_flags["generate_c_array"]
    ):
        raise ValueError(
            "stages.export_edge is enabled but no export output is selected"
        )

    opset = export_cfg.get("onnx_opset", 17)
    if not _is_strict_int(opset) or not (13 <= opset <= 21):
        raise ValueError("stages.export_edge.onnx_opset must be an integer in [13, 21]")

    if target_name == "esp32" and export_flags["generate_c_array"]:
        c_sym = str(export_cfg.get("c_array_name", "model_data"))
        if not _C_IDENTIFIER_RE.match(c_sym) or c_sym in _C_KEYWORDS:
            raise ValueError(f"stages.export_edge.c_array_name is not a valid C identifier: {c_sym!r}")
        c_hdr = validate_artifact_filename(
            export_cfg.get("c_header_name", "model_data.h"),
            field_name="stages.export_edge.c_header_name",
        )
        c_src = validate_artifact_filename(
            export_cfg.get("c_source_name", "model_data.cc"),
            field_name="stages.export_edge.c_source_name",
        )
        if c_hdr == c_src:
            raise ValueError("stages.export_edge.c_header_name and c_source_name must differ")

    parity_cfg = export_cfg.get("parity")
    if parity_cfg is not None:
        if not isinstance(parity_cfg, dict):
            raise ValueError("stages.export_edge.parity must be a mapping when provided")
        unknown_parity = set(parity_cfg) - VALID_PARITY_KEYS
        if unknown_parity:
            raise ValueError(
                f"Unknown stages.export_edge.parity key(s): {sorted(unknown_parity)}"
            )
        for tol_key in (
            "onnx_fp32_max_abs_diff",
            "onnx_fp16_max_abs_diff",
            "onnx_qdq_max_diff_steps",
            "tflite_max_diff_steps",
            "tflite_max_mean_diff_steps",
        ):
            if tol_key in parity_cfg:
                tv = parity_cfg[tol_key]
                if not _is_finite_number(tv) or float(tv) <= 0.0:
                    raise ValueError(f"stages.export_edge.parity.{tol_key} must be finite > 0.0")
        if "eval_samples" in parity_cfg:
            es = parity_cfg["eval_samples"]
            if not _is_strict_int(es) or es < 1:
                raise ValueError("stages.export_edge.parity.eval_samples must be an integer >= 1")
    from stages.export.integrity import resolve_parity_thresholds

    resolve_parity_thresholds(cfg)
    validate_hardware(cfg)

    bench = cfg["benchmark"]
    if not isinstance(bench.get("enabled"), bool):
        raise ValueError("benchmark.enabled must be a boolean")
    warmup = bench.get("warmup_runs", 20)
    timed = bench.get("timed_runs", 200)
    bench_bsz = bench.get("batch_size", 1)
    if not _is_strict_int(warmup) or warmup < 0:
        raise ValueError("benchmark.warmup_runs must be an integer >= 0")
    if not _is_strict_int(timed) or timed < 1:
        raise ValueError("benchmark.timed_runs must be an integer >= 1")
    if not _is_strict_int(bench_bsz) or bench_bsz < 1:
        raise ValueError("benchmark.batch_size must be an integer >= 1")
    rep_json = validate_artifact_filename(
        bench.get("report_json", "benchmark_report.json"),
        field_name="benchmark.report_json",
    )
    rep_md = validate_artifact_filename(
        bench.get("report_markdown", "benchmark_table.md"),
        field_name="benchmark.report_markdown",
    )
    if rep_json == rep_md:
        raise ValueError("benchmark.report_json and benchmark.report_markdown must differ")
    for rep_key, rep_name in (("report_json", rep_json), ("report_markdown", rep_md)):
        if rep_name in reserved:
            raise ValueError("Reserved export metadata filename")
        if rep_name in seen_metrics:
            raise ValueError(
                f"benchmark.{rep_key} '{rep_name}' collides with stage '{seen_metrics[rep_name]}' metrics_name"
            )

    research = cfg.get("research")
    if research is not None:
        if not isinstance(research, dict):
            raise ValueError("research must be a mapping when provided")
        alpha = research.get("alpha", 0.05)
        if not _is_finite_number(alpha) or not 0 < alpha <= 0.05:
            raise ValueError("research.alpha must be in (0, 0.05]")
        if "seeds" in research:
            r_seeds = research["seeds"]
            if (
                not isinstance(r_seeds, list)
                or len(r_seeds) == 0
                or any(not _is_strict_int(s) or s < 0 for s in r_seeds)
                or len(set(r_seeds)) != len(r_seeds)
            ):
                raise ValueError("research.seeds must be a non-empty list of unique non-negative integers")
        if "include_compact_scratch" in research and not isinstance(
            research["include_compact_scratch"], bool
        ):
            raise ValueError("research.include_compact_scratch must be a boolean")
        if "pruning_ratio" in research:
            pr = research["pruning_ratio"]
            if not _is_finite_number(pr) or not (0.0 < float(pr) < 0.95):
                raise ValueError("research.pruning_ratio must be in (0.0, 0.95)")

    _validate_analytical_shape_and_budgets(cfg, search=search)
