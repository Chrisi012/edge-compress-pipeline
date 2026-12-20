"""Artifact directory, atomic persistence, safe loading, and DAG provenance helpers."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import pickle
import re
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from stages import STAGE_ORDER
from utils.hardware import BUDGETS

CHECKPOINT_SCHEMA_VERSION = "1.0"
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})
_BLOCK_WEIGHT_RE = re.compile(r"^blocks\.(\d+)\.conv\.weight$")
_UNFOLDED_BN_RE = re.compile(r"^blocks\.(\d+)\.bn\.(weight|bias|running_mean|running_var)$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_experiment_subpath(experiment_name: str, artifacts_root: str | Path) -> Path:
    """Validate an experiment subpath and resolve it safely under ``artifacts_root``.

    Permits nested relative names (e.g., ``"exp/pareto_runs/ratio_50"``) while
    blocking empty strings, null bytes, Windows drive prefixes, backslashes,
    absolute paths, ``.``/``..`` traversal segments, and symlink escapes.
    """
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a non-empty string")
    raw = experiment_name.strip()
    if raw != experiment_name:
        raise ValueError(
            f"experiment_name must not contain leading or trailing whitespace: {experiment_name!r}"
        )
    if "\x00" in raw or "\\" in raw or ":" in raw or _WIN_DRIVE_RE.match(raw):
        raise ValueError(f"Unsafe characters in experiment_name: {experiment_name!r}")
    if raw.startswith("/") or raw.endswith("/") or Path(raw).is_absolute():
        raise ValueError(f"experiment_name must be a relative subpath, got: {experiment_name!r}")

    segments = raw.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError(
            f"Invalid path traversal or empty segment in experiment_name: {experiment_name!r}"
        )

    root_path = Path(artifacts_root)
    if root_path.is_symlink():
        root_resolved = root_path.resolve()
    else:
        root_resolved = root_path.resolve()

    cur_path = root_path
    for seg in segments:
        cur_path = cur_path / seg
        if cur_path.is_symlink():
            raise ValueError(f"Refusing symlinked experiment directory segment: {cur_path}")

    exp_resolved = cur_path.resolve()
    if exp_resolved == root_resolved or not exp_resolved.is_relative_to(root_resolved):
        raise ValueError(
            f"Experiment directory {cur_path} escapes artifacts root {artifacts_root}"
        )
    return cur_path


def validate_artifact_filename(filename: str, field_name: str = "filename") -> str:
    """Validate that an artifact filename is a single safe basename."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if filename != filename.strip():
        raise ValueError(f"{field_name} must not have leading/trailing whitespace: {filename!r}")
    if "\x00" in filename or "/" in filename or "\\" in filename or ":" in filename:
        raise ValueError(f"Invalid path separator or control character in {field_name}: {filename!r}")
    if filename in {".", ".."} or Path(filename).name != filename:
        raise ValueError(f"{field_name} must be a plain filename without path segments: {filename!r}")
    return filename


@contextmanager
def atomic_output_path(target_path: Path) -> Iterator[Path]:
    """Yield a same-directory temp path that atomically replaces ``target_path`` on clean exit.

    Preserves the original suffix so tools like ``torch.onnx.export`` and
    ``matplotlib`` recognize output formats cleanly, fsyncs written data before
    ``os.replace``, and deletes the temporary file on any exception.
    """
    dest = Path(target_path)
    if dest.is_symlink():
        raise ValueError(f"Refusing to write through symlinked target path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=f".tmp{dest.suffix}",
        dir=dest.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        if not tmp_path.is_file():
            raise RuntimeError(f"Atomic writer failed to materialize temporary file: {tmp_path}")
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        with tmp_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        try:
            dir_fd = os.open(dest.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(target_path: Path, data: bytes) -> Path:
    """Write ``bytes`` atomically to ``target_path``."""
    with atomic_output_path(target_path) as tmp_path:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    return Path(target_path)


def atomic_write_text(target_path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Write UTF-8 text atomically to ``target_path``."""
    return atomic_write_bytes(target_path, text.encode(encoding))


def atomic_write_json(target_path: Path, payload: Any) -> Path:
    """Serialize ``payload`` cleanly (rejecting NaN/Inf) and write atomically."""
    serialized = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    return atomic_write_text(target_path, serialized, encoding="utf-8")


def atomic_torch_save(payload: Any, target_path: Path) -> Path:
    """Atomically save a PyTorch checkpoint payload via temp-file + ``os.replace``."""
    with atomic_output_path(target_path) as tmp_path:
        torch.save(payload, tmp_path)
    return Path(target_path)


def safe_load_checkpoint_payload(
    ckpt_path: Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Safely load a PyTorch checkpoint using ``weights_only=True`` and integrity checks."""
    if ckpt_path.is_symlink():
        raise ValueError(f"Refusing to load symlinked checkpoint: {ckpt_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not ckpt_path.is_file():
        raise ValueError(f"Checkpoint path is not a regular file: {ckpt_path}")
    if ckpt_path.stat().st_size == 0:
        raise ValueError(f"Corrupted or empty checkpoint file (0 bytes): {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except (
        EOFError,
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(f"Corrupted or unsafe checkpoint '{ckpt_path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Corrupted checkpoint '{ckpt_path}': expected dict payload, got {type(payload).__name__}"
        )
    return payload


def _assert_finite_tensor(tensor: torch.Tensor, label: str) -> None:
    """Verify floating or quantized tensors contain no NaN/Inf weights or invalid scales."""
    if tensor.is_quantized:
        if tensor.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
            scales = tensor.q_per_channel_scales()
            if not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
                raise ValueError(f"Checkpoint quantized tensor '{label}' has invalid per-channel scales.")
        else:
            q_scale = float(tensor.q_scale())
            if not math.isfinite(q_scale) or q_scale <= 0.0:
                raise ValueError(f"Checkpoint quantized tensor '{label}' has invalid scale {q_scale}.")
        return
    if tensor.is_floating_point() or tensor.is_complex():
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Checkpoint tensor '{label}' contains non-finite (NaN/Inf) values.")


def _validate_quant_params_dict(
    q: Any, arch: dict | None = None, *, allow_channel_weights: bool = False
) -> None:
    """Validate the scalar activation and symmetric weight contract before casting."""
    def grid(row, prefix):
        scale = row.get(prefix + "_scale")
        zero = row.get(prefix + "_zero_point")
        bounds = torch.finfo(torch.float32)
        if (type(scale) not in (int, float) or not bounds.tiny <= scale <= bounds.max
                or type(zero) is not int
                or (zero != 0 if prefix == "weight" else not 0 <= zero <= 255)):
            raise ValueError(f"Invalid quant_params {prefix} scale or zero point")

    if (not isinstance(q, dict) or not isinstance(q.get("blocks"), list)
            or not q["blocks"] or not isinstance(q.get("classifier"), dict)):
        raise ValueError("Incomplete quant_params")
    grid(q, "input")
    for row in [*q["blocks"], q["classifier"]]:
        if not isinstance(row, dict):
            raise ValueError("Invalid quant_params entry")
        scales = row.get("weight_scale")
        if allow_channel_weights and row is not q["classifier"] and isinstance(scales, (list, tuple)):
            if not scales or len(scales) != row.get("out_channels"):
                raise ValueError("Invalid per-channel weight scale count")
            for scale in scales:
                grid({**row, "weight_scale": scale}, "weight")
        else:
            grid(row, "weight")
        grid(row, "output")
    if arch is None:
        return
    prev = arch["in_channels"]
    for row, width, kernel, stride in zip(q["blocks"], arch["conv_channels"],
                                          arch["kernel_sizes"], arch["strides"], strict=True):
        expected = dict(conv_dim=1 if "window_length" in arch else 2, in_channels=prev,
                        out_channels=width, kernel_size=kernel, stride=stride, padding=kernel//2)
        if (row.get("has_bias") is not True or
                any(type(row.get(k)) is not int or row[k] != v for k,v in expected.items())):
            raise ValueError("Invalid quant_params convolution geometry")
        prev = width
    for key, value in (("in_features", prev), ("out_features", arch["num_classes"])):
        if type(q["classifier"].get(key)) is not int or q["classifier"][key] != value:
            raise ValueError("quant_params classifier geometry mismatch")


def validate_checkpoint_contract(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Validate checkpoint schema version, ``arch_config`` keys, tensor finiteness, and shapes.

    Raises:
        KeyError: When required checkpoint containers are missing.
        TypeError: When checkpoint payload is not a dict.
        ValueError: When ``schema_version`` is unsupported, tensors are non-finite
            or malformed, or tensor shapes in ``model_state_dict`` do not match
            ``arch_config`` channel geometry.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint payload must be a dict, got {type(checkpoint).__name__}")

    if "schema_version" not in checkpoint:
        raise ValueError("Missing checkpoint schema_version")
    version = str(checkpoint["schema_version"])
    if version not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported checkpoint schema_version '{version}'; "
            f"expected one of {sorted(SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS)}."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing a valid 'model_state_dict' mapping.")

    arch_config = checkpoint.get("arch_config")
    if not isinstance(arch_config, dict):
        raise KeyError("Checkpoint is missing required 'arch_config' metadata.")

    required_keys = (
        "architecture",
        "in_channels",
        "num_classes",
        "conv_channels",
        "kernel_sizes",
        "strides",
    )
    missing = [k for k in required_keys if k not in arch_config]
    if missing:
        raise ValueError(f"Checkpoint arch_config missing required key(s): {missing}")

    arch = str(arch_config["architecture"])
    if arch == "imu_1d_cnn":
        expected_weight_ndim = 3
        if int(arch_config.get("window_length", 0)) <= 0:
            raise ValueError("Checkpoint arch_config requires positive 'window_length'.")
    elif arch == "edge_vision_2d_cnn":
        expected_weight_ndim = 4
        if int(arch_config.get("image_size", 0)) <= 0:
            raise ValueError("Checkpoint arch_config requires positive 'image_size'.")
    else:
        raise ValueError(f"Unsupported architecture in checkpoint arch_config: '{arch}'")

    in_channels = int(arch_config["in_channels"])
    num_classes = int(arch_config["num_classes"])
    conv_channels = [int(c) for c in arch_config["conv_channels"]]
    kernel_sizes = [int(k) for k in arch_config["kernel_sizes"]]
    strides = [int(s) for s in arch_config["strides"]]
    if in_channels <= 0 or num_classes < 2:
        raise ValueError(
            f"Invalid checkpoint dimensions: in_channels={in_channels}, num_classes={num_classes}"
        )
    if not (len(conv_channels) == len(kernel_sizes) == len(strides) > 0):
        raise ValueError(
            "Checkpoint arch_config conv_channels, kernel_sizes, and strides must have equal non-zero lengths."
        )
    if any(c <= 0 for c in conv_channels):
        raise ValueError(f"Checkpoint arch_config conv_channels must be positive, got {conv_channels}")

    found_block_indices = {
        int(m.group(1))
        for key in state_dict
        if (m := _BLOCK_WEIGHT_RE.match(key)) is not None
    }
    expected_indices = set(range(len(conv_channels)))
    if found_block_indices != expected_indices:
        raise ValueError(
            f"Checkpoint block count mismatch: state_dict has block indices "
            f"{sorted(found_block_indices)} vs arch_config {sorted(expected_indices)}."
        )

    for key, val in state_dict.items():
        if isinstance(val, torch.Tensor):
            _assert_finite_tensor(val, f"model_state_dict.{key}")
        elif isinstance(val, tuple):
            for elem_idx, elem in enumerate(val):
                if isinstance(elem, torch.Tensor):
                    _assert_finite_tensor(elem, f"model_state_dict.{key}[{elem_idx}]")

    expected_in = in_channels
    for idx, (c_out, k_size) in enumerate(zip(conv_channels, kernel_sizes)):
        w_key = f"blocks.{idx}.conv.weight"
        weight = state_dict[w_key]
        if not isinstance(weight, torch.Tensor):
            raise ValueError(f"Checkpoint weight '{w_key}' must be a Tensor.")
        if weight.ndim != expected_weight_ndim:
            raise ValueError(
                f"Checkpoint weight '{w_key}' has {weight.ndim} dims, expected {expected_weight_ndim} for '{arch}'."
            )
        actual_out, actual_in = int(weight.shape[0]), int(weight.shape[1])
        if actual_out != c_out or actual_in != expected_in:
            raise ValueError(
                f"Checkpoint channel geometry mismatch at '{w_key}': state_dict shape "
                f"{tuple(weight.shape)} does not match expected (out={c_out}, in={expected_in})."
            )
        if any(int(weight.shape[dim]) != k_size for dim in range(2, expected_weight_ndim)):
            raise ValueError(
                f"Checkpoint kernel mismatch at '{w_key}': shape {tuple(weight.shape)} "
                f"does not match arch_config kernel_size={k_size}."
            )

        bn_weight_key = f"blocks.{idx}.bn.weight"
        if bn_weight_key in state_dict:
            for suffix in ("weight", "bias", "running_mean", "running_var"):
                bn_key = f"blocks.{idx}.bn.{suffix}"
                if bn_key not in state_dict:
                    raise ValueError(f"Checkpoint missing BatchNorm tensor '{bn_key}'.")
                bn_t = state_dict[bn_key]
                if tuple(bn_t.shape) != (c_out,):
                    raise ValueError(
                        f"Checkpoint BatchNorm shape mismatch at '{bn_key}': "
                        f"got {tuple(bn_t.shape)}, expected {(c_out,)}."
                    )
            if bool((state_dict[f"blocks.{idx}.bn.running_var"] < 0).any()):
                raise ValueError(
                    f"Checkpoint BatchNorm 'blocks.{idx}.bn.running_var' contains negative variance."
                )

        expected_in = c_out

    is_quantized_ckpt = (
        checkpoint.get("stage") == "quantize_qat"
        or "classifier._packed_params._packed_params" in state_dict
    )
    if is_quantized_ckpt:
        extra = checkpoint.get("extra", {}) or {}
        if extra.get("fold_bn") is False:
            raise ValueError(
                "Incompatible quantized checkpoint: Conv+BN must be folded (fold_bn=True)."
            )
        unfolded_bn_keys = [k for k in state_dict if _UNFOLDED_BN_RE.match(k)]
        if unfolded_bn_keys:
            raise ValueError(
                f"Incompatible quantized checkpoint: unfolded BatchNorm keys present ({unfolded_bn_keys[:3]})."
            )
        _validate_quant_params_dict(extra.get("quant_params"), arch_config)
        if "folded_fp32_state_dict" in extra and extra["folded_fp32_state_dict"] is not None:
            folded_sd = extra["folded_fp32_state_dict"]
            if not isinstance(folded_sd, dict):
                raise ValueError("Checkpoint extra.folded_fp32_state_dict must be a dict.")
            for fk, fv in folded_sd.items():
                if isinstance(fv, torch.Tensor):
                    _assert_finite_tensor(fv, f"folded_fp32_state_dict.{fk}")

    if "classifier.weight" in state_dict:
        cls_shape = tuple(int(d) for d in state_dict["classifier.weight"].shape)
    elif "classifier._packed_params._packed_params" in state_dict:
        packed = state_dict["classifier._packed_params._packed_params"]
        if not isinstance(packed, tuple) or not packed or not hasattr(packed[0], "shape"):
            raise ValueError("Invalid packed classifier tensor tuple in quantized checkpoint.")
        cls_shape = tuple(int(d) for d in packed[0].shape)
    else:
        raise ValueError("Checkpoint state_dict is missing classifier weight tensor.")

    expected_cls_shape = (num_classes, conv_channels[-1])
    if cls_shape != expected_cls_shape:
        raise ValueError(
            f"Checkpoint classifier geometry mismatch: state_dict shape {cls_shape} "
            f"does not match expected {expected_cls_shape}."
        )

    return arch_config


def file_sha256(path: Path) -> str:
    """Hash the exact serialized artifact, independent of its directory."""
    if path.is_symlink():
        raise ValueError(f"Refusing to hash symlinked artifact: {path}")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonicalize(value: Any) -> Any:
    """Convert nested config objects into strictly JSON-canonical Python primitives."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float in canonical digest input: {value!r}")
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_canonicalize(v) for v in value)
    if isinstance(value, dict):
        return {
            str(k): _canonicalize(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if hasattr(value, "item") and callable(value.item):
        return _canonicalize(value.item())
    raise TypeError(f"Unsupported type for canonical configuration digest: {type(value).__name__}")


def _digest(value: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over canonicalized ``value``."""
    canonical = _canonicalize(value)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _normalized_model_cfg(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Include explicit defaults so full model config participates in fingerprinting."""
    normalized = dict(model_cfg)
    arch = str(normalized.get("architecture", "imu_1d_cnn"))
    default_dropout = 0.10 if arch == "edge_vision_2d_cnn" else 0.15
    normalized.setdefault("dropout", default_dropout)
    normalized.setdefault("use_relu6", True)
    return normalized


def _normalized_target_cfg(target_cfg: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize target hardware, runtime, budgets, and dtype byte widths."""
    normalized = dict(target_cfg)
    normalized.setdefault("dtype_bytes_fp32", 4)
    normalized.setdefault("dtype_bytes_int8", 1)
    return normalized


def _normalized_dataset_and_data_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize dataset & non-path data settings alongside split SHA-256s."""
    ds_cfg = dict(cfg["dataset"])
    ds_cfg.setdefault("normalize", True)
    ds_cfg.setdefault("split_seed", int(cfg["experiment"]["seed"]))
    data_cfg = {
        k: v
        for k, v in dict(cfg.get("data", {})).items()
        if k not in {"dataset_path", "geo_metadata_path"}
    }
    data_cfg.setdefault("source", "synthetic")
    return {"dataset": ds_cfg, "data": data_cfg}


def _normalized_stage_cfg(stage: str, settings: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Return canonical stage settings dict excluding gating/output filenames."""
    base = {
        k: v
        for k, v in settings.items()
        if k not in {"enabled", "checkpoint_name", "metrics_name"}
    }
    if stage == "quantize_qat":
        # Bind host resolved quantized backend so switching engines (e.g. fbgemm <-> qnnpack)
        # invalidates incompatible quantized caches cleanly.
        requested_backend = str(base.get("backend", "qnnpack"))
        try:
            stage3_mod = importlib.import_module("stages.3_quantize_qat")
            resolved_backend = stage3_mod.resolve_quantization_backend(
                requested_backend, warn=False
            )
        except Exception:
            resolved_backend = requested_backend
        base["resolved_backend"] = resolved_backend
        base["observer_input_split"] = "calibration"
    elif stage == "export_edge":
        base.setdefault("onnx_opset", 17)
        base.setdefault("export_onnx", True)
        if str(cfg.get("target", {}).get("name", "esp32")).lower() == "gpu_sbc":
            base.setdefault("export_onnx_fp16", True)
            base.setdefault("export_tensorrt_qdq", False)
            base.setdefault("export_tflite_int8", False)
            base.setdefault("generate_c_array", False)
        else:
            base.setdefault("export_tflite_int8", True)
            base.setdefault("generate_c_array", True)
            base.setdefault("c_array_name", "model_data")
            base.setdefault("c_header_name", "model_data.h")
            base.setdefault("c_source_name", "model_data.cc")
        from stages.export.integrity import resolve_parity_thresholds

        base["parity"] = resolve_parity_thresholds(cfg).to_dict()
        base["evaluation_split"] = "val"
    return base


def split_digest(dataset: Any) -> str:
    """Identify ordered features, labels and subject IDs without iterating loaders."""
    digest = hashlib.sha256()
    for tensor in (dataset.x, dataset.y):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(memoryview(array).cast("B"))
    subjects = getattr(dataset, "subject_ids", None)
    if subjects is not None:
        digest.update(_digest(subjects.tolist()).encode())
    return digest.hexdigest()


def implementation_identity(cfg):
    """Hash only code involved in this study and the applicable CPU lock."""
    import platform

    from utils.training import resolve_device

    root = Path(__file__).resolve().parents[1]
    sources = [
        "run_pipeline.py", "data/__init__.py", "models/__init__.py", "models/profiler.py",
        "models/quant_diagnostics.py", "utils/artifacts.py", "utils/config.py",
        "utils/training.py", "utils/reproducibility.py", "utils/hardware.py",
        "eval/study.py", "eval/adaptive.py", "eval/research.py", "eval/subject_bootstrap.py", "models/deployment.py",
        "models/liveness.py", "models/graph_geometry.py", "deployment/inference.py", "models/compact_qdq.py", "eval/run_ablation.py", "eval/ablation_cache.py", "eval/benchmark.py",
        "deployment/evidence.py", "deployment/measurements.py", "deployment/telemetry.py",
        "deployment/tensorrt_runner.py", "eval/runtime.py", "eval/statistics.py", "eval/robustness.py", "eval/pareto_sweep.py",
    ]
    family = "imu" if cfg["target"]["name"] == "esp32" else "vision"
    sources.extend([f"data/{family}_dataset.py", f"models/{family}_net.py"])
    sources.extend(p.relative_to(root).as_posix() for p in (root / "stages").rglob("*.py"))
    lock = {"Linux": "x86_64-unknown-linux-gnu.txt", "Windows": "x86_64-pc-windows-msvc.txt"}.get(platform.system())
    if platform.machine().lower() not in ("x86_64", "amd64"):
        lock = None

    def digest(rel):
        return hashlib.sha256((root / rel).read_text(encoding="utf-8").encode()).hexdigest()

    stage3 = importlib.import_module("stages.3_quantize_qat")
    backend = cfg["stages"]["quantize_qat"].get("backend", "qnnpack")
    return dict(source_sha256=_digest({path: digest(path) for path in sources}),
                lock=lock, lock_sha256=digest("locks/"+lock) if lock else None,
                torch=str(torch.__version__), training_device=str(resolve_device(cfg["experiment"].get("device","cpu"))),
                quantization_backend=stage3.resolve_quantization_backend(backend, warn=False))


def _run_manifest(cfg: dict[str, Any], bundle: Any) -> dict[str, Any]:
    """Bind seeds, determinism, target, model, dataset settings, and ordered split data."""
    target = _normalized_target_cfg(cfg["target"])
    # Budgets constrain selection, not training identity. Reassess on every export read.
    for key, _ in BUDGETS.values():
        target.pop(key, None)
    from utils.reproducibility import loader_settings
    splits = {}
    ordered_indices = {}
    for name, dataset in bundle.datasets.items():
        indices = getattr(dataset, "source_indices", None)
        ordered_indices[name] = _digest(indices.tolist() if indices is not None else list(range(len(dataset))))
        splits[name] = {"samples": len(dataset), "sha256": split_digest(dataset)}
    return {
        "seed": int(cfg["experiment"]["seed"]),
        "order_seed": int(cfg["experiment"].get("order_seed", cfg["experiment"]["seed"])),
        "split_seed": int(cfg["dataset"].get("split_seed", cfg["experiment"]["seed"])),
        "deterministic": bool(cfg["experiment"].get("deterministic", True)),
        "dataset": str(cfg["dataset"]["type"]),
        "source": str(cfg.get("data", {}).get("source", "synthetic")),
        "target": str(cfg["target"]["name"]),
        "target_sha256": _digest(target),
        "model_sha256": _digest(_normalized_model_cfg(cfg["model"])),
        "dataset_config_sha256": _digest(_normalized_dataset_and_data_cfg(cfg)),
        "class_names": list(bundle.class_names),
        "standardizer": bundle.standardizer.to_dict() if bundle.standardizer else None,
        "splits": splits,
        "ordered_indices_sha256": ordered_indices,
        "samplers": {k:loader_settings(cfg,k) for k in splits},
        "implementation": implementation_identity(cfg),
        "geo_sha256": file_sha256(Path(cfg["data"]["geo_metadata_path"]))
        if cfg.get("data",{}).get("geo_metadata_path") else None,
    }


class StageArtifactManager:
    """Manages checkpoints, exported artifacts, and verified metrics under ``artifacts/<name>/``."""

    def __init__(
        self,
        experiment_name: str,
        artifacts_root: str | Path = "artifacts",
    ) -> None:
        """Initialize the artifact manager after validating path containment."""
        exp_dir = validate_experiment_subpath(experiment_name, artifacts_root)
        self.experiment_name = str(experiment_name)
        self.artifacts_root = Path(artifacts_root)
        self.experiment_dir = exp_dir
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        root_resolved = self.artifacts_root.resolve()
        exp_resolved = self.experiment_dir.resolve()
        if not exp_resolved.is_relative_to(root_resolved) or exp_resolved == root_resolved:
            raise ValueError(f"Unsafe experiment directory outside root: {self.experiment_dir}")

        self._manifest: dict[str, Any] | None = None
        self._stage_hashes: dict[str, str] = {}
        self._filenames: dict[str, str] = {}
        self._stage_to_filename: dict[str, str] = {}
        self._parents: dict[str, str] = {}
        self._loaded_stages: dict[str, str] = {}
        self._ancestor_stage_hashes: dict[str, str] = {}
        self._last_saved_provenance: dict[str, Any] | None = None

    def _safe_child_path(self, filename: str, field_name: str = "filename") -> Path:
        clean_name = validate_artifact_filename(filename, field_name=field_name)
        candidate = self.experiment_dir / clean_name
        if candidate.is_symlink():
            raise ValueError(f"Refusing symlinked artifact path: {candidate}")
        if candidate.resolve().parent != self.experiment_dir.resolve():
            raise ValueError(f"Artifact path escapes experiment directory: {candidate}")
        return candidate

    def matches_run(self, stored: Any) -> bool:
        """Also accept the original RC1 digest when all original budgets match."""
        if self._manifest is None:
            return False
        return stored == self._manifest or stored == {
            **self._manifest, "target_sha256": self._legacy_target_sha256
        }

    def bind_run(self, cfg: dict[str, Any], bundle: Any) -> None:
        """Bind deterministic config/data manifest and stage hashes for this run."""
        self._manifest = _run_manifest(cfg, bundle)
        self._legacy_target_sha256 = _digest(_normalized_target_cfg(cfg["target"]))
        self._parents = {}
        self._loaded_stages = {}
        self._ancestor_stage_hashes = {}
        self._last_saved_provenance = None
        self._stage_hashes = {
            stage: _digest(_normalized_stage_cfg(stage, settings, cfg))
            for stage, settings in cfg["stages"].items()
        }
        filenames: dict[str, str] = {}
        stage_to_filename: dict[str, str] = {}
        for key in STAGE_ORDER[:-1]:
            ckpt_name = validate_artifact_filename(
                str(cfg["stages"][key]["checkpoint_name"]),
                field_name=f"stages.{key}.checkpoint_name",
            )
            if ckpt_name in filenames:
                raise ValueError(
                    f"Duplicate checkpoint_name '{ckpt_name}' across stages "
                    f"'{filenames[ckpt_name]}' and '{key}'."
                )
            filenames[ckpt_name] = key
            stage_to_filename[key] = ckpt_name
        self._filenames = filenames
        self._stage_to_filename = stage_to_filename

    @property
    def run_manifest(self) -> dict[str, Any] | None:
        """Return a shallow copy of the current bound run manifest, if any."""
        return dict(self._manifest) if self._manifest is not None else None

    @property
    def last_saved_provenance(self) -> dict[str, Any] | None:
        """Return provenance dict attached to the most recent ``save_checkpoint`` call."""
        return dict(self._last_saved_provenance) if self._last_saved_provenance is not None else None

    def stage_hash(self, stage: str) -> str:
        """Return bound configuration hash for ``stage``."""
        if stage not in self._stage_hashes:
            raise KeyError(f"Stage '{stage}' not bound in artifact manager.")
        return self._stage_hashes[stage]

    def get_lineage_snapshot(self) -> dict[str, Any]:
        """Return current cumulative ancestor stage hashes & parent SHA-256 map."""
        return {
            "run": dict(self._manifest) if self._manifest is not None else None,
            "parents": dict(self._parents),
            "ancestor_stage_hashes": dict(self._ancestor_stage_hashes),
        }

    def _verify_provenance(self, payload: dict[str, Any], filename: str) -> None:
        assert self._manifest is not None
        stage = payload.get("stage")
        provenance = payload.get("provenance")
        if not isinstance(provenance, dict) or not isinstance(provenance.get("parents"), dict):
            raise ValueError(
                f"Checkpoint provenance mismatch for {filename}. "
                "Missing provenance metadata; rerun the producing stage."
            )

        extra = payload.get("extra", {}) or {}
        if (
            stage not in self._stage_hashes
            or stage not in STAGE_ORDER[:-1]
            or stage != self._filenames.get(filename)
            or not self.matches_run(provenance.get("run"))
            or provenance.get("stage_sha256") != self._stage_hashes.get(stage)
            or payload.get("seed") != self._manifest["seed"]
            or extra.get("standardizer") != self._manifest["standardizer"]
        ):
            raise ValueError(
                f"Checkpoint provenance mismatch for {filename}. "
                "Use the original data and configuration or rerun the producing stage."
            )

        parents = provenance["parents"]
        direct_parent = provenance.get("direct_parent")
        ancestor_hashes = provenance.get("ancestor_stage_hashes")
        if not isinstance(ancestor_hashes, dict):
            raise ValueError(
                f"Checkpoint provenance mismatch for {filename}: missing ancestor_stage_hashes."
            )

        if stage == STAGE_ORDER[0]:
            if parents or direct_parent is not None or ancestor_hashes:
                raise ValueError(
                    f"Checkpoint provenance mismatch for base stage {filename}: "
                    "expected empty ancestor lineage."
                )
        else:
            if not parents or not isinstance(direct_parent, dict):
                raise ValueError(
                    f"Checkpoint lineage mismatch for {filename}: missing direct parent lineage."
                )
            parent_stage = direct_parent.get("stage")
            parent_file = direct_parent.get("filename")
            parent_sha = direct_parent.get("sha256")
            if (
                parent_stage not in STAGE_ORDER[:-1]
                or STAGE_ORDER.index(str(parent_stage)) >= STAGE_ORDER.index(stage)
                or not parent_file
                or parents.get(parent_file) != parent_sha
            ):
                raise ValueError(
                    f"Checkpoint lineage mismatch for {filename}: invalid direct_parent {direct_parent!r}."
                )
            if "source_checkpoint" in extra:
                if Path(str(extra["source_checkpoint"])).name != parent_file:
                    raise ValueError(
                        f"Checkpoint lineage mismatch for {filename}: source_checkpoint disagrees with direct_parent."
                    )
            if parent_stage not in ancestor_hashes:
                raise ValueError(
                    f"Checkpoint lineage mismatch for {filename}: ancestor_stage_hashes missing direct parent stage '{parent_stage}'."
                )
            for anc_stage, expected_stage_sha in ancestor_hashes.items():
                if (
                    anc_stage not in self._stage_hashes
                    or STAGE_ORDER.index(anc_stage) >= STAGE_ORDER.index(stage)
                    or expected_stage_sha != self._stage_hashes.get(anc_stage)
                ):
                    raise ValueError(
                        f"Checkpoint provenance mismatch for {filename}: upstream stage '{anc_stage}' configuration changed."
                    )

            # Reject stale runs where an intermediate stage checkpoint exists on disk
            # strictly between direct_parent and this stage, yet was bypassed.
            parent_idx = STAGE_ORDER.index(str(parent_stage))
            cur_idx = STAGE_ORDER.index(stage)
            for mid_stage in STAGE_ORDER[parent_idx + 1 : cur_idx]:
                mid_file = self._stage_to_filename.get(mid_stage)
                if mid_file and mid_file not in parents and self.checkpoint_exists(mid_file):
                    raise ValueError(
                        f"Checkpoint lineage mismatch for {filename}: intermediate checkpoint "
                        f"'{mid_file}' exists on disk but is absent from parents."
                    )

        for name, expected in parents.items():
            # Isolated deployment bundles need not contain training checkpoints.
            if self.checkpoint_exists(name) and file_sha256(self.checkpoint_path(name)) != expected:
                raise ValueError(f"Upstream checkpoint changed: {name}")

        self._parents.update(parents)
        self._parents[filename] = file_sha256(self.checkpoint_path(filename))
        self._loaded_stages[stage] = filename
        self._ancestor_stage_hashes.update(ancestor_hashes)
        self._ancestor_stage_hashes[stage] = str(provenance["stage_sha256"])

    def artifact_path(self, filename: str) -> Path:
        """Return the validated path for a non-checkpoint artifact inside ``experiment_dir``."""
        return self._safe_child_path(filename, field_name="artifact_filename")

    def checkpoint_path(self, filename: str) -> Path:
        """Return the resolved checkpoint path inside the experiment directory."""
        return self._safe_child_path(filename, field_name="checkpoint_name")

    def metrics_path(self, filename: str) -> Path:
        """Return the resolved JSON metrics path inside the experiment directory."""
        return self._safe_child_path(filename, field_name="metrics_name")

    def checkpoint_exists(self, filename: str) -> bool:
        """Check whether a regular checkpoint file exists in the experiment directory."""
        path = self.checkpoint_path(filename)
        return path.exists() and path.is_file()

    def metrics_exists(self, filename: str) -> bool:
        """Check whether a regular metrics JSON file exists in the experiment directory."""
        path = self.metrics_path(filename)
        return path.exists() and path.is_file()

    def save_checkpoint(
        self,
        filename: str,
        model_state_dict: dict[str, Any],
        model_config: dict[str, Any],
        stage: str,
        metrics: dict[str, Any] | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist a stage checkpoint with schema version, contract check, and lineage."""
        out_path = self.checkpoint_path(filename)
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "stage": stage,
            "model_state_dict": model_state_dict,
            "arch_config": model_config,
            "model_config": model_config,
            "metrics": metrics or {},
            "seed": seed,
        }
        if extra is not None:
            payload["extra"] = extra

        if self._manifest is not None:
            if stage not in self._stage_hashes or stage not in STAGE_ORDER[:-1]:
                raise ValueError(f"Unknown or non-checkpoint stage '{stage}'.")
            if stage == STAGE_ORDER[0]:
                parents: dict[str, str] = {}
                direct_parent: dict[str, str] | None = None
                ancestors: dict[str, str] = {}
            else:
                cur_idx = STAGE_ORDER.index(stage)
                eligible_parents = [
                    s for s in self._loaded_stages if STAGE_ORDER.index(s) < cur_idx
                ]
                if not eligible_parents:
                    raise RuntimeError(
                        f"Stage '{stage}' cannot save a bound checkpoint without first loading "
                        "its upstream parent checkpoint through StageArtifactManager."
                    )
                direct_stage = max(eligible_parents, key=lambda s: STAGE_ORDER.index(s))
                direct_file = self._loaded_stages[direct_stage]
                parents = dict(self._parents)
                direct_parent = {
                    "stage": direct_stage,
                    "filename": direct_file,
                    "sha256": parents[direct_file],
                }
                ancestors = {
                    s: h
                    for s, h in self._ancestor_stage_hashes.items()
                    if STAGE_ORDER.index(s) < cur_idx
                }
            payload["provenance"] = {
                "run": self._manifest,
                "parents": parents,
                "direct_parent": direct_parent,
                "stage_sha256": self._stage_hashes[stage],
                "ancestor_stage_hashes": ancestors,
            }
            validate_checkpoint_contract(payload)
            self._last_saved_provenance = payload["provenance"]
        else:
            self._last_saved_provenance = None

        return atomic_torch_save(payload, out_path)

    def load_checkpoint(
        self,
        filename: str,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Safely load a saved stage checkpoint payload and verify contract & lineage."""
        ckpt_path = self.checkpoint_path(filename)
        payload = safe_load_checkpoint_payload(ckpt_path, map_location=map_location)
        if self._manifest is not None:
            validate_checkpoint_contract(payload)
            self._verify_provenance(payload, filename)
        return payload

    def save_metrics(self, filename: str, metrics: dict[str, Any]) -> Path:
        """Atomically serialize stage metrics to formatted JSON."""
        out_path = self.metrics_path(filename)
        return atomic_write_json(out_path, metrics)

    def load_metrics(self, filename: str) -> dict[str, Any]:
        """Load and validate stage metrics JSON safely."""
        path = self.metrics_path(filename)
        if not path.exists():
            raise FileNotFoundError(f"Metrics file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Metrics path is not a regular file: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Corrupted or empty metrics file: {path}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupted JSON metrics file '{path}': {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"Corrupted metrics file '{path}': expected JSON object, got {type(data).__name__}"
            )
        return data

    def load_verified_stage_metrics(
        self,
        metrics_filename: str,
        *,
        stage: str,
        checkpoint_filename: str,
        checkpoint_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Load ``metrics_filename`` and confirm it matches the verified checkpoint on disk."""
        metrics = self.load_metrics(metrics_filename)
        ckpt_sha = file_sha256(self.checkpoint_path(checkpoint_filename))
        if (
            metrics.get("stage") != stage
            or metrics.get("checkpoint_sha256") != ckpt_sha
            or (
                "provenance" in checkpoint_payload
                and metrics.get("provenance") != checkpoint_payload.get("provenance")
            )
        ):
            raise ValueError(
                f"Stale or mismatched metrics in '{metrics_filename}' for checkpoint "
                f"'{checkpoint_filename}'. Rerun stage '{stage}'."
            )
        return metrics

    def resolve_previous_checkpoint(
        self,
        stage_name: str,
        cfg: dict[str, Any],
    ) -> Path | None:
        """Find the latest existing checkpoint produced by any stage prior to ``stage_name``."""
        if stage_name not in STAGE_ORDER:
            raise ValueError(
                f"Unknown stage '{stage_name}'. Expected one of {STAGE_ORDER}."
            )

        stage_idx = STAGE_ORDER.index(stage_name)
        stages_cfg = cfg.get("stages", {})
        for prev_stage in reversed(STAGE_ORDER[:stage_idx]):
            prev_cfg = stages_cfg.get(prev_stage, {})
            ckpt_name = prev_cfg.get("checkpoint_name")
            if ckpt_name and self.checkpoint_exists(str(ckpt_name)):
                return self.checkpoint_path(str(ckpt_name))
        return None
