"""Portable per-seed evidence for controlled ablations."""

import copy
import importlib.metadata
import json
import platform
from pathlib import Path

import torch

from stages.export.integrity import expected_export_filenames
from utils.artifacts import _digest, _run_manifest, atomic_write_json, file_sha256
from utils.training import resolve_device

SCHEMA = 5


def _versions():
    result = {"python": platform.python_version()}
    for package in (
        "numpy",
        "scipy",
        "torch",
        "torch-pruning",
        "onnx",
        "onnxruntime",
        "ai-edge-litert",
        "flatbuffers",
        "tflite",
        "pillow",
    ):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def cache_identity(cfg, bundle, ratio, scratch):
    """Hash the loaded ordered splits once, including fitted preprocessing state."""
    canonical = copy.deepcopy(cfg)
    canonical["experiment"].pop("artifacts_dir", None)
    canonical["stages"]["prune"]["target_ratio"] = ratio
    for section, key in (
        ("data", "dataset_path"),
        ("data", "geo_metadata_path"),
        ("optimization", "measurements"),
        ("optimization", "runtime_validation"),
    ):
        settings = canonical.get(section, {})
        value = settings.pop(key, None)
        if value:
            path = Path(value)
            # Directory datasets are covered by the ordered, normalized split tensors.
            if path.is_file():
                settings[key + "_sha256"] = file_sha256(path)
            elif key != "dataset_path" or not path.is_dir():
                raise FileNotFoundError(path)

    stage3 = importlib.import_module("stages.3_quantize_qat")
    requested = cfg["stages"]["quantize_qat"].get("backend", "qnnpack")
    device = resolve_device(cfg["experiment"].get("device", "cpu"))
    return dict(
        schema=SCHEMA,
        configuration_sha256=_digest(canonical),
        compact_scratch=scratch,
        run=_run_manifest(cfg, bundle),
        versions=_versions(),
        quantization_backend=stage3.resolve_quantization_backend(requested, warn=False),
        training_device=str(device),
        os=platform.system(),
        machine=platform.machine(),
        cuda=torch.version.cuda if device.type == "cuda" else None,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )


def _files(root, cfg):
    """Reconstruct the inventory from disk rather than trusting paths in JSON."""
    files = {}
    required = expected_export_filenames(cfg)
    metrics = cfg["stages"]["export_edge"]["metrics_name"]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.is_symlink():
            raise ValueError("Symlinked ablation directory")
        names = {s["checkpoint_name"] for s in cfg["stages"].values()
                 if (folder / s["checkpoint_name"]).is_file()}
        if folder.name.startswith(("04_", "05_", "06_")):
            names.update(cfg["stages"][k]["checkpoint_name"] for k in ("quantize_qat","retrain"))
            if (folder / metrics).is_file():
                names.update(required | {metrics, "export_inventory.json", "hardware_report.json"})
        for name in sorted(names):
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing ablation artifact {path}")
            files[path.relative_to(root).as_posix()] = file_sha256(path)
    return files


def save_seed(path, cfg, identity, result):
    payload = dict(identity=identity, artifacts=_files(path.parent, cfg), result=result)
    atomic_write_json(path, {**payload, "payload_sha256": _digest(payload)})
    return payload["artifacts"]


def load_seed(path, cfg, identity):
    """Fail closed without deleting a previous experiment on a resume mismatch."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        digest = payload.pop("payload_sha256")
        if digest != _digest(payload) or identity != payload["identity"]:
            raise ValueError("changed data, configuration, environment or result")
        result = payload["result"]
        if (
            result["seed"] != identity["seed"]
            or len(result["rows"]) != 7 + int(identity["compact_scratch"])
            or not payload["artifacts"]
            or payload["artifacts"] != _files(path.parent, cfg)
        ):
            raise ValueError("incomplete or modified seed artifacts")
        return result, payload["artifacts"]
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"Invalid ablation cache {path}: {exc}. Use a fresh output directory."
        ) from exc
