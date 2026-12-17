"""Resource accounting tied to a specific export and its structural model."""

from pathlib import Path

from models import build_model, profile_model
from models.liveness import deployment_memory
from utils.artifacts import file_sha256
from utils.hardware import assess, deployment_name, read_measurements


def evaluate_deployment(cfg: dict, directory: Path, export: dict, input_shape: tuple) -> dict:
    name = deployment_name(cfg)
    path = directory / name
    if (
        name not in export["artifact_sha256"]
        or file_sha256(path) != export["artifact_sha256"][name]
    ):
        raise ValueError(f"Missing or changed deployment artifact {name}")
    profile = profile_model(build_model(export["arch_config"]), input_shape)
    opt = cfg.get("optimization", {})
    resources = dict(
        filename=name,
        sha256=export["artifact_sha256"][name],
        artifact_bytes=path.stat().st_size,
        macs=profile.total_macs,
        weight_bytes_int8_est=profile.weight_bytes_int8_est,
        structural_int8_activation_bytes=profile.peak_sram_bytes_int8,
        memory=deployment_memory(path, opt.get("workspace_bytes")),
    )
    return _assessment(cfg, resources)


def evaluate_checkpoint(cfg: dict, path: Path, profile) -> dict:
    """FP32 research control with structural estimates, no runtime graph."""
    peak = profile.peak_sram_bytes_fp32
    resources = dict(
        filename=path.name,
        sha256=file_sha256(path),
        artifact_bytes=path.stat().st_size,
        macs=profile.total_macs,
        weight_bytes_fp32=profile.weight_bytes_fp32,
        memory=dict(
            method="structural_fp32",
            peak_activation_bytes=peak,
            peak_with_workspace_bytes=peak,
            unknown_workspace_ops=["unexported"],
        ),
    )
    return _assessment(cfg, resources)


def _assessment(cfg: dict, resources: dict) -> dict:
    return dict(
        resources=resources,
        compliance=assess(cfg, resources, read_measurements(cfg)),
        target=cfg["target"],
        device_id=cfg.get("optimization", {}).get("device_id"),
    )
