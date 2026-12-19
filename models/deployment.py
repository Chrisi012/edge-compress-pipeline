"""Resource accounting tied to a specific export and its structural model."""

from pathlib import Path

from models import build_model, profile_model
from models.graph_geometry import verify_geometry
from models.liveness import deployment_memory
from utils.artifacts import file_sha256
from utils.hardware import assess, deployment_name, read_measurements


def evaluate_deployment(
    cfg: dict, directory: Path, export: dict, input_shape: tuple, *, checkpoint: dict
) -> dict:
    name = deployment_name(cfg)
    path = directory / name
    if (
        name not in export["artifact_sha256"]
        or file_sha256(path) != export["artifact_sha256"][name]
    ):
        raise ValueError(f"Missing or changed deployment artifact {name}")
    arch = checkpoint["arch_config"]
    if export.get("arch_config") != arch:
        raise ValueError("Export provenance mismatch: checkpoint geometry changed")
    profile = profile_model(build_model(arch), input_shape)
    for artifact in export["artifact_sha256"]:
        if artifact.endswith((".onnx", ".tflite")):
            verify_geometry(directory / artifact, arch, input_shape, profile)
    opt = cfg.get("optimization", {})
    resources = dict(
        representation="deployment",
        model_bytes=path.stat().st_size,
        filename=name,
        sha256=export["artifact_sha256"][name],
        artifact_bytes=path.stat().st_size,
        macs=profile.total_macs,
        weight_bytes_int8_est=profile.weight_bytes_int8_est,
        structural_int8_activation_bytes=profile.peak_sram_bytes_int8,
        memory=deployment_memory(path, opt.get("workspace_bytes")),
    )
    result = _assessment(cfg, resources)
    if path.suffix == ".tflite" and export["tflite"].get("litert_checked") is not True:
        compliance = result["compliance"]
        if compliance["status"] != "infeasible":
            compliance.update(status="unverified", feasible=False, reason="missing_litert_parity")
    return result


def evaluate_checkpoint(cfg: dict, path: Path, profile) -> dict:
    """FP32 research control with structural estimates, no runtime graph."""
    quantized = path.name == cfg["stages"]["quantize_qat"]["checkpoint_name"]
    peak = profile.peak_sram_bytes_int8 if quantized else profile.peak_sram_bytes_fp32
    resources = dict(
        representation="checkpoint",
        checkpoint_bytes=path.stat().st_size,
        model_bytes=None,
        filename=path.name,
        sha256=file_sha256(path),
        artifact_bytes=path.stat().st_size,
        macs=profile.total_macs,
        **(
            {"weight_bytes_int8_est": profile.weight_bytes_int8_est}
            if quantized
            else {"weight_bytes_fp32": profile.weight_bytes_fp32}
        ),
        memory=dict(
            method="structural_int8" if quantized else "structural_fp32",
            peak_activation_bytes=peak,
            peak_with_workspace_bytes=peak,
            unknown_workspace_ops=["unexported"],
        ),
    )
    # A training checkpoint cannot satisfy a runtime deployment gate.
    return dict(
        resources=resources,
        target=cfg["target"],
        compliance=dict(
            status="unverified",
            feasible=False,
            reason="unexported_checkpoint",
            measured={},
            checks={},
        ),
    )


def _assessment(cfg: dict, resources: dict) -> dict:
    return dict(
        resources=resources,
        compliance=assess(cfg, resources, read_measurements(cfg)),
        target=cfg["target"],
        device_id=cfg.get("optimization", {}).get("device_id"),
    )
