"""Resource accounting tied to a specific export and its structural model."""

from pathlib import Path

import onnx

from deployment.evidence import sample_hash
from models import build_model, profile_model
from models.graph_geometry import verify_geometry
from models.liveness import deployment_memory
from utils.artifacts import file_sha256, split_digest
from utils.hardware import assess, deployment_name, read_measurements


def compute_ops(path):
    nodes = [
        n
        for n in onnx.load(path).graph.node
        if n.op_type
        not in {"Constant", "Identity", "QuantizeLinear", "DequantizeLinear", "Flatten", "Reshape"}
    ]
    expected = {n.name: n.op_type for n in nodes}
    if not expected or "" in expected or len(expected) != len(nodes):
        raise ValueError("Unnamed or ambiguous compute operators")
    return expected


def acceptance_contract(path, export, val):
    samples = val.x.detach().cpu().numpy()
    common = dict(
        split_sha256=split_digest(val),
        samples=len(val),
        classes=export["arch_config"]["num_classes"],
    )
    if path.suffix == ".tflite":
        golden = export.get("test_sample")
        if not golden:
            return None
        return dict(
            **common,
            golden_sha256=export["artifact_sha256"]["test_sample.h"],
            indices=golden["golden_indices"],
            expected=golden["golden_predictions"],
            input_sha256=sample_hash(samples, golden),
        )
    key = "onnx_compact_trt_qdq" if "compact" in path.name else "onnx_tensorrt_qdq"
    if "trt_qdq" not in path.name:
        return None
    return dict(
        **common,
        expected_ops=compute_ops(path),
        output_step=export[key]["output_step"],
        input_sha256=sample_hash(samples),
    )


def evaluate_deployment(
    cfg: dict, directory: Path, export: dict, input_shape: tuple, *, checkpoint: dict, validation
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
        acceptance=acceptance_contract(path, export, validation),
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
