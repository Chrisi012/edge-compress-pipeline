"""Configurable export parity thresholds, expected file tracking, and integrity checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import math
from dataclasses import asdict, dataclass
from typing import Any

import onnxruntime
import torch

from data import build_dataloaders
from models.deployment import evaluate_deployment
from stages.export.publication import INVENTORY, JOURNAL, verify_inventory
from stages.export.quality import enforce_conversion, enforce_quality, validation_probes
from utils.artifacts import StageArtifactManager, _digest, file_sha256
from utils.hardware import deployment_name

_BASE_KNOWN_EXPORT_FILES: frozenset[str] = frozenset(
    {
        "model.onnx",
        "model_int8.tflite",
        "model_fp32.onnx",
        "model_fp16.onnx",
        "model_int8_qdq.onnx",
        "model_int8_trt_qdq.onnx",
        "model_int8_compact_qdq.onnx",
        "model_int8_compact_trt_qdq.onnx",
        "model_data.h",
        "model_data.cc",
        "sensor_params.h",
        "test_sample.h",
    }
)


@dataclass(frozen=True)
class ParityThresholds:
    """Configurable numerical parity tolerances enforced before finalizing exports."""

    onnx_fp32_max_abs_diff: float = 1e-4
    onnx_fp16_max_abs_diff: float = 2.5e-2
    onnx_qdq_max_diff_steps: float = 2.5
    tflite_max_diff_steps: float = 20.0
    tflite_max_mean_diff_steps: float = 4.0
    min_top1_agreement_pct: float = 99.0
    min_fp_top1_agreement_pct: float = 99.9
    max_metric_drop_pp: float = 0.5
    eval_samples: int = 32

    # Conversion has a separate error budget, in the original eager grid.
    conversion_max_eager_steps: float = 255 * 0.05
    conversion_mean_eager_steps: float = 255 * 0.01

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "eval_samples":
                valid = type(value) is int and value > 0
            else:
                valid = (
                    type(value) in (float, int)
                    and math.isfinite(value)
                    and (value >= 0 if key == "max_metric_drop_pp" else value > 0)
                    and (not key.endswith(("_pct", "_pp")) or value <= 100)
                )
            if not valid:
                raise ValueError(f"Invalid parity.{key}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity thresholds cleanly for export metrics provenance."""
        return asdict(self)


def resolve_parity_thresholds(cfg: dict[str, Any]) -> ParityThresholds:
    """Resolve ``stages.export_edge.parity`` configuration with safe defaults."""
    raw = cfg.get("stages", {}).get("export_edge", {}).get("parity") or {}
    for key in ("min_top1_agreement_pct", "min_fp_top1_agreement_pct", "max_metric_drop_pp"):
        value = raw.get(key)
        if (
            type(value) not in (int, float)
            or not 0 <= value <= 100
            or (value == 0 and key.startswith("min"))
        ):
            raise ValueError(f"Explicit valid export parity.{key} required")
    defaults = ParityThresholds().to_dict()
    if any(key not in defaults or key.startswith("conversion_") for key in raw):
        raise ValueError("Unknown or fixed parity threshold")
    return ParityThresholds(**raw)


def expected_export_filenames(cfg: dict[str, Any]) -> set[str]:
    """Compute the exact set of exported artifact filenames required by ``cfg``."""
    stage_cfg = cfg["stages"]["export_edge"]
    target_name = str(cfg.get("target", {}).get("name", "esp32")).lower()
    arch = str(cfg.get("model", {}).get("architecture", "imu_1d_cnn")).lower()

    expected: set[str] = set()
    if arch == "edge_vision_2d_cnn" or target_name == "gpu_sbc":
        if bool(stage_cfg.get("export_onnx", True)):
            expected.add("model_fp32.onnx")
            expected.add("model_int8_qdq.onnx")
            expected.add("model_int8_compact_qdq.onnx")
            if bool(stage_cfg.get("export_onnx_fp16", True)):
                expected.add("model_fp16.onnx")
            if bool(stage_cfg.get("export_tensorrt_qdq", False)):
                expected.add("model_int8_trt_qdq.onnx")
                expected.add("model_int8_compact_trt_qdq.onnx")
        return expected

    if bool(stage_cfg.get("export_onnx", True)):
        expected.add("model.onnx")
    if bool(stage_cfg.get("export_tflite_int8", True)):
        expected.add("model_int8.tflite")
    if bool(stage_cfg.get("generate_c_array", True)):
        expected.add(str(stage_cfg.get("c_header_name", "model_data.h")))
        expected.add(str(stage_cfg.get("c_source_name", "model_data.cc")))
        expected.add("sensor_params.h")
        expected.add("test_sample.h")
    return expected


def _all_possible_export_filenames(cfg: dict[str, Any]) -> set[str]:
    """Return every standard or configured Stage 4 export filename for cleanup/checks."""
    stage_cfg = cfg.get("stages", {}).get("export_edge", {})
    names = set(_BASE_KNOWN_EXPORT_FILES)
    for key in ("c_header_name", "c_source_name"):
        val = stage_cfg.get(key)
        if isinstance(val, str) and val.strip():
            names.add(val.strip())
    return names


def has_any_export_artifacts_on_disk(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
) -> bool:
    """Return True if Stage 4 metrics or any exported artifact file exists on disk."""
    metrics_name = str(cfg["stages"]["export_edge"]["metrics_name"])
    if (
        artifact_mgr.metrics_exists(metrics_name)
        or artifact_mgr.metrics_exists(INVENTORY)
        or (artifact_mgr.experiment_dir / JOURNAL).exists()
    ):
        return True
    exp_dir = artifact_mgr.experiment_dir
    for fname in _all_possible_export_filenames(cfg) | expected_export_filenames(cfg):
        if (exp_dir / fname).exists():
            return True
    return False


def cleanup_unselected_exports(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    keep_filenames: set[str],
) -> None:
    """Remove stale export binaries from earlier runs not in ``keep_filenames``."""
    candidates = _all_possible_export_filenames(cfg) - set(keep_filenames)
    for fname in candidates:
        candidate = artifact_mgr.artifact_path(fname)
        if candidate.is_file():
            candidate.unlink()


def verify_export_artifacts(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
) -> dict[str, Any]:
    """Verify Stage 4 export metrics, provenance lineage, and SHA-256 digests on disk.

    Raises:
        FileNotFoundError: When Stage 4 is disabled with no export metrics or binaries yet.
        ValueError: When metrics are missing/corrupt, upstream checkpoints or Stage 4
            settings changed, or any exported file is missing/modified/untracked.
    """
    stage_cfg = cfg["stages"]["export_edge"]
    metrics_name = str(stage_cfg["metrics_name"])

    if not artifact_mgr.metrics_exists(metrics_name):
        exp_dir = artifact_mgr.experiment_dir
        stray = [
            fname
            for fname in sorted(
                _all_possible_export_filenames(cfg) | expected_export_filenames(cfg)
            )
            if (exp_dir / fname).exists()
        ]
        if stray:
            raise ValueError(
                f"Export provenance mismatch: '{metrics_name}' is missing while exported "
                f"artifact(s) exist on disk ({stray}). Rerun Stage 4."
            )
        raise FileNotFoundError(
            f"Stage 'export_edge' is disabled and '{metrics_name}' does not exist."
        )

    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)

    ckpt_name = str(stage_cfg["checkpoint_name"])
    ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location="cpu")
    ckpt_sha = file_sha256(artifact_mgr.checkpoint_path(ckpt_name))

    metrics = artifact_mgr.load_metrics(metrics_name)
    if metrics.get("evaluation_split") != "val":
        raise ValueError("Export provenance mismatch: validation gates required. Rerun Stage 4.")
    if metrics.get("stage") != "export_edge" or metrics.get("source_sha256") != ckpt_sha:
        raise ValueError("Export provenance mismatch. Rerun Stage 4.")

    ckpt_prov = ckpt.get("provenance", {})
    expected_ancestors = {
        **ckpt_prov.get("ancestor_stage_hashes", {}),
        str(ckpt.get("stage", "quantize_qat")): ckpt_prov.get("stage_sha256"),
    }
    exp_prov = metrics.get("provenance")
    if (
        not isinstance(exp_prov, dict)
        or exp_prov.get("stage") != "export_edge"
        or not artifact_mgr.matches_run(exp_prov.get("run"))
        or exp_prov.get("stage_sha256") != artifact_mgr.stage_hash("export_edge")
        or exp_prov.get("ancestor_stage_hashes") != expected_ancestors
    ):
        raise ValueError(
            "Export provenance mismatch: run or stage configuration changed. Rerun Stage 4."
        )

    expected_files = expected_export_filenames(cfg)
    recorded_hashes = metrics.get("artifact_sha256")
    if not isinstance(recorded_hashes, dict) or set(recorded_hashes.keys()) != expected_files:
        raise ValueError(
            f"Export provenance mismatch: expected artifacts {sorted(expected_files)}, "
            f"recorded {sorted(recorded_hashes.keys()) if isinstance(recorded_hashes, dict) else recorded_hashes!r}. "
            "Rerun Stage 4."
        )

    for filename, digest in recorded_hashes.items():
        path = artifact_mgr.artifact_path(filename)
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Export provenance mismatch for {filename}. Rerun Stage 4.")

    stale_files = [
        fname
        for fname in sorted(_all_possible_export_filenames(cfg) - expected_files)
        if (artifact_mgr.experiment_dir / fname).exists()
    ]
    if stale_files:
        raise ValueError(
            f"Export provenance mismatch: unexpected stale artifact(s) on disk: {stale_files}. Rerun Stage 4."
        )

    verify_inventory(artifact_mgr, metrics_name, metrics)
    thr = resolve_parity_thresholds(cfg)
    x, y, indices = validation_probes(bundle, thr.eval_samples)
    validate_evidence(
        metrics, ckpt, thr, indices, probe_identity(x, y, indices, cfg["experiment"]["seed"])
    )
    if metrics.get("runtime") != runtime_identity(cfg):
        raise ValueError("Export provenance mismatch: execution runtime")
    if deployment_name(cfg) in expected_files:
        updated = evaluate_deployment(
            cfg, artifact_mgr.experiment_dir, metrics, bundle.input_shape,
            checkpoint=ckpt, validation=bundle.datasets["val"],
        )
        recorded = metrics.get("hardware", {}).get("resources", {})
        if any(recorded.get(k) != v for k, v in updated["resources"].items() if k != "memory"):
            raise ValueError("Export provenance mismatch: hardware resource geometry")
        metrics["hardware"] = updated
    return metrics


def runtime_identity(cfg):
    info = dict(
        onnxruntime=onnxruntime.__version__,
        provider="CPUExecutionProvider",
        optimization="ORT_ENABLE_BASIC",
        intra_op_threads=1,
        torch=str(torch.__version__),
    )
    if cfg["target"]["name"] == "esp32":
        info["litert"] = (
            importlib.metadata.version("ai-edge-litert")
            if importlib.util.find_spec("ai_edge_litert") is not None
            else None
        )
    return info


def probe_identity(inputs, labels, indices, seed):
    digest = hashlib.sha256(_digest([indices, labels.tolist(), list(inputs.shape), seed]).encode())
    digest.update(inputs.contiguous().numpy().tobytes())
    return digest.hexdigest()


_ONNX_KEYS = {
    "model.onnx": "onnx",
    "model_fp32.onnx": "onnx_fp32",
    "model_fp16.onnx": "onnx_fp16",
    "model_int8_qdq.onnx": "onnx_int8_qdq",
    "model_int8_trt_qdq.onnx": "onnx_tensorrt_qdq",
    "model_int8_compact_qdq.onnx": "onnx_compact_qdq",
    "model_int8_compact_trt_qdq.onnx": "onnx_compact_trt_qdq",
}


def validate_evidence(metrics, checkpoint, gates, indices, probe_id):
    """Check mandatory parity evidence both before publication and at reuse."""

    def require(ok):
        if not ok:
            raise ValueError("Export provenance mismatch: missing or invalid parity evidence")

    def check(q, *, floating=False, leg="wrapper_to_graph"):
        require(isinstance(q, dict) and q.get("samples") == len(indices))
        require(
            all(
                k in q
                for k in (
                    "reference",
                    "candidate",
                    "per_class_disagreements",
                    "per_class_samples",
                    "relative_l1",
                    "disagreements",
                )
            )
        )
        for unit in ["abs_diff"] if floating else ["abs_diff", "diff_steps"]:
            for stat in ("mean", "p95", "p99", "max"):
                value = q.get(f"{stat}_{unit}")
                require(type(value) in (float, int) and math.isfinite(value) and value >= 0)
        enforce_quality(q, gates, floating=floating, leg=leg)

    params = checkpoint["extra"]["quant_params"]
    require(metrics.get("arch_config") == checkpoint["arch_config"])
    require(metrics.get("quant_params") == params)
    require(metrics.get("parity_thresholds") == gates.to_dict())
    require(
        metrics.get("probe_sha256") == probe_id and metrics.get("validation_indices") == indices
    )
    for filename in metrics["artifact_sha256"]:
        if filename == "model_int8.tflite":
            entry = metrics.get("tflite", {})
            checked = metrics["runtime"].get("litert") is not None
            require(entry.get("litert_checked") is checked)
            if checked:
                check(entry.get("validation_quality"), leg="eager_to_litert")
                require(entry.get("litert_max_diff_steps", math.inf) <= gates.tflite_max_diff_steps)
                require(
                    entry.get("litert_mean_diff_steps", math.inf)
                    <= gates.tflite_max_mean_diff_steps
                )
        if filename not in _ONNX_KEYS:
            continue
        entry = metrics.get(_ONNX_KEYS[filename], {})
        require(
            entry.get("checker_passed") is True and entry.get("eval_probes") == len(indices) + 2
        )
        q = entry.get("validation_quality")
        floating = filename in ("model_fp32.onnx", "model_fp16.onnx")
        check(q, floating=floating)
        if floating:
            limit = (
                gates.onnx_fp16_max_abs_diff if "fp16" in filename else gates.onnx_fp32_max_abs_diff
            )
            require(entry.get("ort_max_abs_diff", math.inf) <= limit)
            continue
        require(entry.get("ort_max_diff_steps", math.inf) <= gates.onnx_qdq_max_diff_steps)
        require(entry.get("ort_graph_optimization") == "ORT_ENABLE_BASIC")
        comparisons = entry.get("comparisons", {})
        require(comparisons.get("wrapper_to_graph") == q)
        scales = entry.get("activation_scales")
        require(
            isinstance(scales, list)
            and len(scales) == len(params["blocks"]) + 2
            and all(type(v) is float and math.isfinite(v) and v > 0 for v in scales)
        )
        require(entry.get("output_step") == q.get("output_step") == scales[-1])
        for leg in ("eager_to_graph", "eager_to_wrapper"):
            result = comparisons.get(leg)
            check(result, leg=leg)
            require(result.get("output_step") == params["classifier"]["output_scale"])
            enforce_conversion(result, gates, leg)
