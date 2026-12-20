"""Stage 4: Target-aware edge export orchestrator with transactional parity checks.

Export Targets:
    1. **MCU / ESP32 (`imu_1d_cnn`)**:
       - Static ``(1, C_in, T)`` QDQ ONNX (``model.onnx``) verified with
         ``onnx.checker`` and ``onnxruntime``.
       - INT8 TFLite FlatBuffer (``model_int8.tflite``, ``TFL3``) verified structurally
         and numerically against PyTorch INT8 (via ``ai-edge-litert`` when available)
         before any file is promoted to the experiment directory.
       - ESP32 / TFLM C++17 sources (``model_data.h``, ``model_data.cc``,
         ``sensor_params.h``, ``test_sample.h``).
    2. **Edge GPU / SBC (`edge_vision_2d_cnn`)**:
       - Static ``(1, C_in, H, W)`` BN-folded FP32/FP16 ONNX and affine/TRT QDQ INT8
         ONNX graphs verified with ``onnx.checker`` and ``onnxruntime``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from data import build_dataloaders
from models.deployment import evaluate_deployment
from stages.export import (
    FoldedFP32VisionNet,
    FoldedQDQIMUNet,
    FoldedQDQVisionNet,
    ParityThresholds,
    _check_signed_qdq,
    _escape_cpp_str,
    _FoldedQDQBlock,
    _FoldedQDQBlock2d,
    _format_cpp_float,
    _make_frozen_fake_quant,
    _signed_activation,
    build_tflite_v3_int8_flatbuffer,
    cleanup_unselected_exports,
    expected_export_filenames,
    export_onnx_qdq,
    export_vision_fp_onnx,
    export_vision_qdq_onnx,
    generate_c_byte_array,
    generate_sensor_params_header,
    generate_test_sample_header,
    has_any_export_artifacts_on_disk,
    resolve_parity_thresholds,
    verify_export_artifacts,
    verify_tflite_flatbuffer_structure,
    verify_tflite_int8_parity,
)
from stages.export.integrity import (
    _all_possible_export_filenames,
    probe_identity,
    runtime_identity,
    validate_evidence,
)
from stages.export.publication import INVENTORY, publish, recover
from stages.export.quality import ExportQualityError, ParityAudit
from stages.export.quality import validation_probes as _validation_probes
from utils.artifacts import StageArtifactManager, atomic_write_bytes, atomic_write_json, file_sha256
from utils.hardware import deployment_name
from utils.training import load_model_from_checkpoint

_stage3 = importlib.import_module("stages.3_quantize_qat")
extract_folded_fp32_state_dict = _stage3.extract_folded_fp32_state_dict
extract_quant_params = _stage3.extract_quant_params
load_quantized_model_from_checkpoint = _stage3.load_quantized_model_from_checkpoint
load_quantized_imunet_from_checkpoint = load_quantized_model_from_checkpoint

logger = logging.getLogger("edge_compress.stage4_export_edge")

__all__ = [
    "FoldedFP32VisionNet",
    "FoldedQDQIMUNet",
    "FoldedQDQVisionNet",
    "ParityThresholds",
    "_FoldedQDQBlock",
    "_FoldedQDQBlock2d",
    "_check_signed_qdq",
    "_escape_cpp_str",
    "_format_cpp_float",
    "_make_frozen_fake_quant",
    "_resolve_fp32_folded_state",
    "_signed_activation",
    "build_tflite_v3_int8_flatbuffer",
    "cleanup_unselected_exports",
    "expected_export_filenames",
    "export_onnx_qdq",
    "export_vision_fp_onnx",
    "export_vision_qdq_onnx",
    "extract_folded_fp32_state_dict",
    "extract_quant_params",
    "generate_c_byte_array",
    "generate_sensor_params_header",
    "generate_test_sample_header",
    "has_any_export_artifacts_on_disk",
    "load_quantized_imunet_from_checkpoint",
    "load_quantized_model_from_checkpoint",
    "resolve_parity_thresholds",
    "run",
    "verify_export_artifacts",
    "verify_tflite_flatbuffer_structure",
    "verify_tflite_int8_parity",
]

_PATH_KEYS: tuple[str, ...] = (
    "onnx_path",
    "tflite_path",
    "c_header_path",
    "c_source_path",
    "sensor_params_header_path",
    "test_sample_header_path",
)


def _resolve_fp32_folded_state(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    checkpoint: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Only export FP weights from the verified pre-quantization parent."""
    _ = cfg
    source = Path(checkpoint["extra"]["source_checkpoint"]).name
    if source not in checkpoint["provenance"]["parents"]:
        raise ValueError("Missing FP32 parent in quantization provenance")
    src_ckpt = artifact_mgr.load_checkpoint(source, map_location="cpu")
    fp32_model = load_model_from_checkpoint(src_ckpt, device="cpu").eval()
    fp32_model.fuse_model()
    sd = fp32_model.state_dict()
    return {
        k: v.detach().cpu().clone()
        for k, v in sd.items()
        if k.endswith(
            (".conv.weight", ".conv.bias", "classifier.weight", "classifier.bias")
        )
    }


def _rewrite_promoted_paths(
    export_metrics: dict[str, Any],
    artifact_mgr: StageArtifactManager,
) -> None:
    """Rewrite temporary staging paths in ``export_metrics`` to promoted final paths."""
    for item in export_metrics.values():
        if not isinstance(item, dict):
            continue
        for key in _PATH_KEYS:
            if key in item and isinstance(item[key], str):
                fname = Path(item[key]).name
                item[key] = str(artifact_mgr.artifact_path(fname))


def _finish_parity(audit, exp_dir, metrics):
    """Keep immutable rejection diagnostics outside the published artifact set."""
    if not audit.failures:
        return
    report = {
        "status": "rejected",
        "target": metrics["target"],
        "evaluation_split": metrics["evaluation_split"],
        "validation_indices": metrics["validation_indices"],
        "source_sha256": metrics["source_sha256"],
        "probe_sha256": metrics["probe_sha256"],
        "runtime": metrics["runtime"],
        "parity_thresholds": metrics["parity_thresholds"],
        "comparisons": audit.comparisons,
        "failures": audit.failures,
    }
    path = exp_dir.parent / f"{exp_dir.name}.rejected-{uuid4().hex}.json"
    atomic_write_json(path, report)
    raise ExportQualityError(
        f"{' | '.join(audit.failures)} (diagnostics: {path.name})", diagnostics=report
    )


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *,
    validation_only: bool = False,
    screen_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 4 target-aware edge export (TFLM for ESP32 or ONNX for GPU SBC)."""
    stage_cfg = cfg["stages"]["export_edge"]
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    # Adaptive search uses disposable, fresh directories. Its partial inventory
    # cannot qualify as a normal Stage 4 package or replace an existing one.
    if screen_only and (not validation_only or not enabled or any(
        artifact_mgr.artifact_path(name).exists()
        for name in _all_possible_export_filenames(cfg) | {metrics_name, INVENTORY, "hardware_report.json"}
    )):
        raise ValueError("A screen requires validation-only export into a fresh directory")
    sample_split = "val"
    if not enabled:
        data_bundle = data_bundle or build_dataloaders(cfg)
        metrics = verify_export_artifacts(cfg, artifact_mgr, data_bundle=data_bundle)
        logger.info("[Stage 4] Verified existing export metrics '%s'", metrics_name)
        return metrics

    possible = _all_possible_export_filenames(cfg)
    recover(artifact_mgr, possible | {INVENTORY, metrics_name, "hardware_report.json"})
    ckpt_name = str(stage_cfg.get("checkpoint_name", "quantized_qat.pth"))
    if artifact_mgr.checkpoint_exists(ckpt_name):
        ckpt_path = artifact_mgr.checkpoint_path(ckpt_name)
    else:
        resolved = artifact_mgr.resolve_previous_checkpoint("export_edge", cfg)
        if resolved is None:
            raise FileNotFoundError(
                f"No quantized checkpoint found for Stage 4 in {artifact_mgr.experiment_dir}"
            )
        ckpt_path = resolved

    data_bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, data_bundle)
    ckpt = artifact_mgr.load_checkpoint(ckpt_path.name, map_location="cpu")
    arch_config = ckpt.get("arch_config") or ckpt["model_config"]
    arch = str(arch_config.get("architecture", "imu_1d_cnn"))
    target_name = str(cfg.get("target", {}).get("name", "esp32"))
    extra = ckpt.get("extra", {})

    thresholds = resolve_parity_thresholds(cfg)
    eval_inputs, eval_labels, probe_indices = _validation_probes(data_bundle, thresholds.eval_samples)
    seed = int(cfg["experiment"]["seed"])
    probe_id = probe_identity(eval_inputs, eval_labels, probe_indices, seed)
    flash_budget_kb = float(cfg["target"]["flash_budget_kb"])
    arena_budget_kb = float(cfg["target"]["arena_budget_kb"])

    int8_model = load_quantized_model_from_checkpoint(ckpt)
    quant_params = extract_quant_params(int8_model)
    folded_state = extract_folded_fp32_state_dict(int8_model)
    with torch.inference_mode():
        eager_logits = torch.cat([int8_model(x) for x in eval_inputs.split(1)]).numpy()

    exp_dir = artifact_mgr.experiment_dir
    source_sha = file_sha256(ckpt_path)
    ckpt_prov = ckpt.get("provenance") or {}
    export_metrics: dict[str, Any] = {
        "stage": "export_edge",
        "target": target_name,
        "source_checkpoint": str(ckpt_path),
        "source_sha256": source_sha,
        "arch_config": arch_config,
        "parity_thresholds": thresholds.to_dict(),
        "evaluation_split": sample_split,
        "validation_indices": probe_indices,
        "quant_params": quant_params,
        "probe_sha256": probe_id,
        "runtime": runtime_identity(cfg),
    }

    expected_files = expected_export_filenames(cfg)
    if screen_only:
        selected = deployment_name(cfg)
        # Compact serialization also requires its exact source graph to pass.
        expected_files = {selected, selected.replace("_compact_", "_")}
        if not expected_files <= expected_export_filenames(cfg):
            raise ValueError("Screen deployment is disabled")
        export_metrics["scope"] = "adaptive_validation_only"
    final_targets = {fname: artifact_mgr.artifact_path(fname) for fname in expected_files}

    # Stage all exported files inside an isolated temporary directory so any parity,
    # FlatBuffer, or budget failure aborts cleanly without partial files on disk.
    with tempfile.TemporaryDirectory(dir=exp_dir, prefix=".tmp_export_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        audit = ParityAudit(tmp_dir)
        staged_files: list[tuple[Path, Path]] = []

        if arch == "edge_vision_2d_cnn" or target_name == "gpu_sbc":
            if bool(stage_cfg.get("export_onnx", True)):
                opset = int(stage_cfg.get("onnx_opset", 17))
                if not screen_only:
                    fp32_folded_state = _resolve_fp32_folded_state(cfg, artifact_mgr, ckpt)
                    for precision in ("fp32", "fp16"):
                        dest = tmp_dir / f"model_{precision}.onnx"
                        if dest.name not in expected_files:
                            continue
                        export_metrics[f"onnx_{precision}"] = export_vision_fp_onnx(
                            arch_config=arch_config,
                            folded_state=fp32_folded_state,
                            onnx_path=dest,
                            fp16=precision == "fp16",
                            opset_version=opset,
                            eval_inputs=eval_inputs,
                            eval_labels=eval_labels,
                            seed=seed,
                            thresholds=thresholds, _audit=audit,
                        )
                        staged_files.append((dest, final_targets[dest.name]))

                for signed, mode, key in (
                    (False, "qdq", "onnx_int8_qdq"),
                    (True, "trt_qdq", "onnx_tensorrt_qdq"),
                ):
                    original = tmp_dir / f"model_int8_{mode}.onnx"
                    if original.name not in expected_files:
                        continue
                    for compact in (False, True):
                        dest = tmp_dir / f"model_int8_compact_{mode}.onnx" if compact else original
                        if dest.name not in expected_files:
                            continue
                        info = export_vision_qdq_onnx(
                            arch_config=arch_config, folded_state=folded_state,
                            quant_params=quant_params, onnx_path=dest, opset_version=opset,
                            tensorrt=signed, compact_source=original if compact else None,
                            eval_inputs=eval_inputs, eval_labels=eval_labels,
                            eager_logits=eager_logits, seed=seed, thresholds=thresholds, _audit=audit,
                        )
                        export_metrics[f"onnx_compact_{mode}" if compact else key] = info
                        staged_files.append((dest, final_targets[dest.name]))
                if not screen_only:
                    export_metrics["onnx"] = export_metrics["onnx_int8_qdq"]

            _finish_parity(audit, exp_dir, export_metrics)
            logger.info(
                "[Stage 4] GPU/SBC export complete | FP32 ONNX=%.2f KB | FP16 ONNX=%.2f KB | INT8 QDQ ONNX=%.2f KB (TFLite/C-array skipped)",
                export_metrics.get("onnx_fp32", {}).get("onnx_size_kb", 0.0),
                export_metrics.get("onnx_fp16", {}).get("onnx_size_kb", 0.0),
                export_metrics.get("onnx_int8_qdq", {}).get("onnx_size_kb", 0.0),
            )
        else:
            if "model.onnx" in expected_files:
                tmp_onnx = tmp_dir / "model.onnx"
                onnx_info = export_onnx_qdq(
                    arch_config=arch_config,
                    folded_state=folded_state,
                    quant_params=quant_params,
                    onnx_path=tmp_onnx,
                    eager_logits=eager_logits,
                    opset_version=int(stage_cfg.get("onnx_opset", 17)),
                    eval_inputs=eval_inputs,
                    eval_labels=eval_labels,
                    seed=seed,
                    thresholds=thresholds, _audit=audit,
                )
                export_metrics["onnx"] = onnx_info
                staged_files.append((tmp_onnx, final_targets["model.onnx"]))

            tflite_bytes: bytes | None = None
            tfl_parity: dict[str, Any] | None = None
            need_tflite = bool(stage_cfg.get("export_tflite_int8", True)) or bool(
                stage_cfg.get("generate_c_array", True)
            )
            if need_tflite:
                has_external = any(
                    importlib.util.find_spec(pkg) is not None
                    for pkg in ("ai_edge_torch", "onnx2tf")
                )
                if not has_external:
                    logger.info(
                        "[Stage 4] ai_edge_torch/onnx2tf not installed; using deterministic "
                        "INT8 TFLite v3 (TFL3) FlatBuffer builder."
                    )
                tflite_bytes = build_tflite_v3_int8_flatbuffer(
                    int8_model=int8_model,
                    arch_config=arch_config,
                    quant_params=quant_params,
                )
                magic = tflite_bytes[4:8].decode("ascii", errors="replace")
                if magic != "TFL3":
                    raise RuntimeError(f"Generated .tflite invalid magic header: {magic!r}")
                tfl_parity = verify_tflite_int8_parity(
                    tflite_bytes,
                    int8_model,
                    eval_inputs=eval_inputs,
                    eval_labels=eval_labels,
                    thresholds=thresholds, _audit=audit,
                )
            _finish_parity(audit, exp_dir, export_metrics)
            if tflite_bytes is not None and tfl_parity is not None:
                tflite_kb = len(tflite_bytes) / 1024.0
                peak_sram_kb = float(tfl_parity["peak_adjacent_int8_bytes"]) / 1024.0
                if not validation_only and tflite_kb > flash_budget_kb:
                    raise ValueError(
                        f"Exported TFLite size ({tflite_kb:.2f} KB) exceeds "
                        f"target.flash_budget_kb ({flash_budget_kb:.2f} KB)"
                    )
                if not validation_only and peak_sram_kb > arena_budget_kb:
                    raise ValueError(
                        f"Exported TFLite peak adjacent tensor footprint ({peak_sram_kb:.2f} KB) "
                        f"exceeds target.arena_budget_kb ({arena_budget_kb:.2f} KB)"
                    )

            if bool(stage_cfg.get("export_tflite_int8", True)):
                assert tflite_bytes is not None and tfl_parity is not None
                tmp_tflite = tmp_dir / "model_int8.tflite"
                atomic_write_bytes(tmp_tflite, tflite_bytes)
                staged_files.append((tmp_tflite, final_targets["model_int8.tflite"]))
                tfl_entry: dict[str, Any] = {
                    "peak_adjacent_int8_bytes": tfl_parity["peak_adjacent_int8_bytes"],
                    "tflite_path": str(tmp_tflite),
                    "tflite_backend": "flatbuffers_tfl3_int8",
                    "tflite_magic": "TFL3",
                    "tflite_size_bytes": len(tflite_bytes),
                    "tflite_size_kb": len(tflite_bytes) / 1024.0,
                    "tensor_count": tfl_parity["tensor_count"],
                    "operator_count": tfl_parity["operator_count"],
                    "litert_checked": bool(tfl_parity.get("litert_checked", False)),
                }
                for key in (
                    "validation_quality",
                    "litert_eval_samples",
                    "litert_max_abs_diff",
                    "litert_max_diff_steps",
                    "litert_mean_diff_steps",
                    "litert_top1_agreement_pct",
                ):
                    if key in tfl_parity:
                        tfl_entry[key] = tfl_parity[key]
                export_metrics["tflite"] = tfl_entry

            if not screen_only and bool(stage_cfg.get("generate_c_array", True)):
                assert tflite_bytes is not None
                hdr_name = str(stage_cfg.get("c_header_name", "model_data.h"))
                src_name = str(stage_cfg.get("c_source_name", "model_data.cc"))
                tmp_header = tmp_dir / hdr_name
                tmp_source = tmp_dir / src_name
                c_info = generate_c_byte_array(
                    tflite_bytes=tflite_bytes,
                    header_path=tmp_header,
                    source_path=tmp_source,
                    array_name=str(stage_cfg.get("c_array_name", "model_data")),
                )
                export_metrics["c_array"] = c_info
                staged_files.append((tmp_header, final_targets[hdr_name]))
                staged_files.append((tmp_source, final_targets[src_name]))

                # Use only the verified split. A fabricated or cherry-picked window
                # would invalidate the firmware reference.
                validation_ds = data_bundle.datasets[sample_split]
                if not len(validation_ds):
                    raise ValueError("Firmware export requires a non-empty sample split")
                golden_window, golden_label = validation_ds[0]
                tmp_sensor_params = tmp_dir / "sensor_params.h"
                tmp_test_sample = tmp_dir / "test_sample.h"
                sensor_params_info = generate_sensor_params_header(
                    header_path=tmp_sensor_params,
                    arch_config=arch_config,
                    standardizer=extra.get("standardizer"),
                    dataset_type=cfg["dataset"]["type"],
                    sample_rate_hz=float(cfg["dataset"].get("sample_rate_hz", 100.0)),
                    sensor_axes=cfg["dataset"].get("sensor_axes", [1, 2, 3]),
                    class_names=data_bundle.class_names,
                )
                count = stage_cfg.get("golden_vectors", 4)
                if type(count) is not int or not 1 <= count <= 32:
                    raise ValueError("golden_vectors must be an integer from 1 to 32")
                indices = np.linspace(0, len(validation_ds) - 1, min(count, len(validation_ds)), dtype=int)
                extra_windows = []
                for index in indices[1:]:
                    window, label = validation_ds[int(index)]
                    extra_windows.append((window.detach().cpu().numpy(), int(label), int(index)))
                test_sample_info = generate_test_sample_header(
                    additional_windows=extra_windows,
                    header_path=tmp_test_sample,
                    window_normalized=golden_window.detach().cpu().numpy(),
                    ground_truth_class=int(golden_label),
                    sample_index=0,
                    tflite_bytes=tflite_bytes,
                    int8_model=int8_model,
                    quant_params=quant_params,
                )
                export_metrics["sensor_params"] = sensor_params_info
                test_sample_info["split"] = sample_split
                export_metrics["test_sample"] = test_sample_info
                staged_files.append((tmp_sensor_params, final_targets["sensor_params.h"]))
                staged_files.append((tmp_test_sample, final_targets["test_sample.h"]))

            logger.info(
                "[Stage 4] Edge export complete | ONNX=%.2f KB | INT8 TFLite=%.2f KB | C array=%d bytes",
                export_metrics.get("onnx", {}).get("onnx_size_kb", 0.0),
                export_metrics.get("tflite", {}).get("tflite_size_kb", 0.0),
                export_metrics.get("c_array", {}).get("c_array_bytes", 0),
            )

        export_metrics["artifact_sha256"] = {
            staged.name: file_sha256(staged) for staged, _ in staged_files
        }
        if screen_only or "onnx_int8_qdq" in export_metrics or "tflite" in export_metrics:
            hardware = evaluate_deployment(
                cfg, tmp_dir, export_metrics, data_bundle.input_shape,
                checkpoint=ckpt, validation=data_bundle.datasets["val"],
            )
            export_metrics["hardware"] = hardware
            if (not validation_only and target_name == "gpu_sbc"
                    and hardware["compliance"]["checks"]["flash_bytes"]["verdict"] == "fail"):
                raise ValueError(f"Selected ONNX exceeds target.flash_budget_kb ({flash_budget_kb} KB)")
        export_metrics["provenance"] = {
            "run": artifact_mgr.run_manifest,
            "stage": "export_edge",
            "stage_sha256": artifact_mgr.stage_hash("export_edge"),
            "ancestor_stage_hashes": {
                **ckpt_prov.get("ancestor_stage_hashes", {}),
                str(ckpt.get("stage", "quantize_qat")): ckpt_prov.get("stage_sha256"),
            },
            "source_checkpoint": ckpt_path.name,
            "source_sha256": source_sha,
        }
        _rewrite_promoted_paths(export_metrics, artifact_mgr)
        validate_evidence(export_metrics, ckpt, thresholds, probe_indices, probe_id)
        publish(artifact_mgr, tmp_dir, expected_files, possible - expected_files, metrics_name, export_metrics)
    return export_metrics
