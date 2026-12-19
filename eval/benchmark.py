"""Automated cross-stage benchmarking across FP32, Pruned, Retrained, INT8, and ONNX.

Evaluates every available pipeline checkpoint (and exported FP32/FP16/QDQ ONNX
models for ``gpu_sbc`` targets) on the requested common split and
reports:
    1. Parameter Count (computed from ``build_model(arch_config)`` so packed
       INT8 modules report accurate architectural parameter counts)
    2. Disk / Flash Size (KB / MB)
    3. Exact MACs per static single-sample inference input
    4. Estimated Peak Activation Memory / SRAM Arena (KB)
    5. Test Accuracy (%)
    6. Single-sample CPU / ONNX Runtime Inference Latency (ms, ``batch_size=1``)
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tabulate import tabulate

from data import build_dataloaders
from deployment.inference import ort_session
from models import build_model, profile_model
from stages.export import has_any_export_artifacts_on_disk, verify_export_artifacts
from utils.artifacts import StageArtifactManager, atomic_write_text, file_sha256
from utils.reproducibility import set_deterministic_seed
from utils.training import load_model_from_checkpoint

_stage3 = importlib.import_module("stages.3_quantize_qat")
load_quantized_model_from_checkpoint = _stage3.load_quantized_model_from_checkpoint
_FLOAT32_DTYPE: np.dtype[Any] = np.dtype(np.float32)

logger = logging.getLogger("edge_compress.benchmark")


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    num_classes: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, Macro-F1, per-class Precision/Recall/F1, and confusion matrix.

    Given ``K = num_classes`` and integer label arrays of shape ``(N,)``, builds
    confusion matrix ``CM`` of shape ``(K, K)`` where ``CM[r, c]`` counts samples
    with true class ``r`` predicted as class ``c``:
        - ``TP_c = CM[c, c]``
        - ``FP_c = sum_i CM[i, c] - TP_c``
        - ``FN_c = sum_j CM[c, j] - TP_c``
        - ``Support_c = sum_j CM[c, j]``
        - ``Precision_c = TP_c / (TP_c + FP_c)`` (``0.0`` if ``TP_c + FP_c == 0``)
        - ``Recall_c = TP_c / (TP_c + FN_c)`` (``0.0`` if ``TP_c + FN_c == 0``)
        - ``F1_c = 2 * Precision_c * Recall_c / (Precision_c + Recall_c)`` (``0.0`` if ``0``)
        - ``Macro_F1 = (1 / K) * sum_{c=0}^{K-1} F1_c``
        - ``Accuracy = (sum_c TP_c) / N``
    """
    k = int(num_classes)
    if k < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    y_true_raw = np.asarray(y_true)
    y_pred_raw = np.asarray(y_pred)
    if y_true_raw.ndim != 1 or y_pred_raw.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1D arrays, got {y_true_raw.shape} and {y_pred_raw.shape}"
        )
    if y_true_raw.size == 0 or y_true_raw.shape != y_pred_raw.shape:
        raise ValueError(
            f"y_true and y_pred must be non-empty arrays of equal length, "
            f"got {y_true_raw.shape} and {y_pred_raw.shape}"
        )
    if np.issubdtype(y_true_raw.dtype, np.floating) and not np.all(
        np.isfinite(y_true_raw) & (y_true_raw == np.floor(y_true_raw))
    ):
        raise ValueError("y_true must contain finite integer class indices")
    if np.issubdtype(y_pred_raw.dtype, np.floating) and not np.all(
        np.isfinite(y_pred_raw) & (y_pred_raw == np.floor(y_pred_raw))
    ):
        raise ValueError("y_pred must contain finite integer class indices")

    y_true_arr = y_true_raw.astype(np.int64, copy=False)
    y_pred_arr = y_pred_raw.astype(np.int64, copy=False)
    if int(y_true_arr.min()) < 0 or int(y_true_arr.max()) >= k:
        raise ValueError(f"y_true class indices must lie in [0, {k - 1}]")
    if int(y_pred_arr.min()) < 0 or int(y_pred_arr.max()) >= k:
        raise ValueError(f"y_pred class indices must lie in [0, {k - 1}]")

    if class_names is not None:
        resolved_names = tuple(str(name) for name in class_names)
        if len(resolved_names) != k:
            raise ValueError(
                f"Expected {k} class_names to match num_classes, got {len(resolved_names)}"
            )
    else:
        resolved_names = tuple(f"class_{idx}" for idx in range(k))

    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true_arr, y_pred_arr), 1)

    tp = np.diag(cm).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    support = cm.sum(axis=1)

    precision = np.divide(tp, col_sum, out=np.zeros(k, dtype=np.float64), where=col_sum > 0.0)
    recall = np.divide(tp, row_sum, out=np.zeros(k, dtype=np.float64), where=row_sum > 0.0)
    f1_denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        f1_denom,
        out=np.zeros(k, dtype=np.float64),
        where=f1_denom > 0.0,
    )

    return {
        "accuracy": float(tp.sum() / float(y_true_arr.size)),
        "macro_f1": float(np.mean(f1)),
        "class_names": list(resolved_names),
        "per_class": {
            name: {
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
            for idx, name in enumerate(resolved_names)
        },
        "confusion_matrix": cm.tolist(),
        "total_samples": int(y_true_arr.size),
    }


def evaluate_pytorch_classifier_diagnostics(
    model: nn.Module,
    data_loader: Any,
    num_classes: int,
    class_names: Sequence[str] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate a PyTorch classifier and return accuracy, Macro-F1, and confusion matrix."""
    target_device = torch.device(device) if isinstance(device, str) else device
    was_training = model.training
    targets_list: list[np.ndarray] = []
    preds_list: list[np.ndarray] = []

    try:
        if target_device.type != "cpu":
            model.to(target_device)
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in data_loader:
                logits = model(x_batch.to(target_device))
                preds = logits.argmax(dim=1)
                targets_list.append(y_batch.detach().cpu().numpy().astype(np.int64))
                preds_list.append(preds.detach().cpu().numpy().astype(np.int64))
    finally:
        model.train(was_training)

    if not targets_list:
        raise ValueError("Cannot evaluate classifier on an empty DataLoader")

    return compute_classification_metrics(
        y_true=np.concatenate(targets_list),
        y_pred=np.concatenate(preds_list),
        num_classes=num_classes,
        class_names=class_names,
    )


def measure_cpu_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 6, 128),
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure single-sample PyTorch CPU forward-pass latency in milliseconds."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")

    was_training = model.training
    dummy = torch.randn(input_shape, dtype=torch.float32)
    latencies_ms: list[float] = []

    try:
        model.cpu().eval()
        with torch.inference_mode():
            for _ in range(max(warmup_runs, 0)):
                _ = model(dummy)
            for _ in range(timed_runs):
                t0 = time.perf_counter()
                _ = model(dummy)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        model.train(was_training)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _paired_logits(reference: np.ndarray, candidate: np.ndarray, labels: np.ndarray, *, step=None) -> dict[str, Any]:
    from stages.export.quality import paired_quality

    return paired_quality(reference, candidate, labels, step=step)


@torch.inference_mode()
def verify_tflite_litert(
    tflite_path: Path,
    data_loader: Any,
    num_classes: int,
    class_names: Sequence[str],
    reference_preds: Sequence[int] | None = None,
    *,
    reference_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Evaluate an exported INT8 ``.tflite`` FlatBuffer with ``ai_edge_litert``.

    Converts PyTorch ``(B, C, T)`` batches into quantized ``int8`` tensors of
    shape ``[1, 1, T, C]`` matching Stage 4's NHWC FlatBuffer input layout, and
    compares argmax predictions against ``y_true`` and optional PyTorch INT8
    reference predictions.

    Args:
        tflite_path: Path to ``model_int8.tflite``.
        data_loader: Test ``DataLoader`` yielding ``(x, y)`` batches.
        num_classes: Number of classes ``K``.
        class_names: Ordered class names of length ``K``.
        reference_preds: Optional PyTorch INT8 predicted class indices aligned
            with ``data_loader`` sample order for parity measurement.
        reference_model: Eager INT8 model for paired comparisons on the same inputs.

    Returns:
        Dictionary containing LiteRT verification status, accuracy (%),
        Macro-F1 (%), sample count, and PyTorch INT8 top-1 agreement (%).
    """
    if importlib.util.find_spec("ai_edge_litert") is None:
        return {"verified": False, "reason": "ai_edge_litert not installed"}

    if not tflite_path.exists():
        return {"verified": False, "reason": f"missing tflite artifact: {tflite_path}"}

    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    for tensor in (in_details, out_details):
        scale, _ = tensor["quantization"]
        if tensor["dtype"] != np.int8 or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected INT8 LiteRT I/O with positive quantization scales")
    in_scale, in_zp = in_details["quantization"]
    out_scale, out_zp = out_details["quantization"]
    eager_batches: list[np.ndarray] = []
    litert_logits: list[np.ndarray] = []
    y_true: list[int] = []

    for inputs, targets in data_loader:
        if reference_model is not None:
            eager_batches.append(reference_model(inputs).cpu().numpy())
        y_true.extend(targets.view(-1).cpu().tolist())
        # NCT -> NHWC [1, 1, T, C] for each window.
        windows = inputs.cpu().numpy().transpose(0, 2, 1)
        quantized = np.clip(np.rint(windows / in_scale) + in_zp, -128, 127).astype(np.int8)
        for window in quantized:
            interpreter.set_tensor(in_details["index"], window[None, None, :, :])
            interpreter.invoke()
            yq = interpreter.get_tensor(out_details["index"])
            litert_logits.append((yq.astype(np.float32) - out_zp) * out_scale)

    if not litert_logits:
        raise ValueError("Cannot verify LiteRT on an empty test split")
    logits = np.concatenate(litert_logits)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite LiteRT logits")
    y_pred_litert = logits.argmax(axis=1)
    diag = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred_litert,
        num_classes=num_classes,
        class_names=class_names,
    )

    agreement_pct: float | None = None
    parity = None
    if eager_batches:
        parity = _paired_logits(np.concatenate(eager_batches), logits, np.asarray(y_true))
        agreement_pct = parity["top1_agreement_pct"]
    elif reference_preds is not None:
        if len(reference_preds) != len(y_true):
            raise ValueError("LiteRT and reference sample counts differ")
        agreement_pct = float(100 * np.mean(np.asarray(reference_preds) == y_pred_litert))

    return {
        "verified": True,
        "parity": parity,
        "tflite_path": str(tflite_path),
        "input_shape": [int(v) for v in in_details["shape"]],
        "output_shape": [int(v) for v in out_details["shape"]],
        "num_samples": len(y_true),
        "accuracy_pct": float(diag["accuracy"]) * 100.0,
        "macro_f1_pct": float(diag["macro_f1"]) * 100.0,
        "pytorch_int8_agreement_pct": agreement_pct,
    }


@torch.inference_mode()
def evaluate_onnx_classifier(
    onnx_path: Path,
    data_loader: Any,
    input_dtype: np.dtype[Any] = _FLOAT32_DTYPE,
    num_classes: int | None = None,
    class_names: Sequence[str] | None = None,
    *,
    references: tuple[nn.Module, nn.Module] | None = None,
    signed_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a static batch-1 ONNX classifier sample-by-sample with ORT."""
    session = ort_session(str(onnx_path))
    input_name = session.get_inputs()[0].name
    signed = ort_session(str(signed_path)) if signed_path else None
    eager_logits, wrapper_logits, ort_logits, signed_logits = [], [], [], []
    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    inferred_classes: int | None = int(num_classes) if num_classes is not None else None

    for inputs, targets in data_loader:
        x_np = inputs.detach().cpu().numpy().astype(input_dtype, copy=False)
        y_np = targets.detach().cpu().numpy()
        for i in range(x_np.shape[0]):
            logits = session.run(None, {input_name: x_np[i : i + 1]})[0]
            if references is not None:
                eager, wrapper = references
                sample = inputs[i : i + 1].cpu()
                eager_logits.append(eager(sample).numpy())
                wrapper_logits.append(wrapper(sample).numpy())
                ort_logits.append(logits)
                if signed is not None:
                    signed_logits.append(signed.run(None, {input_name: x_np[i : i + 1]})[0])
            if inferred_classes is None:
                inferred_classes = int(logits.shape[1])
            if logits.shape != (1, inferred_classes) or not np.isfinite(logits).all():
                raise ValueError("Invalid ONNX classifier output")
            pred = int(np.argmax(logits, axis=1)[0])
            y_true_list.append(int(y_np[i]))
            y_pred_list.append(pred)

    if not y_true_list or inferred_classes is None:
        raise ValueError("Cannot evaluate ONNX classifier on an empty DataLoader")

    diag = compute_classification_metrics(
        y_true=np.asarray(y_true_list, dtype=np.int64),
        y_pred=np.asarray(y_pred_list, dtype=np.int64),
        num_classes=inferred_classes,
        class_names=class_names,
    )
    if references is not None:
        labels = np.asarray(y_true_list)
        ref, fake, exported = map(np.concatenate, (eager_logits, wrapper_logits, ort_logits))
        eager_step = float(eager.classifier.scale)
        graph_step = float(wrapper.cls_out_fq.scale.item())
        diag["parity"] = {
            "eager_vs_wrapper": _paired_logits(ref, fake, labels, step=eager_step),
            "wrapper_vs_ort": _paired_logits(fake, exported, labels, step=graph_step),
            "eager_vs_ort": _paired_logits(ref, exported, labels, step=eager_step),
        }
        if signed_logits:
            candidate = np.concatenate(signed_logits)
            diag["parity"]["eager_vs_symmetric_ort"] = {
                **_paired_logits(ref, candidate, labels, step=eager_step),
                "accuracy_pct": float(100 * np.mean(candidate.argmax(1) == labels)),
                "runtime": "onnxruntime_cpu",
            }
    diag["total_samples"] = float(diag["total_samples"])
    return diag


def measure_onnx_latency_ms(
    onnx_path: Path,
    input_shape: tuple[int, ...],
    input_dtype: np.dtype[Any] = _FLOAT32_DTYPE,
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure single-sample ONNX Runtime CPU latency in milliseconds."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")

    session = ort_session(str(onnx_path))
    input_name = session.get_inputs()[0].name
    static_shape = (1, *input_shape[1:])
    rng = np.random.default_rng(0)
    dummy = rng.standard_normal(static_shape).astype(input_dtype)
    latencies_ms: list[float] = []

    for _ in range(max(warmup_runs, 0)):
        _ = session.run(None, {input_name: dummy})
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _round_per_class(per_class: dict[str, dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Round per-class metrics deterministically for structured JSON reporting."""
    return {
        name: {
            "precision": round(float(vals["precision"]), 6),
            "recall": round(float(vals["recall"]), 6),
            "f1": round(float(vals["f1"]), 6),
            "support": int(vals["support"]),
        }
        for name, vals in per_class.items()
    }


def format_classification_diagnostics_markdown(
    records: Sequence[dict[str, Any]],
    class_names: Sequence[str],
) -> str:
    """Format per-class Precision/Recall/F1 and confusion matrices as Markdown."""
    lines: list[str] = ["## Classification Diagnostics"]
    default_names = [str(name) for name in class_names]

    for rec in records:
        per_class = rec.get("per_class")
        cm = rec.get("confusion_matrix")
        if not per_class or not cm:
            continue

        stage_label = rec["stage"]
        acc_pct = float(100 * rec["accuracy"])
        macro_f1_pct = float(rec.get("macro_f1_pct", 0.0))
        lines.append("")
        lines.append(f"### {stage_label} — Acc: {acc_pct:.2f}% | Macro-F1: {macro_f1_pct:.2f}%")
        lines.append("")

        stage_classes = list(per_class.keys()) if per_class else default_names
        pc_headers = ["Class", "Precision", "Recall", "F1", "Support"]
        pc_rows = [
            [
                cls_name,
                f"{float(per_class[cls_name]['precision']):.4f}",
                f"{float(per_class[cls_name]['recall']):.4f}",
                f"{float(per_class[cls_name]['f1']):.4f}",
                int(per_class[cls_name]["support"]),
            ]
            for cls_name in stage_classes
        ]
        lines.append(tabulate(pc_rows, headers=pc_headers, tablefmt="github"))
        lines.append("")

        cm_headers = ["True \\ Pred", *stage_classes]
        cm_rows = [
            [cls_name, *(int(val) for val in row)]
            for cls_name, row in zip(stage_classes, cm)
        ]
        lines.append("**Confusion Matrix**")
        lines.append("")
        lines.append(tabulate(cm_rows, headers=cm_headers, tablefmt="github"))

    return "\n".join(lines)


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *, split: str = "val",
) -> dict[str, Any]:
    """Benchmark available stage checkpoints and emit JSON + Markdown reports."""
    bench_cfg = cfg.get("benchmark", {})
    if not bool(bench_cfg.get("enabled", True)):
        logger.info("[Benchmark] Benchmarking disabled in config.")
        return {"status": "skipped"}

    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    set_deterministic_seed(seed=seed, deterministic=bool(exp_cfg.get("deterministic", True)))

    target_name = str(cfg.get("target", {}).get("name", "esp32"))
    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)
    if has_any_export_artifacts_on_disk(cfg, artifact_mgr):
        export = verify_export_artifacts(cfg, artifact_mgr, data_bundle=bundle)
        artifact_mgr.bind_run(cfg, bundle)
    else:
        export = {}

    from eval.study import single_panel
    from utils.hardware import deployment_name

    if split not in ("val","test"):
        raise ValueError("Invalid benchmark split")
    frozen = None
    if split == "test":
        if "hardware" not in export:
            raise ValueError("Incomplete deployment panel")
        frozen = single_panel(cfg, artifact_mgr, bundle, export)
        artifact_mgr.bind_run(cfg,bundle)
    loader = bundle.val_loader if split == "val" else bundle.test_loader
    accuracy_field = f"{split}_accuracy_pct"

    def verified_export(path: Path) -> bool:
        return path.is_file() and path.name in export.get("artifact_sha256", {})

    num_classes = int(cfg["dataset"]["num_classes"])
    raw_names = tuple(
        getattr(bundle, "class_names", ()) or cfg["dataset"].get("class_names", ()) or ()
    )
    if len(raw_names) == num_classes:
        class_names = tuple(str(name) for name in raw_names)
    else:
        class_names = tuple(f"class_{idx}" for idx in range(num_classes))

    warmup_runs = int(bench_cfg.get("warmup_runs", 20))
    timed_runs = int(bench_cfg.get("timed_runs", 200))
    bench_bsz = int(bench_cfg.get("batch_size", 1))
    lat_shape = (bench_bsz, *bundle.input_shape[1:])

    stage_specs: tuple[tuple[str, str, bool], ...] = (
        ("FP32 Base", "train_base", False),
        ("Pruned", "prune", False),
        ("Retrained", "retrain", False),
        ("INT8 Quantized", "quantize_qat", True),
    )

    records: list[dict[str, Any]] = []
    stages_cfg = cfg["stages"]
    evaluated_ckpts: list[tuple[str, str]] = []
    last_arch_config: dict[str, Any] | None = None
    last_profile: Any | None = None
    references = None
    litert = None

    for label, stage_key, is_quantized in stage_specs:
        ckpt_name = str(stages_cfg[stage_key]["checkpoint_name"])
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            logger.info("[Benchmark] Checkpoint '%s' not found; skipping '%s'", ckpt_name, label)
            continue

        ckpt_path = artifact_mgr.checkpoint_path(ckpt_name)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location="cpu")
        stage_metrics_name = str(stages_cfg[stage_key]["metrics_name"])
        if artifact_mgr.metrics_exists(stage_metrics_name):
            artifact_mgr.load_verified_stage_metrics(
                stage_metrics_name,
                stage=stage_key,
                checkpoint_filename=ckpt_name,
                checkpoint_payload=ckpt,
            )
        ckpt_parents = (ckpt.get("provenance") or {}).get("parents", {})
        for prev_name, prev_sha in evaluated_ckpts:
            if ckpt_parents.get(prev_name) != prev_sha:
                raise ValueError(
                    f"Checkpoint lineage mismatch in benchmark: '{ckpt_name}' does not descend "
                    f"from verified upstream checkpoint '{prev_name}'."
                )
        evaluated_ckpts.append((ckpt_name, file_sha256(ckpt_path)))
        arch_config = ckpt.get("arch_config") or ckpt["model_config"]

        # Compute Params/MACs from structural FP32 model(arch_config) because
        # torch.ao.nn.quantized packed weights are not exposed as nn.Parameters.
        structural_model = build_model(arch_config)
        profile = profile_model(structural_model, input_shape=bundle.input_shape)
        last_arch_config = arch_config
        last_profile = profile

        if is_quantized:
            eval_model = load_quantized_model_from_checkpoint(ckpt)
            if target_name == "gpu_sbc":
                stage4 = importlib.import_module("stages.4_export_edge")
                wrapper = stage4.FoldedQDQVisionNet(
                    arch_config, _stage3.extract_folded_fp32_state_dict(eval_model),
                    _stage3.extract_quant_params(eval_model),
                ).eval()
                if "trt_qdq" in deployment_name(cfg):
                    from stages.export.onnx_export import use_signed_activations

                    use_signed_activations(wrapper)
                references = (eval_model, wrapper)
            peak_sram_kb = profile.peak_sram_kb_int8
            weight_flash_kb = profile.weight_kb_int8_est
            tflite_path = artifact_mgr.experiment_dir / "model_int8.tflite"
            if target_name != "gpu_sbc" and verified_export(tflite_path):
                disk_flash_kb = tflite_path.stat().st_size / 1024.0
                size_source = "model_int8.tflite"
                litert = verify_tflite_litert(
                    tflite_path, loader, num_classes, class_names,
                    reference_model=eval_model.eval(),
                )
                litert["peak_adjacent_int8_bytes"] = export["tflite"]["peak_adjacent_int8_bytes"]
            else:
                disk_flash_kb = ckpt_path.stat().st_size / 1024.0
                size_source = ckpt_name
        else:
            eval_model = load_model_from_checkpoint(ckpt, device="cpu")
            peak_sram_kb = profile.peak_sram_kb_fp32
            weight_flash_kb = profile.weight_kb_fp32
            disk_flash_kb = ckpt_path.stat().st_size / 1024.0
            size_source = ckpt_name

        diagnostics = evaluate_pytorch_classifier_diagnostics(
            eval_model,
            loader,
            num_classes=num_classes,
            class_names=class_names,
            device="cpu",
        )
        latency = measure_cpu_latency_ms(
            eval_model,
            input_shape=lat_shape,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )

        records.append(
            {
                "stage": label,
                "stage_key": stage_key,
                "runtime": "pytorch_cpu",
                "channels": list(arch_config.get("conv_channels", [])),
                "params": profile.total_params,
                "disk_flash_kb": round(disk_flash_kb, 2),
                "disk_size_mb": round(disk_flash_kb / 1024.0, 4),
                "size_source": size_source,
                "checkpoint_bytes": ckpt_path.stat().st_size,
                "model_bytes": tflite_path.stat().st_size if size_source == "model_int8.tflite" else None,
                "weight_bytes": profile.weight_bytes_int8_est if is_quantized else profile.weight_bytes_fp32,
                "analytical_activation_bytes": int(peak_sram_kb * 1024),
                "ckpt_disk_kb": round(ckpt_path.stat().st_size / 1024.0, 2),
                "weight_flash_kb": round(weight_flash_kb, 2),
                "macs": profile.total_macs,
                "peak_sram_kb": round(peak_sram_kb, 2),
                "accuracy": round(float(diagnostics["accuracy"]), 6),
                accuracy_field: round(100.0 * float(diagnostics["accuracy"]), 2),
                "macro_f1": round(float(diagnostics["macro_f1"]), 6),
                "macro_f1_pct": round(100.0 * float(diagnostics["macro_f1"]), 2),
                "per_class": _round_per_class(diagnostics["per_class"]),
                "confusion_matrix": diagnostics["confusion_matrix"],
                "cpu_latency_ms": round(latency["mean_ms"], 3),
                "cpu_latency_p95_ms": round(latency["p95_ms"], 3),
            }
        )

    if target_name == "gpu_sbc" and last_arch_config is not None and last_profile is not None:
        onnx_specs = (
            (
                "ONNX FP32 (ORT)",
                "export_onnx_fp32",
                "model_fp32.onnx",
                np.dtype(np.float32),
                last_profile.peak_sram_kb_fp32,
            ),
            (
                "ONNX FP16 (ORT)",
                "export_onnx_fp16",
                "model_fp16.onnx",
                np.dtype(np.float16),
                last_profile.peak_sram_kb_fp32 / 2.0,
            ),
            (
                "ONNX INT8 QDQ (ORT)",
                "export_onnx_int8_qdq",
                deployment_name(cfg),
                np.dtype(np.float32),
                last_profile.peak_sram_kb_int8,
            ),
        )
        for label, stage_key, filename, np_dtype, peak_kb in onnx_specs:
            onnx_path = artifact_mgr.experiment_dir / filename
            if not verified_export(onnx_path):
                continue
            disk_kb = onnx_path.stat().st_size / 1024.0
            qdq = stage_key == "export_onnx_int8_qdq"
            weight_bytes = (last_profile.weight_bytes_int8_est if qdq
                            else last_profile.folded_params * np_dtype.itemsize)
            signed_path = artifact_mgr.experiment_dir / "model_int8_trt_qdq.onnx"
            onnx_eval = evaluate_onnx_classifier(
                onnx_path,
                loader,
                input_dtype=np_dtype,
                num_classes=num_classes,
                class_names=class_names,
                references=references if qdq else None,
                signed_path=signed_path if qdq and verified_export(signed_path) else None,
            )
            onnx_lat = measure_onnx_latency_ms(
                onnx_path,
                input_shape=bundle.input_shape,
                input_dtype=np_dtype,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            )
            records.append(
                {
                    "stage": label,
                    "stage_key": stage_key,
                    "runtime": "onnxruntime_cpu",
                    **({"parity": onnx_eval["parity"]} if "parity" in onnx_eval else {}),
                    "channels": list(last_arch_config.get("conv_channels", [])),
                    "params": last_profile.total_params,
                    "disk_flash_kb": round(disk_kb, 2),
                    "disk_size_mb": round(disk_kb / 1024.0, 4),
                    "size_source": filename,
                    "checkpoint_bytes": None,
                    "ckpt_disk_kb": None,
                    "model_bytes": onnx_path.stat().st_size,
                    "weight_bytes": weight_bytes,
                    "weight_flash_kb": round(weight_bytes / 1024, 2),
                    "analytical_activation_bytes": int(peak_kb * 1024),
                    "macs": last_profile.total_macs,
                    "peak_sram_kb": round(peak_kb, 2),
                    "accuracy": round(float(onnx_eval["accuracy"]), 6),
                    accuracy_field: round(100.0 * float(onnx_eval["accuracy"]), 2),
                    "macro_f1": round(float(onnx_eval["macro_f1"]), 6),
                    "macro_f1_pct": round(100.0 * float(onnx_eval["macro_f1"]), 2),
                    "per_class": _round_per_class(onnx_eval["per_class"]),
                    "confusion_matrix": onnx_eval["confusion_matrix"],
                    "cpu_latency_ms": round(onnx_lat["mean_ms"], 3),
                    "cpu_latency_p95_ms": round(onnx_lat["p95_ms"], 3),
                }
            )

    if not records:
        raise FileNotFoundError(
            f"No stage checkpoints found to benchmark in {artifact_mgr.experiment_dir}"
        )

    if target_name == "gpu_sbc":
        headers = [
            "Stage",
            "Channels",
            "Params",
            "Disk Size (KB / MB)",
            "MACs",
            "Analytical activations (KiB)",
            f"{split.title()} Acc (%)",
            "Macro-F1 (%)",
            "Latency (ms)",
        ]
        rows = [
            [
                r["stage"],
                str(r["channels"]),
                f"{r['params']:,}",
                f"{r['disk_flash_kb']:.2f} KB / {r['disk_size_mb']:.3f} MB ({r['size_source']})",
                f"{r['macs']:,}",
                f"{r['peak_sram_kb']:.2f}",
                f"{r[accuracy_field]:.2f}",
                f"{r['macro_f1_pct']:.2f}",
                f"{r['cpu_latency_ms']:.3f} ({r['runtime']})",
            ]
            for r in records
        ]
    else:
        headers = [
            "Stage",
            "Channels",
            "Params",
            "File size (KiB)",
            "MACs",
            "Analytical activations (KiB)",
            f"{split.title()} Acc (%)",
            "Macro-F1 (%)",
            "CPU Latency (ms)",
        ]
        rows = [
            [
                r["stage"],
                str(r["channels"]),
                f"{r['params']:,}",
                f"{r['disk_flash_kb']:.2f} ({r['size_source']})",
                f"{r['macs']:,}",
                f"{r['peak_sram_kb']:.2f}",
                f"{r[accuracy_field]:.2f}",
                f"{r['macro_f1_pct']:.2f}",
                f"{r['cpu_latency_ms']:.3f}",
            ]
            for r in records
        ]
    markdown_table = tabulate(rows, headers=headers, tablefmt="github")
    diagnostics_md = format_classification_diagnostics_markdown(records, class_names)

    report_json_name = str(bench_cfg.get("report_json", "benchmark_report.json"))
    report_md_name = str(bench_cfg.get("report_markdown", "benchmark_table.md"))

    # Parameter storage is the only common representation across all rows.
    # Do not divide a training archive by a serialized deployment graph.
    if records and records[0]["stage_key"] == "train_base":
        for rec in records:
            rec["structural_weight_ratio_vs_base"] = records[0]["weight_bytes"] / rec["weight_bytes"]
    report: dict[str, Any] = {
        "experiment": exp_cfg["name"],
        "split": split,
        "validation_freeze_sha256": frozen,
        "target": cfg["target"],
        "class_names": list(class_names),
        "stages": records,
        "markdown_table": markdown_table,
    }
    if "hardware" in export:
        report["deployment"] = deployment_name(cfg)
        hardware = report["hardware"] = export["hardware"]
        resource = hardware["resources"]
        diagnostics_md += (
            f"\n\nSelected export `{resource['filename']}` occupies {resource['artifact_bytes']} bytes. "
            f"Estimated peak live activations use {resource['memory']['peak_activation_bytes']} bytes. "
            f"Hardware assessment is `{hardware['compliance']['status']}`."
        )
    if litert is not None:
        report["litert_verification"] = litert
        if litert["verified"]:
            diagnostics_md += (
                f"\n\nLiteRT on {litert['num_samples']} windows scored "
                f"{litert['accuracy_pct']:.2f}% accuracy and {litert['macro_f1_pct']:.2f}% macro-F1. "
                f"Top-1 agreement with eager INT8 was {litert['pytorch_int8_agreement_pct']:.2f}%."
            )
        else:
            diagnostics_md += f"\n\nLiteRT verification skipped ({litert['reason']})."
        diagnostics_md += (
            f" Padded INT8 adjacent tensors peak at {litert['peak_adjacent_int8_bytes']} bytes "
            "(analytical estimate excluding allocator and scratch space)."
        )
    if split == "test":
        report_json_name = "final_" + report_json_name
        report_md_name = "final_" + report_md_name
    artifact_mgr.save_metrics(report_json_name, report)

    md_path = artifact_mgr.artifact_path(report_md_name)
    md_content = (
        f"# Compression Benchmark — `{exp_cfg['name']}` ({cfg['target']['name']})\n\n"
        f"{markdown_table}\n\n"
        f"{diagnostics_md}\n"
    )
    atomic_write_text(md_path, md_content, encoding="utf-8")

    print(f"\n{markdown_table}\n")
    logger.info("[Benchmark] Saved %s and %s", report_json_name, report_md_name)
    return report
