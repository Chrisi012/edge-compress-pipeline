"""Multi-seed end-to-end compression ablation runner for ``edge-compress-pipeline``.

Executes all seven controlled compression stages on a shared baseline and
pruned checkpoint per random seed so every downstream variant isolates a single
methodological factor (channel pruning, KD vs. CE-only recovery, PTQ observer
choice, and INT8 QAT):

1. ``Baseline FP32`` (Stage 0)
2. ``+ Structured Pruning`` (Stage 1, before retraining)
3. ``+ Retrain (CE only, KD disabled)`` (Stage 2, ``alpha = 0.0``)
4. ``+ Retrain (CE + KD)`` (Stage 2 with Knowledge Distillation from Stage 0)
5. ``+ PTQ INT8 (MinMax)`` (Stage 3 PTQ only + Stage 4 edge export)
6. ``+ PTQ INT8 (Histogram)`` or ``Percentile`` (Stage 3 PTQ only + Stage 4)
7. ``+ QAT INT8`` (Stage 3 full QAT + Stage 4 + optional LiteRT verification)

Results are aggregated across seeds (reporting ``mean ± std`` when multiple
seeds are supplied) and exported as ``ablation_table.json`` and
``ablation_table.md``.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import build_dataloaders
from eval.benchmark import compute_classification_metrics
from models import build_model
from models.profiler import profile_model
from utils.artifacts import StageArtifactManager
from utils.config import load_config
from utils.reproducibility import set_deterministic_seed
from utils.training import load_model_from_checkpoint

STAGE0_MOD = importlib.import_module("stages.0_train_base")
STAGE1_MOD = importlib.import_module("stages.1_prune")
STAGE2_MOD = importlib.import_module("stages.2_retrain")
STAGE3_MOD = importlib.import_module("stages.3_quantize_qat")
STAGE4_MOD = importlib.import_module("stages.4_export_edge")


@torch.no_grad()
def _evaluate_model_with_preds(
    model: torch.nn.Module,
    loader: DataLoader,
    num_classes: int,
    class_names: Sequence[str],
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Run deterministic CPU evaluation returning diagnostics, targets, and preds.

    Args:
        model: FP32 or converted INT8 PyTorch classifier accepting ``(B, C, ...)``.
        loader: Evaluation ``DataLoader`` yielding ``(inputs, targets)`` batches.
        num_classes: Total number of target classes ``K``.
        class_names: Ordered class labels of length ``K``.

    Returns:
        Tuple of ``(diagnostics_dict, y_true_list, y_pred_list)`` where
        ``diagnostics_dict`` comes from :func:`compute_classification_metrics`.
    """
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for inputs, targets in loader:
        inputs_cpu = inputs.to("cpu")
        logits = model(inputs_cpu)
        preds = logits.argmax(dim=1)
        y_true.extend(int(v) for v in targets.view(-1).tolist())
        y_pred.extend(int(v) for v in preds.view(-1).tolist())

    diag = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=num_classes,
        class_names=class_names,
    )
    return diag, y_true, y_pred


def verify_tflite_litert(
    tflite_path: Path,
    data_loader: DataLoader,
    num_classes: int,
    class_names: Sequence[str],
    reference_preds: Sequence[int] | None = None,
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

    in_scale, in_zp = in_details.get("quantization", (0.0, 0))
    if in_scale == 0.0 and "quantization_parameters" in in_details:
        scales = in_details["quantization_parameters"].get("scales", [])
        zps = in_details["quantization_parameters"].get("zero_points", [])
        if len(scales) > 0:
            in_scale = float(scales[0])
        if len(zps) > 0:
            in_zp = int(zps[0])

    out_scale, out_zp = out_details.get("quantization", (1.0, 0))
    if out_scale == 0.0 and "quantization_parameters" in out_details:
        scales = out_details["quantization_parameters"].get("scales", [])
        zps = out_details["quantization_parameters"].get("zero_points", [])
        if len(scales) > 0:
            out_scale = float(scales[0])
        if len(zps) > 0:
            out_zp = int(zps[0])

    y_true: list[int] = []
    y_pred_litert: list[int] = []

    for inputs, targets in data_loader:
        x_np = inputs.detach().cpu().numpy().astype(np.float32)
        t_np = targets.view(-1).detach().cpu().numpy().tolist()
        for i in range(x_np.shape[0]):
            xi = x_np[i : i + 1]
            # (1, C, T) -> NHWC [1, 1, T, C] int8
            if in_scale > 0.0:
                xq = np.clip(np.round(xi / in_scale) + in_zp, -128, 127).astype(np.int8)
            else:
                xq = np.clip(np.round(xi), -128, 127).astype(np.int8)
            if xq.ndim == 3:
                xq_nhwc = xq[:, None, :, :].transpose(0, 1, 3, 2)
            else:
                xq_nhwc = xq

            interpreter.set_tensor(in_details["index"], xq_nhwc)
            interpreter.invoke()
            yq = interpreter.get_tensor(out_details["index"])
            logits = (yq.astype(np.float32) - float(out_zp)) * float(out_scale)
            y_pred_litert.append(int(np.argmax(logits, axis=-1).reshape(-1)[0]))
            y_true.append(int(t_np[i]))

    diag = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred_litert,
        num_classes=num_classes,
        class_names=class_names,
    )

    agreement_pct: float | None = None
    if reference_preds is not None and len(reference_preds) == len(y_pred_litert) and y_pred_litert:
        matches = sum(int(a == b) for a, b in zip(reference_preds, y_pred_litert))
        agreement_pct = 100.0 * matches / len(y_pred_litert)

    return {
        "verified": True,
        "tflite_path": str(tflite_path),
        "input_shape": [int(v) for v in in_details["shape"]],
        "output_shape": [int(v) for v in out_details["shape"]],
        "num_samples": len(y_true),
        "accuracy_pct": float(diag["accuracy"]) * 100.0,
        "macro_f1_pct": float(diag["macro_f1"]) * 100.0,
        "pytorch_int8_agreement_pct": agreement_pct,
    }


def _configure_stage2_kd(cfg: dict[str, Any], *, kd_enabled: bool) -> dict[str, Any]:
    """Return a copy of ``cfg`` configured for Stage 2 with KD toggled on or off."""
    out = copy.deepcopy(cfg)
    stages = out.setdefault("stages", {})
    retrain = stages.setdefault("retrain", {})
    retrain["enabled"] = True

    for key in ("distillation", "kd"):
        if key in retrain and isinstance(retrain[key], dict):
            dist = retrain[key]
            dist["enabled"] = bool(kd_enabled)
            if kd_enabled:
                alpha = float(dist.get("alpha", 0.5))
                dist["alpha"] = alpha if alpha > 0.0 else 0.5
                dist.setdefault("temperature", 3.0)
            else:
                dist["alpha"] = 0.0
            return out

    # Fallback if neither sub-dict was defined
    retrain["distillation"] = {
        "enabled": bool(kd_enabled),
        "alpha": 0.5 if kd_enabled else 0.0,
        "temperature": 3.0,
    }
    return out


def _resolve_non_minmax_observer(cfg: dict[str, Any]) -> tuple[str, str]:
    """Determine the non-MinMax PTQ observer name and human-readable label."""
    q_cfg = cfg.get("stages", {}).get("quantize_qat", {})
    raw_obs = None
    if isinstance(q_cfg.get("ptq"), dict) and q_cfg["ptq"].get("observer"):
        raw_obs = str(q_cfg["ptq"]["observer"]).lower()
    if raw_obs is None:
        for key in ("ptq_observer", "observer", "calibration_observer"):
            if key in q_cfg and q_cfg[key]:
                raw_obs = str(q_cfg[key]).lower()
                break
    if raw_obs is None and isinstance(q_cfg.get("calibration"), dict):
        obs = q_cfg["calibration"].get("observer")
        if obs:
            raw_obs = str(obs).lower()

    if raw_obs == "percentile":
        return "percentile", "+ PTQ INT8 (Percentile)"
    return "histogram", "+ PTQ INT8 (Histogram)"


def _configure_stage3_quant(
    cfg: dict[str, Any],
    *,
    observer: str | None,
    run_qat: bool,
) -> dict[str, Any]:
    """Return a copy of ``cfg`` configured for Stage 3 PTQ-only or full QAT."""
    out = copy.deepcopy(cfg)
    q_cfg = out.setdefault("stages", {}).setdefault("quantize_qat", {})
    q_cfg["enabled"] = True

    if observer is not None:
        updated_obs = False
        if isinstance(q_cfg.get("ptq"), dict):
            q_cfg["ptq"]["observer"] = observer
            updated_obs = True
        for key in ("ptq_observer", "observer", "calibration_observer"):
            if key in q_cfg:
                q_cfg[key] = observer
                updated_obs = True
        if isinstance(q_cfg.get("calibration"), dict) and "observer" in q_cfg["calibration"]:
            q_cfg["calibration"]["observer"] = observer
            updated_obs = True
        if not updated_obs:
            q_cfg.setdefault("ptq", {})["observer"] = observer

    q_cfg.setdefault("qat", {})["enabled"] = run_qat
    if not run_qat:
        for key in ("qat_epochs", "epochs", "num_epochs"):
            if key in q_cfg:
                q_cfg[key] = 0
        if "qat_enabled" in q_cfg:
            q_cfg["qat_enabled"] = False
        if "ptq_only" in q_cfg:
            q_cfg["ptq_only"] = True
        if isinstance(q_cfg.get("qat"), dict):
            q_cfg["qat"]["enabled"] = False
            if "epochs" in q_cfg["qat"]:
                q_cfg["qat"]["epochs"] = 0

    return out


def _assert_shared_pruned_geometry(
    stage_label: str,
    arch_config: dict[str, Any],
    params: int,
    macs: int,
    expected_arch: dict[str, Any],
    expected_params: int,
    expected_macs: int,
) -> None:
    """Verify downstream compressed stages preserve the exact pruned geometry."""
    if arch_config != expected_arch or params != expected_params or macs != expected_macs:
        raise RuntimeError(
            f"Pruned geometry mismatch at '{stage_label}': "
            f"got arch={arch_config}, params={params}, macs={macs}; "
            f"expected arch={expected_arch}, params={expected_params}, macs={expected_macs}."
        )


def _extract_flash_kb(target: str, export_metrics: dict[str, Any], exp_dir: Path) -> float:
    """Extract deployed artifact Flash / disk footprint (KB) from Stage 4."""
    if target == "esp32":
        tflite_meta = export_metrics.get("tflite", {})
        if "tflite_size_kb" in tflite_meta:
            return float(tflite_meta["tflite_size_kb"])
        tflite_path = Path(tflite_meta.get("path", exp_dir / "model_int8.tflite"))
        return float(tflite_path.stat().st_size / 1024.0)

    qdq_meta = export_metrics.get("onnx_int8_qdq", {})
    if "onnx_size_kb" in qdq_meta:
        return float(qdq_meta["onnx_size_kb"])
    qdq_path = Path(qdq_meta.get("path", exp_dir / "model_int8_qdq.onnx"))
    return float(qdq_path.stat().st_size / 1024.0)


def _make_row(
    configuration: str,
    params: int,
    macs: int,
    flash_kb: float,
    peak_sram_kb: float,
    diag: dict[str, Any],
    baseline_accuracy_pct: float,
) -> dict[str, Any]:
    """Construct one normalized ablation record dict."""
    acc = float(diag["accuracy"]) * 100.0
    macro_f1 = float(diag["macro_f1"]) * 100.0
    return {
        "configuration": configuration,
        "params": int(params),
        "macs": int(macs),
        "flash_kb": round(float(flash_kb), 4),
        "peak_sram_kb": round(float(peak_sram_kb), 4),
        "accuracy_pct": round(acc, 4),
        "macro_f1_pct": round(macro_f1, 4),
        "delta_accuracy_pct": round(acc - baseline_accuracy_pct, 4),
    }


def _run_single_seed_ablation(
    cfg: dict[str, Any],
    pruning_ratio: float,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute all 7 ablation configurations for a single deterministic seed."""
    seed_work_dir = output_dir / "ablation_runs" / f"seed_{seed}"
    if seed_work_dir.exists():
        shutil.rmtree(seed_work_dir)
    seed_work_dir.mkdir(parents=True, exist_ok=True)

    seed_cfg = copy.deepcopy(cfg)
    seed_cfg["dataset"].setdefault("split_seed", int(cfg["experiment"]["seed"]))
    seed_cfg["experiment"]["seed"] = int(seed)
    seed_cfg["stages"]["prune"]["target_ratio"] = float(pruning_ratio)
    deterministic = bool(seed_cfg["experiment"].get("deterministic", True))
    target = str(seed_cfg["target"]["name"])

    set_deterministic_seed(seed, deterministic=deterministic)
    data_bundle = build_dataloaders(seed_cfg)
    input_shape = tuple(int(v) for v in data_bundle.input_shape)
    class_names = list(data_bundle.class_names)
    num_classes = len(class_names)

    rows: list[dict[str, Any]] = []

    # 1. Baseline FP32 (Stage 0)
    base_mgr = StageArtifactManager(experiment_name="00_base_fp32", artifacts_root=seed_work_dir)
    stage0_cfg = copy.deepcopy(seed_cfg)
    stage0_cfg.setdefault("stages", {}).setdefault("train_base", {})["enabled"] = True
    set_deterministic_seed(seed, deterministic=deterministic)
    STAGE0_MOD.run(stage0_cfg, base_mgr, data_bundle=data_bundle)

    base_ckpt = base_mgr.load_checkpoint("base_fp32.pth", map_location="cpu")
    base_model = load_model_from_checkpoint(base_ckpt, device="cpu")
    base_profile = profile_model(base_model, input_shape=input_shape)
    base_flash_kb = base_mgr.checkpoint_path("base_fp32.pth").stat().st_size / 1024.0
    base_diag, _, _ = _evaluate_model_with_preds(
        base_model, data_bundle.test_loader, num_classes, class_names
    )
    baseline_acc = float(base_diag["accuracy"]) * 100.0
    rows.append(
        _make_row(
            configuration="Baseline FP32",
            params=base_profile.total_params,
            macs=base_profile.total_macs,
            flash_kb=base_flash_kb,
            peak_sram_kb=base_profile.peak_sram_kb_fp32,
            diag=base_diag,
            baseline_accuracy_pct=baseline_acc,
        )
    )

    # 2. + Structured Pruning (Stage 1)
    prune_mgr = StageArtifactManager(experiment_name="01_pruned", artifacts_root=seed_work_dir)
    shutil.copy2(base_mgr.checkpoint_path("base_fp32.pth"), prune_mgr.checkpoint_path("base_fp32.pth"))
    stage1_cfg = copy.deepcopy(seed_cfg)
    stage1_cfg.setdefault("stages", {}).setdefault("prune", {})["enabled"] = True
    stage1_cfg["stages"]["prune"]["target_ratio"] = float(pruning_ratio)
    set_deterministic_seed(seed, deterministic=deterministic)
    STAGE1_MOD.run(stage1_cfg, prune_mgr, data_bundle=data_bundle)

    pruned_ckpt = prune_mgr.load_checkpoint("pruned_model.pth", map_location="cpu")
    pruned_model = load_model_from_checkpoint(pruned_ckpt, device="cpu")
    pruned_profile = profile_model(pruned_model, input_shape=input_shape)
    pruned_flash_kb = prune_mgr.checkpoint_path("pruned_model.pth").stat().st_size / 1024.0
    pruned_diag, _, _ = _evaluate_model_with_preds(
        pruned_model, data_bundle.test_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Structured Pruning",
            params=pruned_profile.total_params,
            macs=pruned_profile.total_macs,
            flash_kb=pruned_flash_kb,
            peak_sram_kb=pruned_profile.peak_sram_kb_fp32,
            diag=pruned_diag,
            baseline_accuracy_pct=baseline_acc,
        )
    )

    expected_arch = copy.deepcopy(pruned_ckpt["arch_config"])
    expected_params = pruned_profile.total_params
    expected_macs = pruned_profile.total_macs

    # 3. + Retrain (CE only, KD disabled)
    retrain_ce_mgr = StageArtifactManager(experiment_name="02_retrain_ce", artifacts_root=seed_work_dir)
    shutil.copy2(
        base_mgr.checkpoint_path("base_fp32.pth"),
        retrain_ce_mgr.checkpoint_path("base_fp32.pth"),
    )
    shutil.copy2(
        prune_mgr.checkpoint_path("pruned_model.pth"),
        retrain_ce_mgr.checkpoint_path("pruned_model.pth"),
    )
    retrain_ce_cfg = _configure_stage2_kd(seed_cfg, kd_enabled=False)
    set_deterministic_seed(seed, deterministic=deterministic)
    STAGE2_MOD.run(retrain_ce_cfg, retrain_ce_mgr, data_bundle=data_bundle)

    retrain_ce_ckpt = retrain_ce_mgr.load_checkpoint("retrained_model.pth", map_location="cpu")
    retrain_ce_model = load_model_from_checkpoint(retrain_ce_ckpt, device="cpu")
    retrain_ce_profile = profile_model(retrain_ce_model, input_shape=input_shape)
    _assert_shared_pruned_geometry(
        "+ Retrain (CE only, KD disabled)",
        retrain_ce_ckpt["arch_config"],
        retrain_ce_profile.total_params,
        retrain_ce_profile.total_macs,
        expected_arch,
        expected_params,
        expected_macs,
    )
    retrain_ce_flash_kb = retrain_ce_mgr.checkpoint_path("retrained_model.pth").stat().st_size / 1024.0
    retrain_ce_diag, _, _ = _evaluate_model_with_preds(
        retrain_ce_model, data_bundle.test_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Retrain (CE only, KD disabled)",
            params=retrain_ce_profile.total_params,
            macs=retrain_ce_profile.total_macs,
            flash_kb=retrain_ce_flash_kb,
            peak_sram_kb=retrain_ce_profile.peak_sram_kb_fp32,
            diag=retrain_ce_diag,
            baseline_accuracy_pct=baseline_acc,
        )
    )

    # 4. + Retrain (CE + KD) from the SAME pruned checkpoint
    retrain_kd_mgr = StageArtifactManager(experiment_name="03_retrain_kd", artifacts_root=seed_work_dir)
    shutil.copy2(
        base_mgr.checkpoint_path("base_fp32.pth"),
        retrain_kd_mgr.checkpoint_path("base_fp32.pth"),
    )
    shutil.copy2(
        prune_mgr.checkpoint_path("pruned_model.pth"),
        retrain_kd_mgr.checkpoint_path("pruned_model.pth"),
    )
    retrain_kd_cfg = _configure_stage2_kd(seed_cfg, kd_enabled=True)
    set_deterministic_seed(seed, deterministic=deterministic)
    STAGE2_MOD.run(retrain_kd_cfg, retrain_kd_mgr, data_bundle=data_bundle)

    retrain_kd_ckpt = retrain_kd_mgr.load_checkpoint("retrained_model.pth", map_location="cpu")
    retrain_kd_model = load_model_from_checkpoint(retrain_kd_ckpt, device="cpu")
    retrain_kd_profile = profile_model(retrain_kd_model, input_shape=input_shape)
    _assert_shared_pruned_geometry(
        "+ Retrain (CE + KD)",
        retrain_kd_ckpt["arch_config"],
        retrain_kd_profile.total_params,
        retrain_kd_profile.total_macs,
        expected_arch,
        expected_params,
        expected_macs,
    )
    retrain_kd_flash_kb = retrain_kd_mgr.checkpoint_path("retrained_model.pth").stat().st_size / 1024.0
    retrain_kd_diag, _, _ = _evaluate_model_with_preds(
        retrain_kd_model, data_bundle.test_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Retrain (CE + KD)",
            params=retrain_kd_profile.total_params,
            macs=retrain_kd_profile.total_macs,
            flash_kb=retrain_kd_flash_kb,
            peak_sram_kb=retrain_kd_profile.peak_sram_kb_fp32,
            diag=retrain_kd_diag,
            baseline_accuracy_pct=baseline_acc,
        )
    )

    retrained_src = retrain_kd_mgr.checkpoint_path("retrained_model.pth")
    non_minmax_obs, non_minmax_label = _resolve_non_minmax_observer(seed_cfg)

    quant_variants = [
        ("04_ptq_minmax", "+ PTQ INT8 (MinMax)", "minmax", False, False),
        (f"05_ptq_{non_minmax_obs}", non_minmax_label, non_minmax_obs, False, False),
        ("06_qat_int8", "+ QAT INT8", None, True, target == "esp32"),
    ]

    litert_verification: dict[str, Any] = {
        "verified": False,
        "reason": f"skipped for target={target}",
    }

    for subdir, label, observer, run_qat, should_verify_litert in quant_variants:
        q_mgr = StageArtifactManager(experiment_name=subdir, artifacts_root=seed_work_dir)
        shutil.copy2(retrained_src, q_mgr.checkpoint_path("retrained_model.pth"))
        q_cfg = _configure_stage3_quant(retrain_kd_cfg, observer=observer, run_qat=run_qat)

        set_deterministic_seed(seed, deterministic=deterministic)
        STAGE3_MOD.run(q_cfg, q_mgr, data_bundle=data_bundle)

        q_ckpt = q_mgr.load_checkpoint("quantized_qat.pth", map_location="cpu")
        fp32_equiv = build_model(seed_cfg, arch_config=q_ckpt["arch_config"])
        q_profile = profile_model(fp32_equiv, input_shape=input_shape)
        _assert_shared_pruned_geometry(
            label,
            q_ckpt["arch_config"],
            q_profile.total_params,
            q_profile.total_macs,
            expected_arch,
            expected_params,
            expected_macs,
        )

        q_model = STAGE3_MOD.load_quantized_model_from_checkpoint(q_ckpt)
        q_diag, _, q_preds = _evaluate_model_with_preds(
            q_model, data_bundle.test_loader, num_classes, class_names
        )

        export_cfg = copy.deepcopy(q_cfg)
        export_cfg.setdefault("stages", {}).setdefault("export_edge", {})["enabled"] = True
        set_deterministic_seed(seed, deterministic=deterministic)
        export_metrics = STAGE4_MOD.run(export_cfg, q_mgr, data_bundle=data_bundle)
        flash_kb = _extract_flash_kb(target, export_metrics, q_mgr.experiment_dir)

        rows.append(
            _make_row(
                configuration=label,
                params=q_profile.total_params,
                macs=q_profile.total_macs,
                flash_kb=flash_kb,
                peak_sram_kb=q_profile.peak_sram_kb_int8,
                diag=q_diag,
                baseline_accuracy_pct=baseline_acc,
            )
        )

        if should_verify_litert:
            tflite_path = Path(
                export_metrics.get("tflite", {}).get(
                    "path", q_mgr.experiment_dir / "model_int8.tflite"
                )
            )
            litert_verification = verify_tflite_litert(
                tflite_path=tflite_path,
                data_loader=data_bundle.test_loader,
                num_classes=num_classes,
                class_names=class_names,
                reference_preds=q_preds,
            )

    return {
        "seed": int(seed),
        "split_seed": seed_cfg["dataset"]["split_seed"],
        "order_seed": seed_cfg["experiment"].get("order_seed", seed),
        "kd_minus_ce_pp": round(rows[3]["accuracy_pct"] - rows[2]["accuracy_pct"], 6),
        "pruned_arch_config": expected_arch,
        "rows": rows,
        "litert_verification": litert_verification,
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and population standard deviation (ddof=0)."""
    arr = [float(v) for v in values]
    mean = sum(arr) / len(arr)
    var = sum((v - mean) ** 2 for v in arr) / len(arr)
    return mean, math.sqrt(var)


def _aggregate_ablation_rows(
    per_seed_results: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate per-seed ablation metrics into mean and std per configuration."""
    num_rows = len(per_seed_results[0]["rows"])
    summary: list[dict[str, Any]] = []

    metric_fields = (
        ("params", "params"),
        ("macs", "macs"),
        ("flash_kb", "flash_kb"),
        ("peak_sram_kb", "peak_sram_kb"),
        ("accuracy_pct", "accuracy_pct"),
        ("macro_f1_pct", "macro_f1_pct"),
        ("delta_accuracy_pct", "delta_accuracy_pct"),
    )

    for idx in range(num_rows):
        config_name = per_seed_results[0]["rows"][idx]["configuration"]
        entry: dict[str, Any] = {"configuration": config_name}
        for src_key, dst_prefix in metric_fields:
            vals = [seed_res["rows"][idx][src_key] for seed_res in per_seed_results]
            mean, std = _mean_std(vals)
            entry[f"{dst_prefix}_mean"] = round(mean, 4)
            entry[f"{dst_prefix}_std"] = round(std, 4)
        summary.append(entry)

    return summary


def format_ablation_markdown(report: dict[str, Any]) -> str:
    """Format an ablation report dictionary into a publication-ready Markdown table."""
    seeds = report["seeds"]
    multi_seed = len(seeds) > 1
    pruned_arch = report.get("pruned_arch_config", {})
    lines = [
        f"# Compression Ablation Study ({report['experiment']})",
        "",
        f"- **Target**: `{report['target']}`",
        f"- **Config**: `{report['config_path']}`",
        f"- **Pruning Ratio**: `{report['pruning_ratio']:.2f}` (pruned arch: `{json.dumps(pruned_arch)}`)",
        f"- **Seeds**: `{', '.join(str(s) for s in seeds)}`",
        "",
        "| Configuration | Params | MACs | Flash (KB) | Peak SRAM (KB) | Accuracy (%) | Macro-F1 (%) | Δ Accuracy vs. Baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in report["summary"]:
        name = row["configuration"]
        if multi_seed:
            params_str = (
                f"{int(round(row['params_mean'])):,}"
                if row["params_std"] == 0.0
                else f"{row['params_mean']:,.1f} ± {row['params_std']:,.1f}"
            )
            macs_str = (
                f"{int(round(row['macs_mean'])):,}"
                if row["macs_std"] == 0.0
                else f"{row['macs_mean']:,.1f} ± {row['macs_std']:,.1f}"
            )
            flash_str = (
                f"{row['flash_kb_mean']:.2f}"
                if row["flash_kb_std"] == 0.0
                else f"{row['flash_kb_mean']:.2f} ± {row['flash_kb_std']:.2f}"
            )
            sram_str = (
                f"{row['peak_sram_kb_mean']:.2f}"
                if row["peak_sram_kb_std"] == 0.0
                else f"{row['peak_sram_kb_mean']:.2f} ± {row['peak_sram_kb_std']:.2f}"
            )
            acc_str = f"{row['accuracy_pct_mean']:.2f} ± {row['accuracy_pct_std']:.2f}"
            f1_str = f"{row['macro_f1_pct_mean']:.2f} ± {row['macro_f1_pct_std']:.2f}"
            if name == "Baseline FP32":
                delta_str = "0.00%"
            else:
                delta_str = f"{row['delta_accuracy_pct_mean']:+.2f} ± {row['delta_accuracy_pct_std']:.2f}%"
        else:
            params_str = f"{int(round(row['params_mean'])):,}"
            macs_str = f"{int(round(row['macs_mean'])):,}"
            flash_str = f"{row['flash_kb_mean']:.2f}"
            sram_str = f"{row['peak_sram_kb_mean']:.2f}"
            acc_str = f"{row['accuracy_pct_mean']:.2f}"
            f1_str = f"{row['macro_f1_pct_mean']:.2f}"
            delta_str = "0.00%" if name == "Baseline FP32" else f"{row['delta_accuracy_pct_mean']:+.2f}%"

        lines.append(
            f"| {name} | {params_str} | {macs_str} | {flash_str} | {sram_str} | "
            f"{acc_str} | {f1_str} | {delta_str} |"
        )

    litert_entries = [
        (seed_str, seed_res.get("litert_verification", {}))
        for seed_str, seed_res in report.get("per_seed", {}).items()
    ]
    verified_litert = [item for item in litert_entries if item[1].get("verified")]
    if verified_litert:
        lines.extend(["", "## LiteRT (`.tflite` INT8) Verification", ""])
        for seed_str, lr in verified_litert:
            agree = lr.get("pytorch_int8_agreement_pct")
            agree_text = f"{agree:.2f}%" if agree is not None else "n/a"
            lines.append(
                f"- **Seed `{seed_str}`**: LiteRT Accuracy = `{lr['accuracy_pct']:.2f}%`, "
                f"Macro-F1 = `{lr['macro_f1_pct']:.2f}%`, PyTorch INT8 Top-1 Agreement = "
                f"`{agree_text}` (`{lr['num_samples']}` samples, input `{lr['input_shape']}`)"
            )

    lines.append("")
    lines.append("")
    lines.append("### Paired KD minus CE accuracy (percentage points)")
    for seed, result in report["per_seed"].items():
        lines.append(f"- Seed {seed} (split {result['split_seed']}, order {result['order_seed']}) "
                     f"{result['kd_minus_ce_pp']:+.3f} pp")
    return "\n".join(lines)


def run_ablation(
    cfg: dict[str, Any],
    *,
    config_path: str | Path = "<in-memory>",
    pruning_ratio: float | None = None,
    seeds: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 7-configuration compression ablation across one or more seeds.

    Args:
        cfg: Loaded and validated experiment configuration dictionary.
        config_path: Original YAML path recorded in report metadata.
        pruning_ratio: Structured channel pruning ratio in ``(0.0, 0.95)``.
            Defaults to ``cfg["stages"]["prune"]["target_ratio"]``.
        seeds: One or more non-negative integer seeds. Defaults to
            ``[cfg["experiment"]["seed"]]``.
        output_dir: Output root directory where ``ablation_table.json`` and
            ``ablation_table.md`` are saved. Defaults to
            ``artifacts/<experiment.name>``.

    Returns:
        Complete ablation report dictionary (also saved to JSON and Markdown).
    """
    exp_cfg = cfg["experiment"]
    exp_name = str(exp_cfg["name"])
    target = str(cfg["target"]["name"])

    effective_ratio = (
        float(pruning_ratio)
        if pruning_ratio is not None
        else float(cfg["stages"]["prune"]["target_ratio"])
    )
    if not (0.0 < effective_ratio < 0.95):
        raise ValueError(
            f"pruning_ratio must lie strictly inside (0.0, 0.95); got {effective_ratio}"
        )

    effective_seeds = [int(s) for s in seeds] if seeds else [int(exp_cfg["seed"])]
    if len(set(effective_seeds)) != len(effective_seeds):
        raise ValueError("Ablation seeds must be unique")
    for s in effective_seeds:
        if s < 0:
            raise ValueError(f"All seeds must be non-negative; got {s}")

    resolved_out = Path(output_dir) if output_dir is not None else Path("artifacts") / exp_name
    resolved_out.mkdir(parents=True, exist_ok=True)

    per_seed_list: list[dict[str, Any]] = []
    per_seed_map: dict[str, Any] = {}
    for seed in effective_seeds:
        seed_res = _run_single_seed_ablation(
            cfg=cfg,
            pruning_ratio=effective_ratio,
            seed=seed,
            output_dir=resolved_out,
        )
        per_seed_list.append(seed_res)
        per_seed_map[str(seed)] = seed_res

    summary = _aggregate_ablation_rows(per_seed_list)
    configurations = [row["configuration"] for row in summary]

    report: dict[str, Any] = {
        "experiment": exp_name,
        "target": target,
        "config_path": str(config_path),
        "pruning_ratio": effective_ratio,
        "seeds": effective_seeds,
        "pruned_arch_config": per_seed_list[0]["pruned_arch_config"],
        "configurations": configurations,
        "per_seed": per_seed_map,
        "summary": summary,
    }

    markdown = format_ablation_markdown(report)
    json_path = resolved_out / "ablation_table.json"
    md_path = resolved_out / "ablation_table.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ablation runner."""
    parser = argparse.ArgumentParser(
        description="Run controlled multi-seed compression ablation study."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to pipeline YAML configuration (e.g., configs/imu_esp32.yaml).",
    )
    parser.add_argument(
        "--pruning-ratio",
        type=float,
        default=None,
        help="Structured pruning ratio in (0.0, 0.95). Defaults to config target_ratio.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="One or more random seeds (e.g., --seeds 42 123 999).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for ablation_table.json and ablation_table.md.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_ablation(
        cfg=cfg,
        config_path=args.config,
        pruning_ratio=args.pruning_ratio,
        seeds=args.seeds,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
