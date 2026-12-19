"""Multi-seed controlled compression ablation runner with paired statistics and plots.

Executes controlled compression stages on a shared baseline and pruned checkpoint
per random seed so every downstream variant isolates a single methodological factor:

1. ``Baseline FP32`` (Stage 0)
2. ``+ Structured Pruning`` (Stage 1, before retraining)
3. Optional ``Compact From Scratch (FP32)`` (freshly initialized with the exact pruned
   ``arch_config`` and trained for the full Stage 0 schedule)
4. ``+ Retrain (CE only, KD disabled)`` (Stage 2, ``alpha = 0.0``)
5. ``+ Retrain (CE + KD)`` (Stage 2 with Knowledge Distillation from Stage 0)
6. ``+ PTQ INT8 (MinMax)`` (Stage 3 PTQ only + Stage 4 edge export)
7. ``+ PTQ INT8 (Histogram)`` or ``Percentile`` (Stage 3 PTQ only + Stage 4)
8. ``+ QAT INT8`` (Stage 3 full QAT + Stage 4 + optional LiteRT/ORT verification)

Aggregates results across seeds with sample mean/std, 95% Student-t confidence
intervals, paired statistical tests, pooled confusion matrices, training cost
accounting, strict validation-only model selection, and optional publication plots.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

from data import build_dataloaders
from eval.ablation_cache import cache_identity, load_seed, save_seed
from eval.benchmark import compute_classification_metrics, verify_tflite_litert
from eval.research import METRICS, analysis_plan, compare_arms, research_summary
from eval.runtime import score_export
from eval.statistics import (
    aggregate_confusion_matrices,
    summarize_metric,
)
from eval.study import arm_layout, bind, seed_identity, study_panel
from eval.subject_bootstrap import subject_bootstrap, subject_confusions
from models import build_model
from models.deployment import evaluate_checkpoint
from models.profiler import profile_model
from stages.export.quality import ExportQualityError
from utils.artifacts import (
    StageArtifactManager,
    _digest,
    atomic_output_path,
    atomic_write_json,
    atomic_write_text,
    safe_load_checkpoint_payload,
)
from utils.config import load_config, validate_config
from utils.hardware import matching_validation
from utils.reproducibility import (
    make_loader,
    set_deterministic_seed,
)
from utils.training import load_model_from_checkpoint

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
    """Run deterministic CPU evaluation returning diagnostics, targets, and preds."""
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


def _estimate_train_gflops(
    student_macs: int,
    train_samples: int,
    epochs: int,
    *,
    teacher_macs: int = 0,
) -> float:
    """Estimate analytical training compute in GFLOPs (fwd+bwd ≈ 3× forward FLOPs)."""
    if epochs <= 0 or train_samples <= 0:
        return 0.0
    student_flops_per_sample = 6.0 * float(student_macs)  # 2 FLOPs/MAC * (1 fwd + 2 bwd)
    teacher_flops_per_sample = 2.0 * float(teacher_macs)  # forward-only frozen teacher
    total_flops = (student_flops_per_sample + teacher_flops_per_sample) * float(train_samples) * float(epochs)
    return total_flops / 1e9


def select_best_candidate_on_validation(
    validation_candidates: Sequence[dict[str, Any]],
    *,
    flash_budget_kb: float,
    arena_budget_kb: float,
    exclude_configurations: Sequence[str] = ("Baseline FP32", "+ Structured Pruning"),
) -> dict[str, Any]:
    """Select the winning compressed candidate strictly from validation-split metrics.

    Intentionally accepts and inspects ONLY validation-split accuracy/Macro-F1 and
    hardware budgets so held-out test metrics can never influence model selection.
    """
    excluded = set(exclude_configurations)
    eligible = []
    rejected = []
    for rec in validation_candidates:
        name = str(rec["configuration"])
        if name in excluded:
            continue
        if not all(0 <= float(rec[key]) <= 100 for key in ("val_macro_f1_pct", "val_accuracy_pct")):
            raise ValueError("Invalid validation metrics")
        hw = rec.get("hardware")
        if hw:
            status = hw["compliance"].get("status", "unverified")
            feasible = status in {"estimated_feasible", "measured_feasible"} and hw["compliance"]["feasible"]
        else:
            # Backward-compatible standalone API with explicit model/activation caps.
            feasible = (float(rec["flash_kb"]) <= flash_budget_kb
                        and float(rec["peak_sram_kb"]) <= arena_budget_kb)
            status = "estimated_feasible" if feasible else "infeasible"
        if not feasible:
            rejected.append(dict(configuration=name, status=status))
            continue
        eligible.append(dict(
            configuration=name,
            val_accuracy_pct=float(rec["val_accuracy_pct"]),
            val_macro_f1_pct=float(rec["val_macro_f1_pct"]),
            flash_kb=float(rec["flash_kb"]),
            peak_sram_kb=float(rec["peak_sram_kb"]),
            runtime=rec.get("runtime", "unspecified"),
            provisional=rec.get("provisional", True),
            status=status,
            within_budgets=True,
        ))

    ranked = sorted(
        eligible,
        key=lambda r: (
            r["within_budgets"],
            r["val_macro_f1_pct"],
            r["val_accuracy_pct"],
            -r["flash_kb"],
        ),
        reverse=True,
    )
    winner = ranked[0] if ranked else {}
    return {
        "selection_split": "val",
        "selection_criterion": "within_budgets, val_macro_f1_pct, val_accuracy_pct, -flash_kb",
        "flash_budget_kb": float(flash_budget_kb),
        "arena_budget_kb": float(arena_budget_kb),
        "outcome": "selected" if winner else "no_feasible_solution",
        "rejected": rejected,
        "selected_configuration": winner.get("configuration"),
        "selected_within_budgets": bool(winner),
        "selected_val_accuracy_pct": winner.get("val_accuracy_pct"),
        "selected_val_macro_f1_pct": winner.get("val_macro_f1_pct"),
        "runtime": winner.get("runtime"),
        "provisional": winner.get("provisional"),
        "validation_ranking": ranked,
    }


def _reseed_train_loader(data_bundle: Any, cfg: dict[str, Any], order_seed: int) -> Any:
    """Reuse fixed-split datasets across seeds while refreshing only train batch order."""
    new_bundle = copy.copy(data_bundle)
    settings = dict(cfg, experiment=dict(cfg["experiment"], order_seed=order_seed))
    new_bundle.loaders = {
        name: make_loader(ds, settings, name) for name, ds in data_bundle.datasets.items()
    }
    return new_bundle


def _make_row(
    configuration: str,
    params: int,
    macs: int,
    hardware: dict[str, Any],
    peak_sram_kb: float,
    val_diag: dict[str, Any],
    *,
    train_time_sec: float,
    cumulative_time_sec: float,
    train_epochs: int,
    cumulative_train_epochs: int,
    estimated_train_gflops: float,
    cumulative_train_gflops: float,
) -> dict[str, Any]:
    """Record validation and cost metrics before any held-out evaluation."""
    val_acc = float(val_diag["accuracy"]) * 100.0
    val_macro_f1 = float(val_diag["macro_f1"]) * 100.0
    return {
        "configuration": configuration,
        "params": int(params),
        "macs": int(macs),
        "hardware": hardware,
        "checkpoint_bytes": hardware["resources"].get("checkpoint_bytes"),
        "model_bytes": hardware["resources"].get("model_bytes"),
        "file_kb": round(hardware["resources"]["artifact_bytes"] / 1024, 4),
        "file_kind": hardware["resources"]["representation"],
        "peak_sram_kb": round(float(peak_sram_kb), 4),
        "within_budgets": hardware["compliance"]["feasible"],
        "val_accuracy_pct": val_acc,
        "val_macro_f1_pct": val_macro_f1,
        "train_time_sec": float(train_time_sec),
        "cumulative_time_sec": float(cumulative_time_sec),
        "train_epochs": int(train_epochs),
        "cumulative_train_epochs": int(cumulative_train_epochs),
        "estimated_train_gflops": float(estimated_train_gflops),
        "cumulative_train_gflops": float(cumulative_train_gflops),
    }


def _run_single_seed_ablation(
    cfg: dict[str, Any],
    pruning_ratio: float,
    seed: int,
    output_dir: Path,
    *,
    include_compact_scratch: bool = False,
    shared_bundle: Any | None = None,
) -> tuple[dict[str, Any], Any]:
    """Execute all controlled ablation configurations for a single deterministic seed."""
    search_start = time.perf_counter()
    seed_work_dir = output_dir / "ablation_runs" / f"seed_{seed}"
    seed_work_dir.mkdir(parents=True, exist_ok=False)

    seed_cfg = copy.deepcopy(cfg)
    seed_cfg["dataset"].setdefault("split_seed", int(cfg["experiment"]["seed"]))
    seed_cfg["experiment"]["seed"] = int(seed)
    seed_cfg["stages"]["prune"]["target_ratio"] = float(pruning_ratio)
    deterministic = bool(seed_cfg["experiment"].get("deterministic", True))
    target = str(seed_cfg["target"]["name"])
    flash_budget_kb = float(seed_cfg["target"]["flash_budget_kb"])
    arena_budget_kb = float(seed_cfg["target"]["arena_budget_kb"])
    order_seed = int(seed_cfg["experiment"].get("order_seed", seed))

    set_deterministic_seed(seed, deterministic=deterministic)
    if shared_bundle is None:
        data_bundle = build_dataloaders(seed_cfg)
    else:
        data_bundle = _reseed_train_loader(shared_bundle, seed_cfg, order_seed)

    input_shape = tuple(int(v) for v in data_bundle.input_shape)
    class_names = list(data_bundle.class_names)
    num_classes = len(class_names)
    train_samples = len(data_bundle.datasets["train"])

    rows: list[dict[str, Any]] = []

    base_name, prune_name, retrain_name, quant_name = (
        seed_cfg["stages"][key]["checkpoint_name"]
        for key in ("train_base", "prune", "retrain", "quantize_qat")
    )

    # 1. Baseline FP32 (Stage 0)
    base_mgr = StageArtifactManager(experiment_name="00_base_fp32", artifacts_root=seed_work_dir)
    stage0_cfg = copy.deepcopy(seed_cfg)
    stage0_cfg.setdefault("stages", {}).setdefault("train_base", {})["enabled"] = True
    set_deterministic_seed(seed, deterministic=deterministic)
    t0 = time.perf_counter()
    STAGE0_MOD.run(stage0_cfg, base_mgr, data_bundle=data_bundle, validation_only=True)
    t_base = time.perf_counter() - t0

    base_ckpt = base_mgr.load_checkpoint(base_name, map_location="cpu")
    base_model = load_model_from_checkpoint(base_ckpt, device="cpu")
    base_profile = profile_model(base_model, input_shape=input_shape)
    base_hardware = evaluate_checkpoint(seed_cfg, base_mgr.checkpoint_path(base_name), base_profile)
    base_epochs = int(stage0_cfg["stages"]["train_base"].get("epochs", 30))
    base_gflops = _estimate_train_gflops(base_profile.total_macs, train_samples, base_epochs)

    base_val_diag, _, _ = _evaluate_model_with_preds(
        base_model, data_bundle.val_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="Baseline FP32",
            params=base_profile.total_params,
            macs=base_profile.total_macs,
            hardware=base_hardware,
            peak_sram_kb=base_profile.peak_sram_kb_fp32,
            val_diag=base_val_diag,
            train_time_sec=t_base,
            cumulative_time_sec=t_base,
            train_epochs=base_epochs,
            cumulative_train_epochs=base_epochs,
            estimated_train_gflops=base_gflops,
            cumulative_train_gflops=base_gflops,
        )
    )

    # 2. + Structured Pruning (Stage 1)
    prune_mgr = StageArtifactManager(experiment_name="01_pruned", artifacts_root=seed_work_dir)
    shutil.copy2(base_mgr.checkpoint_path(base_name), prune_mgr.checkpoint_path(base_name))
    stage1_cfg = copy.deepcopy(seed_cfg)
    stage1_cfg.setdefault("stages", {}).setdefault("prune", {})["enabled"] = True
    stage1_cfg["stages"]["prune"]["target_ratio"] = float(pruning_ratio)
    set_deterministic_seed(seed, deterministic=deterministic)
    t0 = time.perf_counter()
    STAGE1_MOD.run(stage1_cfg, prune_mgr, data_bundle=data_bundle, validation_only=True)
    t_prune = time.perf_counter() - t0

    pruned_ckpt = prune_mgr.load_checkpoint(prune_name, map_location="cpu")
    pruned_model = load_model_from_checkpoint(pruned_ckpt, device="cpu")
    pruned_profile = profile_model(pruned_model, input_shape=input_shape)
    pruned_hardware = evaluate_checkpoint(seed_cfg, prune_mgr.checkpoint_path(prune_name), pruned_profile)
    pruned_val_diag, _, _ = _evaluate_model_with_preds(
        pruned_model, data_bundle.val_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Structured Pruning",
            params=pruned_profile.total_params,
            macs=pruned_profile.total_macs,
            hardware=pruned_hardware,
            peak_sram_kb=pruned_profile.peak_sram_kb_fp32,
            val_diag=pruned_val_diag,
            train_time_sec=t_prune,
            cumulative_time_sec=t_base + t_prune,
            train_epochs=0,
            cumulative_train_epochs=base_epochs,
            estimated_train_gflops=0.0,
            cumulative_train_gflops=base_gflops,
        )
    )

    expected_arch = copy.deepcopy(pruned_ckpt["arch_config"])
    expected_params = pruned_profile.total_params
    expected_macs = pruned_profile.total_macs

    # 3. Optional Compact From Scratch (FP32) sharing the exact pruned channel widths
    if include_compact_scratch:
        scratch_mgr = StageArtifactManager(
            experiment_name="01b_compact_scratch", artifacts_root=seed_work_dir
        )
        scratch_cfg = copy.deepcopy(seed_cfg)
        scratch_cfg["model"]["conv_channels"] = list(expected_arch["conv_channels"])
        scratch_cfg["stages"]["train_base"]["enabled"] = True
        scratch_epochs = int(scratch_cfg["stages"]["train_base"].get("epochs", 30))
        set_deterministic_seed(seed, deterministic=deterministic)
        t0 = time.perf_counter()
        STAGE0_MOD.run(scratch_cfg, scratch_mgr, data_bundle=data_bundle, validation_only=True)
        t_scratch = time.perf_counter() - t0

        scratch_ckpt = scratch_mgr.load_checkpoint(base_name, map_location="cpu")
        scratch_model = load_model_from_checkpoint(scratch_ckpt, device="cpu")
        scratch_profile = profile_model(scratch_model, input_shape=input_shape)
        _assert_shared_pruned_geometry(
            "Compact From Scratch (FP32)",
            scratch_ckpt["arch_config"],
            scratch_profile.total_params,
            scratch_profile.total_macs,
            expected_arch,
            expected_params,
            expected_macs,
        )
        scratch_hardware = evaluate_checkpoint(seed_cfg, scratch_mgr.checkpoint_path(base_name), scratch_profile)
        scratch_gflops = _estimate_train_gflops(
            scratch_profile.total_macs, train_samples, scratch_epochs
        )
        scratch_val_diag, _, _ = _evaluate_model_with_preds(
            scratch_model, data_bundle.val_loader, num_classes, class_names
        )
        rows.append(
            _make_row(
                configuration="Compact From Scratch (FP32)",
                params=scratch_profile.total_params,
                macs=scratch_profile.total_macs,
                hardware=scratch_hardware,
                peak_sram_kb=scratch_profile.peak_sram_kb_fp32,
                val_diag=scratch_val_diag,
                train_time_sec=t_scratch,
                cumulative_time_sec=t_scratch,
                train_epochs=scratch_epochs,
                cumulative_train_epochs=scratch_epochs,
                estimated_train_gflops=scratch_gflops,
                cumulative_train_gflops=scratch_gflops,
            )
        )

    # 4. + Retrain (CE only, KD disabled)
    retrain_ce_mgr = StageArtifactManager(experiment_name="02_retrain_ce", artifacts_root=seed_work_dir)
    shutil.copy2(
        base_mgr.checkpoint_path(base_name),
        retrain_ce_mgr.checkpoint_path(base_name),
    )
    shutil.copy2(
        prune_mgr.checkpoint_path(prune_name),
        retrain_ce_mgr.checkpoint_path(prune_name),
    )
    retrain_ce_cfg = _configure_stage2_kd(seed_cfg, kd_enabled=False)
    retrain_epochs = int(retrain_ce_cfg["stages"]["retrain"].get("epochs", 20))
    set_deterministic_seed(seed, deterministic=deterministic)
    t0 = time.perf_counter()
    STAGE2_MOD.run(retrain_ce_cfg, retrain_ce_mgr, data_bundle=data_bundle, validation_only=True)
    t_ce = time.perf_counter() - t0

    retrain_ce_ckpt = retrain_ce_mgr.load_checkpoint(retrain_name, map_location="cpu")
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
    retrain_ce_hardware = evaluate_checkpoint(seed_cfg, retrain_ce_mgr.checkpoint_path(retrain_name), retrain_ce_profile)
    ce_gflops = _estimate_train_gflops(retrain_ce_profile.total_macs, train_samples, retrain_epochs)
    retrain_ce_val_diag, _, _ = _evaluate_model_with_preds(
        retrain_ce_model, data_bundle.val_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Retrain (CE only, KD disabled)",
            params=retrain_ce_profile.total_params,
            macs=retrain_ce_profile.total_macs,
            hardware=retrain_ce_hardware,
            peak_sram_kb=retrain_ce_profile.peak_sram_kb_fp32,
            val_diag=retrain_ce_val_diag,
            train_time_sec=t_ce,
            cumulative_time_sec=t_base + t_prune + t_ce,
            train_epochs=retrain_epochs,
            cumulative_train_epochs=base_epochs + retrain_epochs,
            estimated_train_gflops=ce_gflops,
            cumulative_train_gflops=base_gflops + ce_gflops,
        )
    )

    # 5. + Retrain (CE + KD) from the SAME pruned checkpoint
    retrain_kd_mgr = StageArtifactManager(experiment_name="03_retrain_kd", artifacts_root=seed_work_dir)
    shutil.copy2(
        base_mgr.checkpoint_path(base_name),
        retrain_kd_mgr.checkpoint_path(base_name),
    )
    shutil.copy2(
        prune_mgr.checkpoint_path(prune_name),
        retrain_kd_mgr.checkpoint_path(prune_name),
    )
    retrain_kd_cfg = _configure_stage2_kd(seed_cfg, kd_enabled=True)
    set_deterministic_seed(seed, deterministic=deterministic)
    t0 = time.perf_counter()
    STAGE2_MOD.run(retrain_kd_cfg, retrain_kd_mgr, data_bundle=data_bundle, validation_only=True)
    t_kd = time.perf_counter() - t0

    retrain_kd_ckpt = retrain_kd_mgr.load_checkpoint(retrain_name, map_location="cpu")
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
    retrain_kd_hardware = evaluate_checkpoint(seed_cfg, retrain_kd_mgr.checkpoint_path(retrain_name), retrain_kd_profile)
    kd_gflops = _estimate_train_gflops(
        retrain_kd_profile.total_macs,
        train_samples,
        retrain_epochs,
        teacher_macs=base_profile.total_macs,
    )
    retrain_kd_val_diag, _, _ = _evaluate_model_with_preds(
        retrain_kd_model, data_bundle.val_loader, num_classes, class_names
    )
    rows.append(
        _make_row(
            configuration="+ Retrain (CE + KD)",
            params=retrain_kd_profile.total_params,
            macs=retrain_kd_profile.total_macs,
            hardware=retrain_kd_hardware,
            peak_sram_kb=retrain_kd_profile.peak_sram_kb_fp32,
            val_diag=retrain_kd_val_diag,
            train_time_sec=t_kd,
            cumulative_time_sec=t_base + t_prune + t_kd,
            train_epochs=retrain_epochs,
            cumulative_train_epochs=base_epochs + retrain_epochs,
            estimated_train_gflops=kd_gflops,
            cumulative_train_gflops=base_gflops + kd_gflops,
        )
    )

    retrained_src = retrain_kd_mgr.checkpoint_path(retrain_name)
    non_minmax_obs, non_minmax_label = _resolve_non_minmax_observer(seed_cfg)

    quant_variants = [
        ("04_ptq_minmax", "+ PTQ INT8 (MinMax)", "minmax", False),
        (f"05_ptq_{non_minmax_obs}", non_minmax_label, non_minmax_obs, False),
        ("06_qat_int8", "+ QAT INT8", None, True),
    ]

    litert_verification: dict[str, Any] = {
        "verified": False,
        "reason": f"skipped for target={target}",
    }

    for subdir, label, observer, run_qat in quant_variants:
        q_mgr = StageArtifactManager(experiment_name=subdir, artifacts_root=seed_work_dir)
        shutil.copy2(retrained_src, q_mgr.checkpoint_path(retrain_name))
        q_cfg = _configure_stage3_quant(retrain_kd_cfg, observer=observer, run_qat=run_qat)
        q_epochs = int(q_cfg["stages"]["quantize_qat"].get("qat", {}).get("epochs", 0)) if run_qat else 0

        set_deterministic_seed(seed, deterministic=deterministic)
        t0 = time.perf_counter()
        STAGE3_MOD.run(q_cfg, q_mgr, data_bundle=data_bundle, validation_only=True)
        t_q = time.perf_counter() - t0

        q_ckpt = q_mgr.load_checkpoint(quant_name, map_location="cpu")
        expected = q_cfg["stages"]["quantize_qat"].get("ptq", {}).get("observer", "histogram")
        if q_ckpt["extra"]["observer"] != expected or q_ckpt["extra"]["qat_enabled"] is not run_qat:
            raise ValueError("Quantization checkpoint differs from planned observer or QAT mode")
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

        export_cfg = copy.deepcopy(q_cfg)
        export_cfg.setdefault("stages", {}).setdefault("export_edge", {})["enabled"] = True
        set_deterministic_seed(seed, deterministic=deterministic)
        t_exp0 = time.perf_counter()
        try:
            export_metrics = STAGE4_MOD.run(
                export_cfg, q_mgr, data_bundle=data_bundle, validation_only=True
            )
        except ExportQualityError as exc:
            hardware = evaluate_checkpoint(seed_cfg, q_mgr.checkpoint_path(quant_name), q_profile)
            hardware["compliance"].update(status="infeasible", reason=str(exc))
            q_val_diag, _, _ = _evaluate_model_with_preds(
                q_model, data_bundle.val_loader, num_classes, class_names
            )
            q_val_diag = dict(accuracy=q_val_diag["accuracy"], macro_f1=q_val_diag["macro_f1"],
                              runtime="eager_int8_proxy", provisional=True)
        else:
            hardware = export_metrics["hardware"]
            path = q_mgr.experiment_dir / hardware["resources"]["filename"]
            q_val_diag = score_export(seed_cfg, data_bundle, path, split="val", eager=q_model)
            invalid_runtime = (
                not matching_validation(seed_cfg, hardware["compliance"], q_val_diag)
                or q_val_diag.get("missing_target_evidence")
                or q_val_diag["runtime"] == "eager_int8_proxy"
            )
            if invalid_runtime and hardware["compliance"]["status"] != "infeasible":
                hardware["compliance"].update(status="unverified", feasible=False,
                                              reason="missing_runtime_validation")
        t_exp = time.perf_counter() - t_exp0
        q_gflops = _estimate_train_gflops(q_profile.total_macs, train_samples, q_epochs)

        rows.append(
            _make_row(
                configuration=label,
                params=q_profile.total_params,
                macs=q_profile.total_macs,
                hardware=hardware,
                peak_sram_kb=q_profile.peak_sram_kb_int8,
                val_diag=q_val_diag,
                train_time_sec=t_q + t_exp,
                cumulative_time_sec=t_base + t_prune + t_kd + t_q + t_exp,
                train_epochs=q_epochs,
                cumulative_train_epochs=base_epochs + retrain_epochs + q_epochs,
                estimated_train_gflops=q_gflops,
                cumulative_train_gflops=base_gflops + kd_gflops + q_gflops,
            )
        )

        rows[-1]["validation_runtime"] = q_val_diag

    # Validation-only model selection (never inspects held-out test metrics)
    val_only_records = [
        {
            "configuration": r["configuration"],
            "val_accuracy_pct": r["val_accuracy_pct"],
            "val_macro_f1_pct": r["val_macro_f1_pct"],
            "flash_kb": r["model_bytes"] / 1024 if r["model_bytes"] else None,
            "peak_sram_kb": r["peak_sram_kb"],
            "hardware": r["hardware"],
            "runtime": r.get("validation_runtime", {}).get("runtime", "pytorch_cpu"),
            "provisional": r.get("validation_runtime", {}).get("provisional", True),
        }
        for r in rows
    ]
    selection = select_best_candidate_on_validation(
        val_only_records,
        flash_budget_kb=flash_budget_kb,
        arena_budget_kb=arena_budget_kb,
    )
    return (
        {
            "seed": int(seed),
            "split_seed": seed_cfg["dataset"]["split_seed"],
            "order_seed": order_seed,
            "kd_minus_ce_pp": None,
            "validation_search_seconds": time.perf_counter() - search_start,
            "pruned_arch_config": expected_arch,
            "rows": rows,
            "validation_selection": selection,
            "litert_verification": litert_verification,
            "subject_confusions": {},
        },
        data_bundle,
    )


def _score_frozen_seed(seed_cfg, data_bundle, root, entry, frozen):
    from utils.hardware import deployment_name

    selection = entry["validation_selection"]
    winner = selection["selected_configuration"]
    target = seed_cfg["target"]["name"]
    class_names = list(data_bundle.class_names)
    num_classes = len(class_names)
    rows = entry["rows"]
    subject_counts = {}
    litert_verification = entry["litert_verification"]
    final_models = []
    for name, folder, key in arm_layout(seed_cfg,len(rows)==8):
        directory = root / folder
        checkpoint = safe_load_checkpoint_payload(directory / seed_cfg["stages"][key]["checkpoint_name"])
        if key == "quantize_qat":
            model = STAGE3_MOD.load_quantized_model_from_checkpoint(checkpoint)
        else:
            model = load_model_from_checkpoint(checkpoint,device="cpu")
        final_models.append(model)
        if name == winner:
            deployment = directory / deployment_name(seed_cfg)
            selection["deployment"] = deployment.relative_to(root).as_posix()
    loader = data_bundle.test_loader
    dataset = data_bundle.datasets["test"]
    subjects = getattr(dataset, "subject_ids", None) if seed_cfg["dataset"]["type"] == "uci_har" else None
    if subjects is not None and (
        loader.dataset is not dataset or not isinstance(loader.sampler, SequentialSampler)
    ):
        raise ValueError("Subject scoring requires a sequential test loader")
    for row, model in zip(rows, final_models, strict=True):
        diag, labels, predictions = _evaluate_model_with_preds(
            model, loader, num_classes, class_names
        )
        if subjects is not None:
            if labels != dataset.y.tolist():
                raise ValueError("Test labels do not align with subject IDs")
            subject_counts[row["configuration"]] = subject_confusions(
                labels, predictions, subjects, num_classes
            )
        acc, f1 = 100 * diag["accuracy"], 100 * diag["macro_f1"]
        if row is rows[0]:
            baseline_acc, baseline_f1 = acc, f1
        row.update(
            accuracy_pct=acc, macro_f1_pct=f1,
            delta_accuracy_pct=round(acc - baseline_acc, 4),
            delta_macro_f1_pct=round(f1 - baseline_f1, 4),
            per_class=diag["per_class"], confusion_matrix=diag["confusion_matrix"],
        )
        if row["configuration"] == winner and target == "esp32":
            litert_verification = verify_tflite_litert(
                deployment, data_bundle.test_loader, num_classes, class_names,
                reference_preds=predictions,
            )
        if row["configuration"] == winner:
            result = score_export(seed_cfg, data_bundle, deployment, split="test", frozen=frozen)
            selection.update(
                held_out_runtime=result["runtime"],
                held_out_test_accuracy_pct=100 * result["accuracy"],
                held_out_test_macro_f1_pct=100 * result["macro_f1"],
                held_out_delta_accuracy_pct=round(100 * result["accuracy"] - baseline_acc, 4),
            )
    row_by_name = {r["configuration"]: r for r in rows}
    kd_minus_ce_pp = (
        row_by_name["+ Retrain (CE + KD)"]["accuracy_pct"]
        - row_by_name["+ Retrain (CE only, KD disabled)"]["accuracy_pct"]
    )


    entry.update(subject_confusions=subject_counts,kd_minus_ce_pp=kd_minus_ce_pp,
                 litert_verification=litert_verification)



def _aggregate_ablation_rows(
    per_seed_results: Sequence[dict[str, Any]],
    class_names: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate per-seed metrics into mean, std, 95% t-CIs, and pooled confusion matrices."""
    num_rows = len(per_seed_results[0]["rows"])
    summary: list[dict[str, Any]] = []
    pooled_cms: dict[str, Any] = {}

    metric_fields = (
        ("params", "params"),
        ("macs", "macs"),
        ("file_kb", "file_kb"),
        ("peak_sram_kb", "peak_sram_kb"),
        ("val_accuracy_pct", "val_accuracy_pct"),
        ("val_macro_f1_pct", "val_macro_f1_pct"),
        ("accuracy_pct", "accuracy_pct"),
        ("macro_f1_pct", "macro_f1_pct"),
        ("delta_accuracy_pct", "delta_accuracy_pct"),
        ("delta_macro_f1_pct", "delta_macro_f1_pct"),
        ("train_time_sec", "train_time_sec"),
        ("cumulative_time_sec", "cumulative_time_sec"),
        ("train_epochs", "train_epochs"),
        ("cumulative_train_epochs", "cumulative_train_epochs"),
        ("estimated_train_gflops", "estimated_train_gflops"),
        ("cumulative_train_gflops", "cumulative_train_gflops"),
    )

    for idx in range(num_rows):
        config_name = per_seed_results[0]["rows"][idx]["configuration"]
        kinds = {seed["rows"][idx]["file_kind"] for seed in per_seed_results}
        entry = {"configuration": config_name, "file_kind": next(iter(kinds)) if len(kinds) == 1 else "mixed"}
        for src_key, dst_prefix in metric_fields:
            if src_key == "file_kb" and len(kinds) > 1:
                entry["file_kb_mean"] = entry["file_kb_std"] = None
                continue
            vals = [seed_res["rows"][idx][src_key] for seed_res in per_seed_results]
            stat = summarize_metric(vals, confidence=0.95)
            entry[f"{dst_prefix}_mean"] = stat["mean"]
            entry[f"{dst_prefix}_std"] = stat["std"]
            if src_key in {
                "val_accuracy_pct",
                "val_macro_f1_pct",
                "accuracy_pct",
                "macro_f1_pct",
                "delta_accuracy_pct",
                "delta_macro_f1_pct",
                "cumulative_time_sec",
            }:
                entry[f"{dst_prefix}_ci95_low"] = stat["ci_low"]
                entry[f"{dst_prefix}_ci95_high"] = stat["ci_high"]
                entry[f"{dst_prefix}_ci95_half"] = stat["ci_half_width"]
        summary.append(entry)

        cms = [seed_res["rows"][idx]["confusion_matrix"] for seed_res in per_seed_results]
        pooled_cms[config_name] = aggregate_confusion_matrices(cms, class_names)

    return summary, pooled_cms


def plot_ablation_results(report: dict[str, Any], output_path: Path) -> Path:
    """Render a 2-panel ablation summary figure exclusively from verified JSON data."""
    summary = report["summary"]
    names = [row["configuration"] for row in summary]
    acc_means = np.asarray([row["accuracy_pct_mean"] for row in summary], dtype=np.float64)
    f1_means = np.asarray([row["macro_f1_pct_mean"] for row in summary], dtype=np.float64)
    acc_err = np.asarray(
        [
            row["accuracy_pct_ci95_half"]
            if row.get("accuracy_pct_ci95_half") is not None
            else row["accuracy_pct_std"]
            for row in summary
        ],
        dtype=np.float64,
    )
    f1_err = np.asarray(
        [
            row["macro_f1_pct_ci95_half"]
            if row.get("macro_f1_pct_ci95_half") is not None
            else row["macro_f1_pct_std"]
            for row in summary
        ],
        dtype=np.float64,
    )
    cum_times = np.asarray([row["cumulative_time_sec_mean"] for row in summary], dtype=np.float64)
    kmacs = np.asarray([row["macs_mean"] / 1000 for row in summary], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    y_pos = np.arange(len(names))
    bar_h = 0.36
    err_label = "95% t-CI" if len(report["seeds"]) >= 2 else "single seed"

    ax1.barh(
        y_pos - bar_h / 2,
        acc_means,
        height=bar_h,
        xerr=acc_err if len(report["seeds"]) >= 2 else None,
        capsize=3,
        color="#2563eb",
        alpha=0.90,
        label=f"Test Accuracy ({err_label})",
    )
    ax1.barh(
        y_pos + bar_h / 2,
        f1_means,
        height=bar_h,
        xerr=f1_err if len(report["seeds"]) >= 2 else None,
        capsize=3,
        color="#059669",
        alpha=0.88,
        label=f"Test Macro-F1 ({err_label})",
    )
    ax1.axvline(acc_means[0], color="#475569", linestyle="--", linewidth=1.1, label="Baseline FP32 Acc")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Held-Out Test Score (%)")
    ax1.set_title(
        f"{report['experiment']} — Controlled Ablation ({len(report['seeds'])} Seeds)"
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8)

    # Panel 2: Held-out Macro-F1 vs structural MACs (bubble size proportional to cum train time)
    colors = [
        "#64748b" if "Baseline" in n
        else "#dc2626" if "Structured Pruning" in n
        else "#7c3aed" if "Scratch" in n
        else "#2563eb" if "Retrain" in n
        else "#d97706" if "PTQ" in n
        else "#059669"
        for n in names
    ]
    sizes = 90.0 + 260.0 * (cum_times / max(float(np.max(cum_times)), 1e-6))
    ax2.scatter(kmacs, f1_means, s=sizes, c=colors, alpha=0.88, edgecolors="#0f172a", linewidth=0.9, zorder=3)

    # Sort points by (x, y) to assign deterministic non-overlapping annotation offsets
    order = sorted(range(len(names)), key=lambda i: (round(float(kmacs[i]), 1), float(f1_means[i])))
    x_span = max(float(np.max(kmacs) - np.min(kmacs)), 1.0)
    y_min = max(0.0, float(np.min(f1_means)) - 10.0)
    y_max = min(105.0, float(np.max(f1_means)) + 9.0)
    ax2.set_xlim(max(0.0, float(np.min(kmacs)) - 0.12 * x_span), float(np.max(kmacs)) + 0.30 * x_span)
    ax2.set_ylim(y_min, y_max)

    cluster_counts: dict[int, int] = {}
    for idx in order:
        name = names[idx]
        short_lbl = (
            name.replace(" (CE only, KD disabled)", " (CE)")
            .replace(" (FP32)", "")
            .replace("+ PTQ INT8 ", "PTQ ")
            .replace("+ Retrain ", "Retrain ")
            .replace("+ QAT INT8", "QAT INT8")
            .replace("+ Structured Pruning", "Pruned")
        )
        bucket = int(round(float(kmacs[idx]) / max(x_span * 0.08, 1.0)))
        rank = cluster_counts.get(bucket, 0)
        cluster_counts[bucket] = rank + 1

        if float(kmacs[idx]) >= float(np.max(kmacs)) - 0.05 * x_span:
            offset = (-12, -24)
            ha = "right"
        elif "Pruned" in short_lbl:
            offset = (12, 4)
            ha = "left"
        elif float(kmacs[idx]) <= float(np.min(kmacs)) + 0.08 * x_span:
            left_slots = [(8, -56), (10, -28), (12, 16), (12, 36)]
            offset = left_slots[rank % len(left_slots)]
            ha = "left"
        else:
            mid_slots = [(20, -34), (24, -10), (16, 16), (18, 36)]
            offset = mid_slots[rank % len(mid_slots)]
            ha = "left"

        ax2.annotate(
            f"{short_lbl} ({f1_means[idx]:.1f}%, {cum_times[idx]:.0f}s)",
            (kmacs[idx], f1_means[idx]),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            va="center",
            fontsize=7.5,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7, "shrinkA": 0, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
            zorder=4,
        )
    ax2.set_xlabel("Structural compute (kMACs)")
    ax2.set_ylabel("Held-Out Test Macro-F1 (%)")
    ax2.set_title("Macro-F1 vs. Compute (Marker Area ∝ Cum. Training Time)")
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    with atomic_output_path(output_path) as tmp_png:
        fig.savefig(tmp_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _mean_sd(mean, sd):
    return f"{mean:.2f} ± {sd:.2f}" if sd is not None else f"{mean:.2f}"


def _interval(low, high):
    return f"[{low:+.3g}, {high:+.3g}]" if low is not None else "n/a"


def format_ablation_markdown(report: dict[str, Any]) -> str:
    """Format an ablation report dictionary into a publication-ready Markdown report."""
    seeds = report["seeds"]
    multi_seed = len(seeds) > 1
    pruned_arch = report.get("pruned_arch_config", {})
    lines = [
        f"# Compression Ablation Study ({report['experiment']})",
        "",
        f"- **Target**: `{report['target']}`",
        f"- **Config**: `{report['config_path']}`",
        f"- **Pruning Ratio**: `{report['pruning_ratio']:.2f}` (pruned arch: `{json.dumps(pruned_arch)}`)",
        f"- **Seeds**: `{', '.join(str(s) for s in seeds)}` (n={len(seeds)})",
    ]
    split_audit = report.get("split_audit")
    if isinstance(split_audit, dict) and split_audit:
        lines.append(
            f"- **Split Policy**: `{split_audit.get('split_policy', 'unknown')}` | "
            f"Standardizer fit split: `{split_audit.get('standardizer_fit_split')}`"
        )
        if "geo_split_status" in split_audit:
            lines.append(f"- **Geographic/Duplicate Status**: `{split_audit['geo_split_status']}`")

    lines.extend(
        [
            "",
            "| Configuration | Params | MACs | File (KiB, kind) | Analytical activations (KiB) | Accuracy (%) | Macro-F1 (%) | Δ Accuracy vs. Baseline |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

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
            flash_str = "n/a" if row["file_kind"] == "mixed" else (
                f"{row['file_kb_mean']:.2f}"
                if row["file_kb_std"] == 0.0
                else f"{row['file_kb_mean']:.2f} ± {row['file_kb_std']:.2f}"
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
            flash_str = f"{row['file_kb_mean']:.2f}"
            sram_str = f"{row['peak_sram_kb_mean']:.2f}"
            acc_str = f"{row['accuracy_pct_mean']:.2f}"
            f1_str = f"{row['macro_f1_pct_mean']:.2f}"
            delta_str = "0.00%" if name == "Baseline FP32" else f"{row['delta_accuracy_pct_mean']:+.2f}%"

        flash_str = "n/a" if row["file_kind"] == "mixed" else f"{flash_str} ({row['file_kind']})"
        lines.append(
            f"| {name} | {params_str} | {macs_str} | {flash_str} | {sram_str} | "
            f"{acc_str} | {f1_str} | {delta_str} |"
        )

    lines.extend(
        [
            "",
            "## Confidence Intervals, Validation Scores & Training Cost",
            "",
            "| Configuration | Val Macro-F1 (%) | Test Acc 95% CI (%) | Test Macro-F1 95% CI (%) | Cum. Epochs | Cum. Time (s) | Cum. Est. Train GFLOPs |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["summary"]:
        acc_ci = _interval(row["accuracy_pct_ci95_low"], row["accuracy_pct_ci95_high"])
        f1_ci = _interval(row["macro_f1_pct_ci95_low"], row["macro_f1_pct_ci95_high"])
        lines.append(
            f"| {row['configuration']} | {row['val_macro_f1_pct_mean']:.2f} | {acc_ci} | {f1_ci} | "
            f"{int(round(row['cumulative_train_epochs_mean']))} | "
            f"{row['cumulative_time_sec_mean']:.1f} | {row['cumulative_train_gflops_mean']:.2f} |"
        )

    paired = report.get("paired_comparisons", {})
    if paired:
        lines.extend(
            [
                "",
                "## Paired Statistical Comparisons (Candidate − Reference)",
                "",
                "Fixed-split seed variation. Intervals are pointwise. Decisions use Holm-adjusted p-values.",
                "Descriptive only. Test-informed claims require untouched confirmation data. Inconclusive results cannot establish equivalence.",
                "",
                "| Contrast | Metric | Family | Δ ± SD (pp) | 95% CI | Cohen dz [95% CI] | t p raw / Holm | Wilcoxon raw / Holm | Evidence |",
                "|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )

        def number(x):
            return "n/a" if x is None else f"{x:.4g}"

        margins = []
        for key, comp in paired.items():
            for metric in METRICS:
                r = comp[metric]
                lines.append(
                    f"| {comp['candidate']} − {comp['reference']} | {metric} | {r['family']} | "
                    f"{_mean_sd(r['mean_delta'], r['std_delta'])} | {_interval(r['ci_low'], r['ci_high'])} | "
                    f"{number(r['cohen_dz'])} {_interval(r['cohen_dz_ci_low'], r['cohen_dz_ci_high'])} | "
                    f"{number(r['t_pvalue'])} / {number(r['t_pvalue_adjusted'])} | "
                    f"{number(r['wilcoxon_pvalue'])} / {number(r['wilcoxon_pvalue_adjusted'])} | "
                    f"`{r['evidence']}` |"
                )
                for kind in ("equivalence", "non_inferiority"):
                    if kind in r:
                        test = r[kind]
                        margins.append(
                            f"| {key}.{metric} | {kind} | {test['margin_pp']} | "
                            f"{100 * test['ci_level']:g}% {test['interval_type']} | "
                            f"{number(test['ci_low'])} | {number(test['ci_high'])} | "
                            f"{number(test['pvalue'])} / {number(test['pvalue_adjusted'])} | "
                            f"{test['established']} |"
                        )
        if margins:
            lines.extend(["", "### Prespecified practical margins", "",
                          "| Endpoint | Test | Margin (pp) | Pointwise CI level | Lower | Upper | p raw / Holm | Statistical criterion met |",
                          "|---|---|---:|---|---:|---:|---:|---|", *margins])

    cluster = report["subject_bootstrap"]
    if cluster["status"] == "computed":
        lines.extend([
            "", "## Held-out subject uncertainty",
            f"Paired 95% percentile intervals over {cluster['subjects']} subjects, "
            f"{cluster['resamples']} resamples with fixed trained models. "
            "These intervals describe subject sampling separately from seed variation.",
            "", "| Contrast | Accuracy 95% CI (pp) | Macro-F1 95% CI (pp) |", "|---|---:|---:|",
        ])
        for key, metrics in cluster["comparisons_pp"].items():
            intervals = [_interval(metrics[m]["ci_low"], metrics[m]["ci_high"])
                         for m in ("accuracy", "macro_f1")]
            lines.append(f"| {key} | {intervals[0]} | {intervals[1]} |")
    elif cluster["status"] == "pending":
        lines.append(f"Subject bootstrap pending ({cluster['reason']}).")

    val_sel = report.get("validation_selection_summary")
    if isinstance(val_sel, dict):
        lines.extend(
            [
                "",
                "## Validation-Only Model Selection & Independent Held-Out Test Evaluation",
                "",
                f"- **Selection rule**: `{val_sel['selection_criterion']}` (strictly on `val` split)",
                f"- **Provisional host selection**: {val_sel['provisional']}",
                f"- **Selected per seed**: `{val_sel['selected_counts']}`",
                f"- **Held-out Test Accuracy of validation-selected winners**: "
                f"`{_mean_sd(val_sel['held_out_test_accuracy_pct']['mean'], val_sel['held_out_test_accuracy_pct']['std'])}%`",
                f"- **Held-out Test Macro-F1 of validation-selected winners**: "
                f"`{_mean_sd(val_sel['held_out_test_macro_f1_pct']['mean'], val_sel['held_out_test_macro_f1_pct']['std'])}%`",
            ]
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
        lines.append(
            f"- Seed {seed} (split {result['split_seed']}, order {result['order_seed']}) "
            f"{result['kd_minus_ce_pp']:+.3f} pp"
        )
    return "\n".join(lines)


def _study_plan(cfg, seeds, ratio, scratch, identity):
    from utils.hardware import deployment_name

    research = cfg.get("research", {})
    q = cfg["stages"]["quantize_qat"]
    method = q.get("ptq", {}).get("observer", "histogram").lower()
    other, label = _resolve_non_minmax_observer(cfg)
    plan = analysis_plan(label, scratch, seeds, research.get("margins_pp", {}),
                         configured_minmax=method == "minmax", alpha=research.get("alpha", 0.05))
    backend = identity["quantization_backend"]
    qat = STAGE3_MOD.build_qat_qconfig(method, backend).activation()
    plan.update(
        pruning_ratio=ratio, compact_scratch=scratch,
        arms=[x[0] for x in arm_layout(cfg, scratch)],
        study_inputs_sha256=_digest(identity),
        configuration_sha256=identity["configuration_sha256"],
        ordered_indices_sha256=identity["run"]["ordered_indices_sha256"],
        order_seeds=[seed_identity(identity, cfg, s)["order_seed"] for s in seeds],
        training_device=identity["training_device"],
        backend=backend,
        deployment=deployment_name(cfg),
        selection=["feasible", "validation_macro_f1", "validation_accuracy", "smaller_artifact", "arm_order"],
        excluded_from_selection=["Baseline FP32", "+ Structured Pruning"],
        test_arm_runtime="pytorch_cpu",
        stages=cfg["stages"],
        model=cfg["model"],
        split_seed=identity["run"]["split_seed"],
        splits=identity["run"]["splits"],
        effective_kd=_configure_stage2_kd(cfg, kd_enabled=True)["stages"]["retrain"],
        qat_method=method,
        qat_activation=type(qat.activation_post_process).__name__,
        ptq_activations={m: type(STAGE3_MOD.build_ptq_qconfig(m, backend).activation()).__name__
                         for m in ("minmax", other)},
        margin_rationale=research.get("margin_rationale"),
        margin_families={kind: sorted(mapping) for kind, mapping in plan["margins_pp"].items()},
        minimum_seed_count=5, matched_by="training_seed",
    )
    return plan


def run_ablation(
    cfg: dict[str, Any],
    *,
    config_path: str | Path = "<in-memory>",
    pruning_ratio: float | None = None,
    seeds: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
    include_compact_scratch: bool | None = None,
    plot_path: str | Path | None = None,
    resume: bool = False,
    plan_only: bool = False,
    expected_plan_sha256: str | None = None,
) -> dict[str, Any]:
    """Run controlled multi-seed compression ablation with paired stats and validation selection."""
    validate_config(cfg, search=True)
    exp_cfg = cfg["experiment"]
    exp_name = str(exp_cfg["name"])
    target = str(cfg["target"]["name"])
    research_cfg = cfg.get("research") or {}

    effective_ratio = (
        float(pruning_ratio)
        if pruning_ratio is not None
        else float(research_cfg.get("pruning_ratio", cfg["stages"]["prune"]["target_ratio"]))
    )
    if not (0.0 < effective_ratio < 0.95):
        raise ValueError(
            f"pruning_ratio must lie strictly inside (0.0, 0.95); got {effective_ratio}"
        )

    if seeds is not None:
        effective_seeds = [int(s) for s in seeds]
    elif research_cfg.get("seeds"):
        effective_seeds = [int(s) for s in research_cfg["seeds"]]
    else:
        effective_seeds = [int(exp_cfg["seed"])]

    if research_cfg.get("seeds") and effective_seeds != research_cfg["seeds"]:
        raise ValueError("Incomplete or reordered study seed panel")
    if research_cfg.get("include_compact_scratch") and include_compact_scratch is False:
        raise ValueError("Missing required compact scratch arm")
    if not effective_seeds:
        raise ValueError("Ablation requires at least one seed")
    if len(set(effective_seeds)) != len(effective_seeds):
        raise ValueError("Ablation seeds must be unique")
    for s in effective_seeds:
        if s < 0:
            raise ValueError(f"All seeds must be non-negative; got {s}")

    use_compact_scratch = (
        bool(include_compact_scratch)
        if include_compact_scratch is not None
        else bool(research_cfg.get("include_compact_scratch", False))
    )

    resolved_out = Path(output_dir) if output_dir is not None else Path(exp_cfg.get("artifacts_dir", "artifacts")) / exp_name
    resolved_out.mkdir(parents=True, exist_ok=True)

    shared_bundle = build_dataloaders(cfg)
    identity = cache_identity(cfg, shared_bundle, effective_ratio, use_compact_scratch)
    plan = _study_plan(cfg, effective_seeds, effective_ratio, use_compact_scratch, identity)
    identity["analysis_plan_sha256"] = _digest(plan)
    if expected_plan_sha256 is not None and expected_plan_sha256 != identity["analysis_plan_sha256"]:
        raise ValueError("Registered analysis plan digest mismatch")
    plan_path = resolved_out / "analysis_plan.json"
    runs = resolved_out / "ablation_runs"
    freeze = resolved_out / "validation_freeze.json"
    existing = any((resolved_out/name).exists() for name in (
        "analysis_plan.json","ablation_runs","validation_freeze.json","ablation_table.json",
        "ablation_table.md","ablation_report.json","research_summary.json","study_identity.json"))
    if existing:
        if not resume:
            raise FileExistsError("Study exists. Use --resume or a fresh output directory.")
        if not plan_path.is_file() or json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Invalid ablation cache: missing or changed analysis plan. Use a fresh output directory.")
    if plot_path and Path(plot_path).exists():
        raise FileExistsError("Use a fresh plot path")

    if not existing:
        atomic_write_json(plan_path,plan)
    try:
        bind(resolved_out/"study_identity.json",identity,create=not existing)
    except ValueError as exc:
        raise ValueError("Invalid ablation cache: study identity changed") from exc
    if plan_only:
        return dict(outcome="planned", analysis_plan=plan, sha256=identity["analysis_plan_sha256"])
    per_seed_list = []
    per_seed_map = {}
    inventories = {}
    for seed in effective_seeds:
        path = runs / f"seed_{seed}" / "seed_result.json"
        current = seed_identity(identity,cfg,seed)
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("Unsafe seed cache")
        if path.exists() or freeze.exists():
            seed_res, inventories[str(seed)] = load_seed(path,cfg,current)
        else:
            if path.parent.exists():
                # Keep interrupted work intact. Never resume from unverified partial weights.
                from uuid import uuid4
                path.parent.rename(runs / f".interrupted-{seed}-{uuid4().hex}")
            seed_res, _ = _run_single_seed_ablation(
                cfg=cfg, pruning_ratio=effective_ratio, seed=seed, output_dir=resolved_out,
                include_compact_scratch=use_compact_scratch, shared_bundle=shared_bundle,
            )
            inventories[str(seed)] = save_seed(path,cfg,current,seed_res)
        per_seed_list.append(seed_res)
        per_seed_map[str(seed)] = seed_res

    final_paths = [runs / f"seed_{seed}" / "final_result.json" for seed in effective_seeds]
    if not freeze.exists() and any(p.exists() for p in final_paths):
        raise ValueError("Missing validation manifest for scored study")
    # Recompute after training so changed external qualification files cannot
    # produce a panel with mixed measurement or prediction evidence.
    latest = cache_identity(cfg,shared_bundle,effective_ratio,use_compact_scratch)
    latest["analysis_plan_sha256"] = _digest(json.loads(plan_path.read_text(encoding="utf-8")))
    bind(resolved_out/"study_identity.json",latest)
    frozen = study_panel(cfg,resolved_out,plan,identity,create=True)

    def publish_evidence(report):
        atomic_write_json(
            resolved_out / "research_summary.json",
            research_summary(report, identity, inventories, shared_bundle, cfg),
        )

    class_names = list(shared_bundle.class_names)
    split_audit = getattr(shared_bundle, "split_audit", {})
    if frozen is None:
        report = dict(outcome="no_feasible_solution", analysis_plan=plan, per_seed=per_seed_map, seeds=effective_seeds,
                      validation_selection_summary={"selection_split": "val", "selected_counts": {}})
        publish_evidence(report)
        atomic_write_json(resolved_out / "ablation_table.json", report)
        atomic_write_text(resolved_out / "ablation_table.md", "# No feasible solution across all seeds\n")
        return report
    # Validate all existing final caches first, including the last seed.
    pending = []
    for path, entry in zip(final_paths,per_seed_list,strict=True):
        if not path.exists():
            pending.append((path,entry))
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        digest = saved.pop("sha256")
        if (digest != _digest(saved) or saved["freeze"] != frozen
                or saved["validation"] != _digest(entry) or saved["result"]["seed"] != entry["seed"]):
            raise ValueError("Invalid ablation cache: stale final scores")
        entry.update(saved["result"])
    for path, entry in pending:
        validation = _digest(entry)
        _score_frozen_seed(cfg,shared_bundle,path.parent,entry,frozen)
        saved = dict(freeze=frozen,validation=validation,result=entry)
        atomic_write_json(path,dict(saved,sha256=_digest(saved)))
    summary, pooled_cms = _aggregate_ablation_rows(per_seed_list, class_names)
    paired_comps = compare_arms(per_seed_list, plan)
    configurations = [row["configuration"] for row in summary]

    selected_counts: dict[str, int] = {}
    for seed_res in per_seed_list:
        win_cfg = seed_res["validation_selection"]["selected_configuration"]
        selected_counts[win_cfg] = selected_counts.get(win_cfg, 0) + 1

    val_selection_summary = {
        "selection_split": "val",
        "provisional": any(s["validation_selection"]["provisional"] for s in per_seed_list),
        "selection_criterion": per_seed_list[0]["validation_selection"]["selection_criterion"],
        "selected_counts": selected_counts,
        "held_out_test_accuracy_pct": summarize_metric(
            [s["validation_selection"]["held_out_test_accuracy_pct"] for s in per_seed_list]
        ),
        "held_out_test_macro_f1_pct": summarize_metric(
            [s["validation_selection"]["held_out_test_macro_f1_pct"] for s in per_seed_list]
        ),
    }

    report: dict[str, Any] = {
        "outcome": "selected",
        "validation_freeze_sha256": frozen,
        "experiment": exp_name,
        "target": target,
        "config_path": str(config_path),
        "pruning_ratio": effective_ratio,
        "include_compact_scratch": use_compact_scratch,
        "seeds": effective_seeds,
        "class_names": class_names,
        "split_audit": split_audit,
        "pruned_arch_config": per_seed_list[0]["pruned_arch_config"],
        "configurations": configurations,
        "per_seed": per_seed_map,
        "summary": summary,
        "analysis_plan": plan,
        "paired_comparisons": paired_comps,
        "subject_bootstrap": (
            subject_bootstrap(per_seed_list, plan)
            if cfg["dataset"]["type"] == "uci_har" else {"status": "not_applicable"}
        ),
        "pooled_confusion_matrices": pooled_cms,
        "validation_selection_summary": val_selection_summary,
    }

    markdown = format_ablation_markdown(report)
    json_path = resolved_out / "ablation_table.json"
    md_path = resolved_out / "ablation_table.md"
    publish_evidence(report)
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, markdown + "\n", encoding="utf-8")

    if plot_path is not None:
        plot_ablation_results(report, Path(plot_path))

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
        help="One or more random seeds (e.g., --seeds 42 123 456 789 999).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for ablation_table.json and ablation_table.md.",
    )
    parser.add_argument(
        "--include-compact-scratch",
        action="store_true",
        default=None,
        help="Include Compact From Scratch (FP32) matching the pruned architecture.",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional PNG path to save a 2-panel ablation summary plot.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse validated per-seed seed_result.json checkpoints if present.",
    )
    parser.add_argument("--plan-only", action="store_true", help="Freeze inputs and print plan SHA-256 before training")
    parser.add_argument("--expected-plan-sha256", help="Require a previously registered plan hash")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    report = run_ablation(
        cfg=cfg,
        config_path=args.config,
        pruning_ratio=args.pruning_ratio,
        seeds=args.seeds,
        output_dir=args.output_dir,
        include_compact_scratch=args.include_compact_scratch,
        plot_path=args.plot_out,
        resume=args.resume, plan_only=args.plan_only, expected_plan_sha256=args.expected_plan_sha256,
    )
    if args.plan_only:
        print(report["sha256"])
    return 2 if report.get("outcome") == "no_feasible_solution" else 0


if __name__ == "__main__":
    sys.exit(main())
