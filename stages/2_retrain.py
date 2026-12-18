"""Stage 2: Post-pruning recovery fine-tuning with Knowledge Distillation.

Tensor Shapes & Knowledge Distillation Objective:
    - Input batch ``x``: ``(B, C_in, T)`` float32 (default ``(B, 6, 128)``).
    - Student logits ``z_s`` and frozen teacher logits ``z_t``: ``(B, K)``.
    - Combined loss:
      ``L_KD = (1 - alpha) * L_CE(y, softmax(z_s)) + alpha * T^2 * KL(softmax(z_t / T) || softmax(z_s / T))``
      where ``alpha in [0, 1]`` balances hard-label supervision and soft teacher
      probabilities, and temperature ``T > 0`` softens logits (scaled by ``T^2``
      to preserve gradient magnitude relative to ``L_CE``).

Memory & Checkpointing:
    - Instantiates the narrowed student architecture from ``pruned_model.pth``
      using saved ``arch_config`` and preserves that updated ``arch_config`` in
      ``retrained_model.pth`` for Stage 3 quantization and Stage 4 export.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data import build_dataloaders
from models import build_model, profile_model
from utils.artifacts import StageArtifactManager, file_sha256
from utils.reproducibility import reset_training_rng, set_deterministic_seed
from utils.training import (
    evaluate_classifier,
    load_model_from_checkpoint,
    resolve_device,
)

logger = logging.getLogger("edge_compress.stage2_retrain")


def compute_kd_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    alpha: float = 0.5,
    temperature: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute cross-entropy plus optional temperature-scaled KL distillation loss.

    Args:
        student_logits: Student output logits of shape ``(B, K)``.
        targets: Ground-truth class indices of shape ``(B,)``.
        teacher_logits: Optional frozen teacher logits of shape ``(B, K)``.
        alpha: Distillation mixing weight in ``[0.0, 1.0]``.
        temperature: Softmax temperature ``T > 0``.

    Returns:
        Tuple ``(total_loss, breakdown)`` with scalar tensor loss and floats
        ``{"total_loss", "ce_loss", "kl_loss"}``.
    """
    ce_loss = F.cross_entropy(student_logits, targets)
    if teacher_logits is None or alpha <= 0.0:
        return ce_loss, {
            "total_loss": float(ce_loss.item()),
            "ce_loss": float(ce_loss.item()),
            "kl_loss": 0.0,
        }

    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    log_p_student = F.log_softmax(student_logits / temperature, dim=1)
    p_teacher = F.softmax(teacher_logits.detach() / temperature, dim=1)
    kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean")

    total_loss = (1.0 - alpha) * ce_loss + alpha * (temperature**2) * kl_loss
    return total_loss, {
        "total_loss": float(total_loss.item()),
        "ce_loss": float(ce_loss.item()),
        "kl_loss": float(kl_loss.item()),
    }


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *,
    validation_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 2 recovery fine-tuning with optional Knowledge Distillation."""
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))
    device = resolve_device(exp_cfg.get("device", "cpu"))

    stage_cfg = cfg["stages"]["retrain"]
    ckpt_name = str(stage_cfg["checkpoint_name"])
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            raise FileNotFoundError(
                f"Stage 'retrain' is disabled, but checkpoint '{ckpt_name}' "
                f"does not exist in {artifact_mgr.experiment_dir}"
            )
        split = "val" if validation_only else "test"
        bundle = data_bundle or build_dataloaders(cfg)
        artifact_mgr.bind_run(cfg, bundle)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location=device)
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_verified_stage_metrics(
                metrics_name,
                stage="retrain",
                checkpoint_filename=ckpt_name,
                checkpoint_payload=ckpt,
            )
        else:
            model = load_model_from_checkpoint(ckpt, device=device)
            restored = evaluate_classifier(model, bundle.loaders[split], device=device)
            profile = profile_model(model, input_shape=bundle.input_shape)
            metrics = {
                "stage": "retrain",
                "arch_config": model.export_architecture_config(),
                f"{split}_accuracy": float(restored["accuracy"]),
                f"{split}_loss": float(restored["loss"]),
                "total_params": profile.total_params,
                "total_macs": profile.total_macs,
                "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
                "checkpoint_sha256": file_sha256(artifact_mgr.checkpoint_path(ckpt_name)),
                "provenance": ckpt.get("provenance"),
                "checkpoint_path": str(artifact_mgr.checkpoint_path(ckpt_name)),
            }
        logger.info(
            "[Stage 2] Loaded existing retrained checkpoint '%s' (test_acc=%.2f%%)",
            ckpt_name,
            100.0 * float(metrics.get("test_accuracy", 0.0)),
        )
        return metrics

    set_deterministic_seed(seed=seed, deterministic=deterministic)
    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)

    upstream_path = artifact_mgr.resolve_previous_checkpoint("retrain", cfg)
    if upstream_path is None:
        raise FileNotFoundError(
            f"No upstream checkpoint found prior to 'retrain' in {artifact_mgr.experiment_dir}"
        )
    student_ckpt = artifact_mgr.load_checkpoint(upstream_path.name, map_location=device)
    scratch = stage_cfg.get("compact_scratch", False)
    if scratch:
        # Use the pruned geometry only. The teacher remains the original full network.
        student = build_model(cfg, arch_config=student_ckpt["arch_config"]).to(device)
    else:
        student = load_model_from_checkpoint(student_ckpt, device=device)
    pre_retrain_score = evaluate_classifier(student, bundle.val_loader, device=device)

    kd_cfg = stage_cfg.get("distillation", {})
    kd_enabled = bool(kd_cfg.get("enabled", True))
    alpha = float(kd_cfg.get("alpha", 0.5)) if kd_enabled else 0.0
    temperature = float(kd_cfg.get("temperature", 4.0))

    teacher: nn.Module | None = None
    if kd_enabled and alpha > 0.0:
        teacher_ckpt_name = str(cfg["stages"]["train_base"]["checkpoint_name"])
        if not artifact_mgr.checkpoint_exists(teacher_ckpt_name):
            raise FileNotFoundError(
                f"Knowledge distillation enabled, but teacher checkpoint "
                f"'{teacher_ckpt_name}' not found in {artifact_mgr.experiment_dir}"
            )
        teacher_ckpt = artifact_mgr.load_checkpoint(teacher_ckpt_name, map_location=device)
        teacher = load_model_from_checkpoint(teacher_ckpt, device=device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)

    epochs = int(stage_cfg.get("epochs", 20))
    lr = float(stage_cfg.get("lr", 8e-4))
    weight_decay = float(stage_cfg.get("weight_decay", 1e-4))

    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(student.state_dict())
    history: list[dict[str, float | int]] = []

    reset_training_rng(bundle.train_loader, seed)
    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        running_ce = 0.0
        running_kl = 0.0
        running_correct = 0
        running_total = 0

        for batch_index, (x_batch, y_batch) in enumerate(bundle.train_loader):
            if stage_cfg.get("robust_augmentation", False):
                from eval.robustness import augment_training_batch

                x_batch = augment_training_batch(x_batch, bundle.standardizer, [seed, epoch, batch_index])
            x_dev = x_batch.to(device)
            y_dev = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            student_logits = student(x_dev)  # (B, K)

            teacher_logits: torch.Tensor | None = None
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(x_dev)

            loss, parts = compute_kd_loss(
                student_logits=student_logits,
                targets=y_dev,
                teacher_logits=teacher_logits,
                alpha=alpha,
                temperature=temperature,
            )
            loss.backward()
            optimizer.step()

            bsz = int(y_dev.shape[0])
            running_loss += parts["total_loss"] * bsz
            running_ce += parts["ce_loss"] * bsz
            running_kl += parts["kl_loss"] * bsz
            running_correct += int((student_logits.argmax(dim=1) == y_dev).sum().item())
            running_total += bsz

        scheduler.step()

        val_eval = evaluate_classifier(student, bundle.val_loader, device=device)
        val_acc = float(val_eval["accuracy"])
        val_loss = float(val_eval["loss"])

        history.append(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": running_loss / max(running_total, 1),
                "train_ce_loss": running_ce / max(running_total, 1),
                "train_kl_loss": running_kl / max(running_total, 1),
                "train_accuracy": running_correct / max(running_total, 1),
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )

        is_better = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(student.state_dict())

    student.load_state_dict(best_state_dict)
    val_final = evaluate_classifier(student, bundle.val_loader, device=device)
    score = val_final if validation_only else evaluate_classifier(student, bundle.test_loader, device=device)
    held_out = {} if validation_only else {
        "test_accuracy": float(score["accuracy"]), "test_loss": float(score["loss"])
    }
    profile = profile_model(student, input_shape=bundle.input_shape)
    arch_config = student.export_architecture_config()

    ckpt_metrics = {
        "best_epoch": best_epoch,
        "best_val_accuracy": float(val_final["accuracy"]),
        "best_val_loss": float(val_final["loss"]),
        **held_out,
        "pre_retrain_val_accuracy": float(pre_retrain_score["accuracy"]),
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
    }

    student_extra = student_ckpt.get("extra", {})
    bundle_std = getattr(bundle, "standardizer", None)
    standardizer_meta = (
        student_extra["standardizer"]
        if "standardizer" in student_extra
        else (bundle_std.to_dict() if bundle_std is not None else None)
    )

    ckpt_path = artifact_mgr.save_checkpoint(
        filename=ckpt_name,
        model_state_dict={k: v.cpu() for k, v in student.state_dict().items()},
        model_config=arch_config,
        stage="retrain",
        metrics=ckpt_metrics,
        seed=seed,
        extra={
            "source_checkpoint": str(upstream_path),
            "standardizer": standardizer_meta,
            "compact_scratch": scratch,
            "robust_augmentation": stage_cfg.get("robust_augmentation", False),
            "distillation": {
                "enabled": kd_enabled and alpha > 0.0,
                "alpha": alpha,
                "temperature": temperature,
            },
            "best_epoch": best_epoch,
            "history": history,
        },
    )
    disk_size_kb = ckpt_path.stat().st_size / 1024.0

    full_metrics: dict[str, Any] = {
        "stage": "retrain",
        "arch_config": arch_config,
        "distillation_enabled": kd_enabled and alpha > 0.0,
        "alpha": alpha,
        "temperature": temperature,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "pre_retrain_val_accuracy": float(pre_retrain_score["accuracy"]),
        "best_val_accuracy": float(val_final["accuracy"]),
        "best_val_loss": float(val_final["loss"]),
        **held_out,
        "accuracy_recovery": float(val_final["accuracy"]) - float(pre_retrain_score["accuracy"]),
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "weight_kb_fp32": profile.weight_kb_fp32,
        "weight_kb_int8_est": profile.weight_kb_int8_est,
        "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
        "disk_size_kb": disk_size_kb,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "provenance": artifact_mgr.last_saved_provenance,
        "checkpoint_path": str(ckpt_path),
    }
    artifact_mgr.save_metrics(metrics_name, full_metrics)

    logger.info(
        "[Stage 2] Retrain%s complete | best_epoch=%d/%d | pre=%.2f%% -> post=%.2f%% | params=%d | MACs=%d",
        "+KD" if (kd_enabled and alpha > 0.0) else "",
        best_epoch,
        epochs,
        100.0 * float(pre_retrain_score["accuracy"]),
        100.0 * float(val_final["accuracy"]),
        profile.total_params,
        profile.total_macs,
    )
    return full_metrics
