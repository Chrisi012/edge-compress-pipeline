"""Stage 0: Deterministic FP32 baseline training for TFLM-compatible IMUNet.

Tensor Shapes & Objective:
    - Input batch ``x``: ``(B, C, T)`` float32 (default ``(B, 6, 128)``).
    - Logits ``z``: ``(B, K)`` float32 (default ``(B, 5)``).
    - Objective: multi-class Cross-Entropy loss
      ``L_CE(y, z) = -(1 / B) * sum_{i=1}^B log(softmax(z_i)[y_i])``.

Optimization & Checkpointing:
    - Uses ``AdamW`` with weight decay and ``CosineAnnealingLR`` over ``epochs``.
    - Tracks highest validation top-1 accuracy (tie-breaking on lower validation
      loss) and saves best model weights + ``arch_config`` to
      ``artifacts/<experiment_name>/base_fp32.pth`` and metrics to
      ``base_metrics.json``.
    - If ``stages.train_base.enabled`` is ``false`` and ``base_fp32.pth`` exists,
      training is skipped and the persisted checkpoint/metrics are loaded.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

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

logger = logging.getLogger("edge_compress.stage0_train_base")


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *,
    validation_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 0 deterministic FP32 baseline training.

    Args:
        cfg: Validated pipeline configuration dictionary.
        artifact_mgr: Artifact manager bound to ``artifacts/<experiment_name>/``.
        data_bundle: Optional prebuilt data bundle (reused across stages to
            avoid regenerating identical synthetic splits).

    Returns:
        Dictionary of validation/test metrics, model footprint, and artifact paths.
    """
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))
    device = resolve_device(exp_cfg.get("device", "cpu"))

    stage_cfg = cfg["stages"]["train_base"]
    ckpt_name = str(stage_cfg["checkpoint_name"])
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            raise FileNotFoundError(
                f"Stage 'train_base' is disabled, but checkpoint '{ckpt_name}' "
                f"does not exist in {artifact_mgr.experiment_dir}"
            )
        split = "val" if validation_only else "test"
        bundle = data_bundle or build_dataloaders(cfg)
        artifact_mgr.bind_run(cfg, bundle)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location=device)
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_verified_stage_metrics(
                metrics_name,
                stage="train_base",
                checkpoint_filename=ckpt_name,
                checkpoint_payload=ckpt,
            )
        else:
            model = load_model_from_checkpoint(ckpt, device=device)
            restored = evaluate_classifier(model, bundle.loaders[split], device=device)
            profile = profile_model(model, input_shape=bundle.input_shape)
            metrics = {
                "stage": "train_base",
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
            "[Stage 0] Loaded existing baseline checkpoint '%s' (test_acc=%.2f%%)",
            ckpt_name,
            100.0 * float(metrics.get("test_accuracy", ckpt.get("metrics", {}).get("test_accuracy", 0.0))),
        )
        return metrics

    set_deterministic_seed(seed=seed, deterministic=deterministic)
    score_split = "val" if validation_only else "test"
    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)
    model = build_model(cfg).to(device)

    epochs = int(stage_cfg.get("epochs", 30))
    lr = float(stage_cfg.get("lr", 1.5e-3))
    weight_decay = float(stage_cfg.get("weight_decay", 1e-4))

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    history: list[dict[str, float | int]] = []

    reset_training_rng(bundle.train_loader, seed)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x_batch, y_batch in bundle.train_loader:
            x_dev = x_batch.to(device)
            y_dev = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_dev)  # (B, K)
            loss = F.cross_entropy(logits, y_dev)
            loss.backward()
            optimizer.step()

            bsz = int(y_dev.shape[0])
            running_loss += float(loss.item()) * bsz
            running_correct += int((logits.argmax(dim=1) == y_dev).sum().item())
            running_total += bsz

        scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_eval = evaluate_classifier(model, bundle.val_loader, device=device)
        val_acc = float(val_eval["accuracy"])
        val_loss = float(val_eval["loss"])

        history.append(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )

        # Select checkpoint by highest validation accuracy, breaking ties via lower val loss.
        is_better = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state_dict)
    val_final = evaluate_classifier(model, bundle.val_loader, device=device)
    score = val_final if validation_only else evaluate_classifier(model, bundle.test_loader, device=device)
    held_out = {} if validation_only else {
        "test_accuracy": float(score["accuracy"]), "test_loss": float(score["loss"])
    }
    profile = profile_model(model, input_shape=bundle.input_shape)
    arch_config = model.export_architecture_config()

    ckpt_metrics = {
        "best_epoch": best_epoch,
        "best_val_accuracy": float(val_final["accuracy"]),
        "best_val_loss": float(val_final["loss"]),
        **held_out,
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
    }

    ckpt_path = artifact_mgr.save_checkpoint(
        filename=ckpt_name,
        model_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
        model_config=arch_config,
        stage="train_base",
        metrics=ckpt_metrics,
        seed=seed,
        extra={
            "best_epoch": best_epoch,
            "history": history,
            "standardizer": (
                bundle.standardizer.to_dict() if bundle.standardizer is not None else None
            ),
        },
    )
    disk_size_kb = ckpt_path.stat().st_size / 1024.0

    full_metrics: dict[str, Any] = {
        "stage": "train_base",
        "arch_config": arch_config,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": float(val_final["accuracy"]),
        "best_val_loss": float(val_final["loss"]),
        **held_out,
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "weight_kb_fp32": profile.weight_kb_fp32,
        "weight_kb_int8_est": profile.weight_kb_int8_est,
        "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
        "peak_sram_layer": profile.peak_sram_layer,
        "disk_size_kb": disk_size_kb,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "provenance": artifact_mgr.last_saved_provenance,
        "checkpoint_path": str(ckpt_path),
    }
    artifact_mgr.save_metrics(metrics_name, full_metrics)

    logger.info(
        "[Stage 0] Base FP32 complete | best_epoch=%d/%d | val_acc=%.2f%% | %s_acc=%.2f%% | params=%d | MACs=%d | SRAM=%.2f KB",
        best_epoch,
        epochs,
        100.0 * full_metrics["best_val_accuracy"],
        score_split,
        100.0 * float(score["accuracy"]),
        profile.total_params,
        profile.total_macs,
        profile.peak_sram_kb_fp32,
    )
    return full_metrics
