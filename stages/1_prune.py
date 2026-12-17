"""Stage 1: Physical structured channel pruning via torch-pruning DepGraph.

Dependency & Tensor Shape Semantics:
    - Traces the computational graph of ``IMUNet`` on ``(1, C_in, T)`` inputs:
      ``Conv1d_i.out_channels -> BatchNorm1d_i -> Conv1d_{i+1}.in_channels``
      and ``Conv1d_last.out_channels -> AvgPool1d -> Flatten -> Linear.in_features``.
    - Filter groups are ranked by structured L1 or L2 norm:
      ``I_j = ||W_j||_p`` across output filter slice ``W_j`` of shape ``(C_in, K)``.
    - Unlike unstructured zero-masking, physical channel slicing removes filters
      from ``Conv1d``, ``BatchNorm1d``, and downstream consumer weights so tensor
      shapes, MACs (``O(C_in * C_out)``), and peak adjacent SRAM buffers shrink.
    - Input sensor channels (``C_in = 6``) and output class logits (``K = 5``)
      are explicitly protected from pruning.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch_pruning as tp

from data import build_dataloaders
from models import profile_model
from utils.artifacts import StageArtifactManager, file_sha256
from utils.reproducibility import set_deterministic_seed
from utils.training import (
    evaluate_classifier,
    load_model_from_checkpoint,
    resolve_device,
)

logger = logging.getLogger("edge_compress.stage1_prune")


def prune_model(
    model: nn.Module,
    target_ratio: float,
    method: str = "structured_l1",
    iterative_steps: int = 2,
    round_to: int = 4,
    min_channels: int = 4,
    input_shape: tuple[int, ...] = (1, 6, 128),
    protect_input_channels: bool = True,
    protect_output_logits: bool = True,
) -> nn.Module:
    """Physically prune structured channels from 1D or 2D CNNs using ``DepGraph``.

    Args:
        model: Pretrained ``IMUNet`` or ``EdgeVisionNet`` modified in-place.
        target_ratio: Fraction of prunable channels to remove in ``(0.0, 0.95)``.
        method: Channel ranking norm (``"structured_l1"`` or ``"structured_l2"``).
        iterative_steps: Number of incremental pruning steps to reach ``target_ratio``.
        round_to: Hardware channel alignment multiple (e.g., 4 for ESP-DL/Tensor Cores).
        min_channels: Minimum surviving output channels per Conv block so
            extreme ratios never collapse a layer to zero channels.
        input_shape: Static dummy input tensor shape ``(1, C_in, T)`` or ``(1, C_in, H, W)``.
        protect_input_channels: Verify input channel count remains untouched.
        protect_output_logits: Exclude ``model.classifier`` output logits from pruning.

    Returns:
        Physically narrowed model with reduced channel widths.
    """
    if protect_input_channels is not True or protect_output_logits is not True:
        raise ValueError("Pruning must preserve input channels and classifier logits")
    if not (0.0 < float(target_ratio) < 0.95):
        raise ValueError(f"target_ratio must be in (0.0, 0.95), got {target_ratio}")
    if iterative_steps < 1:
        raise ValueError(f"iterative_steps must be >= 1, got {iterative_steps}")
    if min_channels < 1:
        raise ValueError(f"min_channels must be >= 1, got {min_channels}")
    method_lower = str(method).lower()
    if method_lower not in {"structured_l1", "structured_l2"}:
        raise ValueError(
            f"Unsupported pruning method '{method}'; expected 'structured_l1' or 'structured_l2'."
        )
    if round_to is not None and int(round_to) < 1:
        raise ValueError(f"round_to must be >= 1, got {round_to}")

    orig_in_channels = int(model.blocks[0].conv.in_channels)
    orig_num_classes = int(model.classifier.out_features)
    orig_block_channels = [int(block.conv.out_channels) for block in model.blocks]

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    example_inputs = torch.randn(input_shape, dtype=torch.float32, device=device)

    norm_p = 2 if method_lower == "structured_l2" else 1
    importance = tp.importance.MagnitudeImportance(p=norm_p)

    ignored_layers: list[nn.Module] = [model.classifier]
    ratio_dict: dict[nn.Module, float] = {}
    round_unit = int(round_to) if round_to and int(round_to) > 1 else 1

    # Clamp per-layer pruning ratios so round_to never overshoots below min_channels.
    for block in model.blocks:
        c_out = int(block.conv.out_channels)
        effective_min = min(int(min_channels), c_out)
        max_prune = c_out - effective_min
        if round_unit > 1:
            max_prune = (max_prune // round_unit) * round_unit
        if max_prune <= 0:
            ignored_layers.append(block.conv)
        else:
            max_ratio = max_prune / float(c_out)
            ratio_dict[block.conv] = min(float(target_ratio), max_ratio)

    if ratio_dict:
        pruner = tp.pruner.MagnitudePruner(
            model=model,
            example_inputs=example_inputs,
            importance=importance,
            pruning_ratio=float(target_ratio),
            pruning_ratio_dict=ratio_dict,
            iterative_steps=int(iterative_steps),
            round_to=round_unit if round_unit > 1 else None,
            ignored_layers=ignored_layers,
        )

        for _ in range(int(iterative_steps)):
            pruner.step()

    if int(model.blocks[0].conv.in_channels) != orig_in_channels:
        raise RuntimeError(
            f"Input channels were modified during pruning: "
            f"{orig_in_channels} -> {model.blocks[0].conv.in_channels}"
        )
    if int(model.classifier.out_features) != orig_num_classes:
        raise RuntimeError(
            f"Output logits were modified during pruning: "
            f"{orig_num_classes} -> {model.classifier.out_features}"
        )
    for idx, (block, orig_c) in enumerate(zip(model.blocks, orig_block_channels)):
        kept_c = int(block.conv.out_channels)
        floor_c = min(int(min_channels), orig_c)
        if kept_c < floor_c or kept_c <= 0:
            raise RuntimeError(
                f"Block {idx} collapsed below min_channels={floor_c}: kept={kept_c}"
            )

    model.train(was_training)
    return model


# Backwards-compatible alias for earlier Milestone 2 callers
prune_imunet = prune_model


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *,
    validation_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1 physical structured channel pruning."""
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))
    device = resolve_device(exp_cfg.get("device", "cpu"))

    stage_cfg = cfg["stages"]["prune"]
    ckpt_name = str(stage_cfg["checkpoint_name"])
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            raise FileNotFoundError(
                f"Stage 'prune' is disabled, but checkpoint '{ckpt_name}' "
                f"does not exist in {artifact_mgr.experiment_dir}"
            )
        split = "val" if validation_only else "test"
        bundle = data_bundle or build_dataloaders(cfg)
        artifact_mgr.bind_run(cfg, bundle)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location=device)
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_verified_stage_metrics(
                metrics_name,
                stage="prune",
                checkpoint_filename=ckpt_name,
                checkpoint_payload=ckpt,
            )
        else:
            model = load_model_from_checkpoint(ckpt, device=device)
            restored = evaluate_classifier(model, bundle.loaders[split], device=device)
            profile = profile_model(model, input_shape=bundle.input_shape)
            metrics = {
                "stage": "prune",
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
            "[Stage 1] Loaded existing pruned checkpoint '%s' (channels=%s)",
            ckpt_name,
            metrics.get("arch_config", {}).get("conv_channels"),
        )
        return metrics

    set_deterministic_seed(seed=seed, deterministic=deterministic)
    score_split = "val" if validation_only else "test"
    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)

    upstream_path = artifact_mgr.resolve_previous_checkpoint("prune", cfg)
    if upstream_path is None:
        raise FileNotFoundError(
            f"No upstream checkpoint found prior to 'prune' in {artifact_mgr.experiment_dir}"
        )
    upstream_ckpt = artifact_mgr.load_checkpoint(upstream_path.name, map_location=device)
    model = load_model_from_checkpoint(upstream_ckpt, device=device)

    before_arch = model.export_architecture_config()
    before_profile = profile_model(model, input_shape=bundle.input_shape)

    target_ratio = float(stage_cfg.get("target_ratio", 0.50))
    method = str(stage_cfg.get("method", "structured_l1"))
    iterative_steps = int(stage_cfg.get("iterative_steps", 2))
    round_to = int(stage_cfg.get("round_to", 4))
    min_channels = int(stage_cfg.get("min_channels", 4))
    protect_in = bool(stage_cfg.get("protect_input_channels", True))
    protect_out = bool(stage_cfg.get("protect_output_logits", True))

    pruned_model = prune_model(
        model=model,
        target_ratio=target_ratio,
        method=method,
        iterative_steps=iterative_steps,
        round_to=round_to,
        min_channels=min_channels,
        input_shape=bundle.input_shape,
        protect_input_channels=protect_in,
        protect_output_logits=protect_out,
    )

    after_arch = pruned_model.export_architecture_config()
    after_profile = profile_model(pruned_model, input_shape=bundle.input_shape)
    val_eval = evaluate_classifier(pruned_model, bundle.val_loader, device=device)
    score = val_eval if validation_only else evaluate_classifier(pruned_model, bundle.test_loader, device=device)
    held_out = {} if validation_only else {
        "test_accuracy": float(score["accuracy"]), "test_loss": float(score["loss"])
    }

    param_reduction_pct = 100.0 * (
        1.0 - after_profile.total_params / max(before_profile.total_params, 1)
    )
    mac_reduction_pct = 100.0 * (
        1.0 - after_profile.total_macs / max(before_profile.total_macs, 1)
    )
    sram_reduction_pct = 100.0 * (
        1.0 - after_profile.peak_sram_bytes_fp32 / max(before_profile.peak_sram_bytes_fp32, 1)
    )

    ckpt_metrics = {
        "target_ratio": target_ratio,
        "val_accuracy": float(val_eval["accuracy"]),
        "val_loss": float(val_eval["loss"]),
        **held_out,
        "total_params": after_profile.total_params,
        "total_macs": after_profile.total_macs,
        "peak_sram_kb_fp32": after_profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": after_profile.peak_sram_kb_int8,
    }

    upstream_extra = upstream_ckpt.get("extra", {})
    bundle_std = getattr(bundle, "standardizer", None)
    standardizer_meta = (
        upstream_extra["standardizer"]
        if "standardizer" in upstream_extra
        else (bundle_std.to_dict() if bundle_std is not None else None)
    )

    ckpt_path = artifact_mgr.save_checkpoint(
        filename=ckpt_name,
        model_state_dict={k: v.cpu() for k, v in pruned_model.state_dict().items()},
        model_config=after_arch,
        stage="prune",
        metrics=ckpt_metrics,
        seed=seed,
        extra={
            "source_checkpoint": str(upstream_path),
            "before_arch_config": before_arch,
            "standardizer": standardizer_meta,
            "pruning_config": {
                "method": method,
                "target_ratio": target_ratio,
                "iterative_steps": iterative_steps,
                "round_to": round_to,
                "min_channels": min_channels,
            },
        },
    )
    disk_size_kb = ckpt_path.stat().st_size / 1024.0

    full_metrics: dict[str, Any] = {
        "stage": "prune",
        "method": method,
        "target_ratio": target_ratio,
        "iterative_steps": iterative_steps,
        "round_to": round_to,
        "min_channels": min_channels,
        "before_channels": before_arch["conv_channels"],
        "after_channels": after_arch["conv_channels"],
        "arch_config": after_arch,
        "before_params": before_profile.total_params,
        "total_params": after_profile.total_params,
        "param_reduction_pct": param_reduction_pct,
        "before_macs": before_profile.total_macs,
        "total_macs": after_profile.total_macs,
        "mac_reduction_pct": mac_reduction_pct,
        "before_peak_sram_kb_fp32": before_profile.peak_sram_kb_fp32,
        "peak_sram_kb_fp32": after_profile.peak_sram_kb_fp32,
        "peak_sram_kb_int8": after_profile.peak_sram_kb_int8,
        "sram_reduction_pct": sram_reduction_pct,
        "weight_kb_fp32": after_profile.weight_kb_fp32,
        "weight_kb_int8_est": after_profile.weight_kb_int8_est,
        "val_accuracy": float(val_eval["accuracy"]),
        "val_loss": float(val_eval["loss"]),
        **held_out,
        "disk_size_kb": disk_size_kb,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "provenance": artifact_mgr.last_saved_provenance,
        "checkpoint_path": str(ckpt_path),
    }
    artifact_mgr.save_metrics(metrics_name, full_metrics)

    logger.info(
        "[Stage 1] Pruned %s -> %s (ratio=%.2f) | params=%d (-%.1f%%) | MACs=%d (-%.1f%%) | SRAM=%.2f KB (-%.1f%%) | %s_acc=%.2f%%",
        before_arch["conv_channels"],
        after_arch["conv_channels"],
        target_ratio,
        after_profile.total_params,
        param_reduction_pct,
        after_profile.total_macs,
        mac_reduction_pct,
        after_profile.peak_sram_kb_fp32,
        sram_reduction_pct,
        score_split,
        100.0 * float(score["accuracy"]),
    )
    return full_metrics
