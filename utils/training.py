"""Shared device resolution, classifier evaluation, and checkpoint loading helpers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import build_model
from utils.artifacts import validate_checkpoint_contract


def resolve_device(device_name: str = "cpu") -> torch.device:
    """Resolve PyTorch execution device with safe CPU fallback when CUDA is absent.

    Args:
        device_name: Desired device string (e.g., ``"cpu"`` or ``"cuda"``).

    Returns:
        Resolved ``torch.device`` instance.
    """
    requested = str(device_name or "cpu").lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device | str = "cpu",
) -> dict[str, float | int]:
    """Evaluate a classification model on ``(B, C, T)`` or ``(B, C, H, W)`` batches.

    Computes average multi-class cross-entropy loss:
        ``L_CE = -(1 / N) * sum_i log(softmax(z_i)[y_i])``
    and top-1 classification accuracy in ``[0.0, 1.0]``.

    Args:
        model: Classification network accepting 3D or 4D input tensors.
        loader: DataLoader yielding ``(x, y)`` pairs.
        device: Device to run evaluation on (INT8 quantized models must use CPU).

    Returns:
        Dictionary with ``loss``, ``accuracy``, ``correct``, and ``total``.
    """
    target_device = torch.device(device) if isinstance(device, str) else device
    was_training = model.training
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    try:
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_dev = x_batch.to(target_device)
                y_dev = y_batch.to(target_device)
                logits = model(x_dev)  # (B, num_classes)
                loss = F.cross_entropy(logits, y_dev, reduction="sum")
                preds = logits.argmax(dim=1)
                total_loss += float(loss.item())
                total_correct += int((preds == y_dev).sum().item())
                total_samples += int(y_dev.shape[0])
    finally:
        model.train(was_training)

    if total_samples == 0:
        raise ValueError("Cannot evaluate classifier on an empty DataLoader")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "correct": total_correct,
        "total": total_samples,
    }


def load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Reconstruct a model from checkpoint ``arch_config`` and load weights.

    Supports both 1D ``IMUNet`` and 2D ``EdgeVisionNet`` using saved
    ``arch_config`` after verifying ``schema_version`` and channel geometry.
    """
    arch_config = validate_checkpoint_contract(checkpoint)
    target_device = torch.device(device) if isinstance(device, str) else device
    model = build_model(arch_config)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible checkpoint model_state_dict: {exc}") from exc
    return model.to(target_device)


# Backwards-compatible alias for earlier Milestone 2 callers
load_imunet_from_checkpoint = load_model_from_checkpoint
