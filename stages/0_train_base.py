"""Stage 0: Baseline FP32 model training (stub for upcoming milestone).

Expected Contract:
    - Input tensors: ``(B, C, T)`` float32 IMU windows (e.g., ``(B, 6, 128)``)
      and ``(B,)`` int64 class targets.
    - Objective: Standard multi-class cross-entropy loss:
      ``L_CE = -sum_k y_k log softmax(z_k)``.
    - Outputs saved to ``artifacts/<experiment_name>/``:
      * ``base_model.pth`` (weights, architecture metadata, seed, val/test accuracy)
      * ``base_metrics.json`` (accuracy, loss, params, MACs, peak SRAM estimates)
"""

from __future__ import annotations

from typing import Any

from utils.artifacts import StageArtifactManager


def run(cfg: dict[str, Any], artifact_mgr: StageArtifactManager) -> dict[str, Any]:
    """Execute Stage 0 baseline FP32 training.

    Args:
        cfg: Validated pipeline configuration dictionary.
        artifact_mgr: Artifact manager bound to ``artifacts/<experiment_name>/``.

    Returns:
        Dictionary of stage metrics and artifact paths.
    """
    raise NotImplementedError(
        "Stage 0 (train_base) is scaffolded in Milestone 1 and will be implemented next."
    )
