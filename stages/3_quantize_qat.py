"""Stage 3: BatchNorm folding, PTQ calibration, and INT8 QAT (stub).

Expected Contract:
    - Loads recovered model from Stage 2 (or nearest upstream enabled checkpoint).
    - Folds ``Conv1d + BatchNorm1d`` layers in eval mode prior to quantization.
    - Performs Post-Training Quantization (PTQ) calibration on the ``calibration`` split
      supporting ``minmax`` and ``histogram``/``percentile`` observers to prevent transient
      IMU spikes from inflating affine scale ``S = (r_max - r_min) / (q_max - q_min)``.
    - Runs INT8 Quantization-Aware Training (QAT) with ``torch.ao.quantization``
      (freezing observers and BN stats on configurable schedules) and converts to INT8.
    - MCU memory assumption: INT8 activations cut peak SRAM arena by ~4x vs FP32, and
      INT8 weights + INT32 folded biases shrink Flash footprint by ~3.8x-4x.
    - Outputs saved to ``artifacts/<experiment_name>/``:
      * ``quantized_int8_model.pth`` and ``quantize_metrics.json``
"""

from __future__ import annotations

from typing import Any

from utils.artifacts import StageArtifactManager


def run(cfg: dict[str, Any], artifact_mgr: StageArtifactManager) -> dict[str, Any]:
    """Execute Stage 3 BN folding, PTQ calibration, and INT8 QAT.

    Args:
        cfg: Validated pipeline configuration dictionary.
        artifact_mgr: Artifact manager bound to ``artifacts/<experiment_name>/``.

    Returns:
        Dictionary comparing PTQ observer scales/accuracy and final INT8 QAT metrics.
    """
    raise NotImplementedError(
        "Stage 3 (quantize_qat) is scaffolded in Milestone 1 and will be implemented "
        "in feat/stage3-ptq-qat."
    )
