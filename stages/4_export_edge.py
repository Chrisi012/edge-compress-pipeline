"""Stage 4: Edge export to ONNX, INT8 TFLite, and ESP32 C byte arrays (stub).

Expected Contract:
    - Loads the quantized INT8 model checkpoint from Stage 3 (or upstream stage).
    - Exports static-shape ``(1, C, T)`` ONNX graph with verified ``onnx.checker``
      and ``onnxruntime`` numerical parity.
    - Converts to full-integer INT8 ``.tflite`` flatbuffer using the calibration split
      for representative dataset quantization ranges.
    - Generates C byte-array source/header files (``model_data.cc``, ``model_data.h``)
      aligned for ESP32 Flash placement and TensorFlow Lite for Microcontrollers (TFLM).
    - Outputs saved to ``artifacts/<experiment_name>/``:
      * ``model.onnx``, ``model_int8.tflite``, ``model_data.h``, ``model_data.cc``,
        and ``export_metrics.json``
"""

from __future__ import annotations

from typing import Any

from utils.artifacts import StageArtifactManager


def run(cfg: dict[str, Any], artifact_mgr: StageArtifactManager) -> dict[str, Any]:
    """Execute Stage 4 ONNX, INT8 TFLite, and ESP32 C array export.

    Args:
        cfg: Validated pipeline configuration dictionary.
        artifact_mgr: Artifact manager bound to ``artifacts/<experiment_name>/``.

    Returns:
        Dictionary of exported artifact file paths and disk sizes in KB.
    """
    raise NotImplementedError(
        "Stage 4 (export_edge) is scaffolded in Milestone 1 and will be implemented "
        "in feat/stage4-export-benchmark."
    )
