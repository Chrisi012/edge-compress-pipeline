"""Modular Stage 4 exporters for ONNX, INT8 TFLite FlatBuffer, C++17 firmware, and integrity."""

from stages.export.firmware_c import (
    _escape_cpp_str,
    _format_cpp_float,
    generate_c_byte_array,
    generate_sensor_params_header,
    generate_test_sample_header,
)
from stages.export.integrity import (
    ParityThresholds,
    cleanup_unselected_exports,
    expected_export_filenames,
    has_any_export_artifacts_on_disk,
    resolve_parity_thresholds,
    verify_export_artifacts,
)
from stages.export.onnx_export import (
    FoldedFP32VisionNet,
    FoldedQDQIMUNet,
    FoldedQDQVisionNet,
    _check_signed_qdq,
    _FoldedQDQBlock,
    _FoldedQDQBlock2d,
    _make_frozen_fake_quant,
    _signed_activation,
    export_onnx_qdq,
    export_vision_fp_onnx,
    export_vision_qdq_onnx,
)
from stages.export.tflite_flatbuffer import (
    build_tflite_v3_int8_flatbuffer,
    verify_tflite_flatbuffer_structure,
    verify_tflite_int8_parity,
)

__all__ = [
    "FoldedFP32VisionNet",
    "FoldedQDQIMUNet",
    "FoldedQDQVisionNet",
    "ParityThresholds",
    "_FoldedQDQBlock",
    "_FoldedQDQBlock2d",
    "_check_signed_qdq",
    "_escape_cpp_str",
    "_format_cpp_float",
    "_make_frozen_fake_quant",
    "_signed_activation",
    "build_tflite_v3_int8_flatbuffer",
    "cleanup_unselected_exports",
    "expected_export_filenames",
    "export_onnx_qdq",
    "export_vision_fp_onnx",
    "export_vision_qdq_onnx",
    "generate_c_byte_array",
    "generate_sensor_params_header",
    "generate_test_sample_header",
    "has_any_export_artifacts_on_disk",
    "resolve_parity_thresholds",
    "verify_export_artifacts",
    "verify_tflite_flatbuffer_structure",
    "verify_tflite_int8_parity",
]
