"""Atomic C++17 firmware header/source export for TFLM/ESP-DL deployments."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from utils.artifacts import atomic_write_text, validate_artifact_filename

_C_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _format_cpp_float(value: float) -> str:
    """Format a Python float as a valid C++17 ``float`` literal (never ``0f``)."""
    val = float(value)
    if not math.isfinite(val) or abs(val) < 1e-30:
        val = 0.0
    text = f"{val:.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _escape_cpp_str(text: str) -> str:
    """Escape backslashes and double quotes for C++ string literals."""
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def generate_c_byte_array(
    tflite_bytes: bytes,
    header_path: Path,
    source_path: Path,
    array_name: str = "model_data",
) -> dict[str, Any]:
    """Atomically generate TFLM/ESP-DL C header and 16-byte aligned source array."""
    if not tflite_bytes:
        raise ValueError("Cannot generate C byte array from empty FlatBuffer payload.")
    validate_artifact_filename(header_path.name, field_name="c_header_name")
    validate_artifact_filename(source_path.name, field_name="c_source_name")
    raw_name = str(array_name)
    safe_symbol = re.sub(r"[^0-9A-Za-z_]", "_", raw_name)
    if not _C_IDENTIFIER_RE.match(safe_symbol):
        raise ValueError(f"Invalid C array symbol name: {array_name!r}")

    guard = re.sub(r"[^0-9A-Za-z_]", "_", header_path.name.upper()) + "_"
    len_symbol = f"{safe_symbol}_len"
    size_macro = f"{safe_symbol.upper()}_SIZE_BYTES"
    align_macro = f"{safe_symbol.upper()}_ALIGNMENT"
    byte_len = len(tflite_bytes)

    header_content = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n\n"
        f"#include <stddef.h>\n\n"
        f"#define {size_macro} {byte_len}U\n"
        f"#define {align_macro} 16U\n\n"
        f"// Stored in flash with alignas(16) inside {source_path.name} for TFLM/ESP-DL.\n"
        f"extern const unsigned char {safe_symbol}[];\n"
        f"extern const unsigned int {len_symbol};\n\n"
        f"#endif  // {guard}\n"
    )
    atomic_write_text(header_path, header_content, encoding="utf-8")

    hex_entries = [f"0x{byte:02x}" for byte in tflite_bytes]
    lines = [
        "  " + ", ".join(hex_entries[i : i + 12])
        for i in range(0, len(hex_entries), 12)
    ]
    array_body = ",\n".join(lines)

    source_content = (
        f'#include "{header_path.name}"\n\n'
        f"alignas({align_macro}) const unsigned char {safe_symbol}[] = {{\n"
        f"{array_body}\n"
        f"}};\n"
        f"const unsigned int {len_symbol} = {size_macro};\n"
        f'static_assert(sizeof({safe_symbol}) == {size_macro}, '
        f'"TFLite byte array size mismatch");\n'
    )
    atomic_write_text(source_path, source_content, encoding="utf-8")

    return {
        "c_header_path": str(header_path),
        "c_source_path": str(source_path),
        "c_array_name": safe_symbol,
        "c_length_symbol": len_symbol,
        "c_size_macro": size_macro,
        "c_array_bytes": byte_len,
    }


def generate_sensor_params_header(
    header_path: Path,
    arch_config: dict[str, Any],
    standardizer: dict[str, Any] | None = None,
    class_names: Sequence[str] | None = None,
    channel_names: Sequence[str] | None = None,
    dataset_type: str = "synthetic_imu",
    sample_rate_hz: float = 100.0,
    sensor_axes: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Atomically generate C++17 ``sensor_params.h`` with train z-score stats & orientation."""
    validate_artifact_filename(header_path.name, field_name="sensor_params_header")
    in_channels = int(arch_config["in_channels"])
    window_length = int(arch_config["window_length"])
    num_classes = int(arch_config["num_classes"])

    body_motion = dataset_type == "uci_har"
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or (body_motion and sample_rate_hz != 50):
        raise ValueError("Invalid sample rate (UCI-HAR requires 50 Hz)")
    if sorted(abs(a) for a in sensor_axes) != [1, 2, 3] or not all(type(a) is int for a in sensor_axes):
        raise ValueError("sensor_axes must be a signed permutation of 1, 2, 3")
    rotation = np.eye(3)[np.abs(sensor_axes) - 1] * np.sign(sensor_axes)[:, None]
    if np.linalg.det(rotation) < 0:
        raise ValueError("sensor_axes must define a right-handed rotation")
    gravity_alpha = -math.expm1(-2 * math.pi * 0.3 / sample_rate_hz) if body_motion else 0.0
    axes_cpp = ", ".join(map(str, sensor_axes))

    has_standardizer = (
        isinstance(standardizer, dict)
        and isinstance(standardizer.get("mean"), (list, tuple))
        and isinstance(standardizer.get("std"), (list, tuple))
        and len(standardizer["mean"]) == in_channels
        and len(standardizer["std"]) == in_channels
    )
    if has_standardizer:
        means = [float(v) for v in standardizer["mean"]]
        stds = [max(float(v), 1e-6) for v in standardizer["std"]]
        if not all(math.isfinite(v) for v in means + stds):
            raise ValueError("Channel standardizer contains non-finite mean/std values.")
    else:
        means = [0.0] * in_channels
        stds = [1.0] * in_channels

    if channel_names is not None and len(channel_names) == in_channels:
        ch_labels = [str(c) for c in channel_names]
    elif in_channels == 6:
        ch_labels = ["ax", "ay", "az", "gx", "gy", "gz"]
    else:
        ch_labels = [f"ch_{idx}" for idx in range(in_channels)]

    if class_names is not None and len(class_names) == num_classes:
        cls_labels = [str(c) for c in class_names]
    else:
        cls_labels = [f"class_{idx}" for idx in range(num_classes)]

    guard = re.sub(r"[^0-9A-Za-z_]", "_", header_path.name.upper()) + "_"
    mean_literals = ", ".join(_format_cpp_float(v) for v in means)
    std_literals = ", ".join(_format_cpp_float(v) for v in stds)
    ch_literals = ", ".join(f'"{_escape_cpp_str(c)}"' for c in ch_labels)
    cls_literals = ", ".join(f'"{_escape_cpp_str(c)}"' for c in cls_labels)

    content = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n\n"
        "#include <algorithm>\n"
        "#include <cmath>\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        "// Auto-generated by edge-compress-pipeline Stage 4 (ESP32 TFLM export).\n"
        f"inline constexpr bool kBodyMotion = {str(body_motion).lower()};\n"
        f"inline constexpr float kGravityAlpha = {_format_cpp_float(gravity_alpha)};\n"
        f"inline constexpr float kSampleRateHz = {_format_cpp_float(sample_rate_hz)};\n"
        f"inline constexpr int kSensorAxes[3] = {{{axes_cpp}}};\n"
        f"inline constexpr int kInputBatch = 1;\n"
        f"inline constexpr int kInputChannels = {in_channels};\n"
        f"inline constexpr int kWindowLength = {window_length};\n"
        f"inline constexpr int kInputShape[3] = {{1, kInputChannels, kWindowLength}};\n"
        f"inline constexpr int kTflmInputShape[4] = {{1, 1, kWindowLength, kInputChannels}};\n"
        f"inline constexpr int kNumClasses = {num_classes};\n"
        f"inline constexpr bool kHasChannelStandardizer = "
        f"{'true' if has_standardizer else 'false'};\n\n"
        "// Per-channel train-split z-score statistics (identity when unstandardized).\n"
        f"inline constexpr float kChannelMean[kInputChannels] = {{{mean_literals}}};\n"
        f"inline constexpr float kChannelStd[kInputChannels] = {{{std_literals}}};\n"
        f"inline constexpr const char* kChannelNames[kInputChannels] = {{{ch_literals}}};\n"
        f"inline constexpr const char* kClassNames[kNumClasses] = {{{cls_literals}}};\n\n"
        'static_assert(kInputChannels > 0 && kWindowLength > 0 && kNumClasses > 0,\n'
        '              "Invalid IMU tensor dimensions");\n\n'
        "inline float NormalizeSensorChannel(float raw_value, int channel) noexcept {\n"
        "  if (channel < 0 || channel >= kInputChannels) {\n"
        "    return raw_value;\n"
        "  }\n"
        "  return (raw_value - kChannelMean[channel]) / kChannelStd[channel];\n"
        "}\n\n"
        "inline int8_t QuantizeNormalizedToInt8(float normalized_value,\n"
        "                                       float scale,\n"
        "                                       int32_t zero_point) noexcept {\n"
        "  if (scale <= 0.0f) {\n"
        "    return static_cast<int8_t>(std::clamp<int32_t>(zero_point, -128, 127));\n"
        "  }\n"
        "  const float q = std::nearbyint(normalized_value / scale) + zero_point;\n"
        "  return static_cast<int8_t>(std::clamp(q, -128.0f, 127.0f));\n"
        "}\n\n"
        f"#endif  // {guard}\n"
    )
    atomic_write_text(header_path, content, encoding="utf-8")

    return {
        "sensor_params_header_path": str(header_path),
        "has_channel_standardizer": has_standardizer,
        "sensor_axes": list(sensor_axes),
        "sample_rate_hz": sample_rate_hz,
        "acceleration": "body_g" if body_motion else "total_g",
        "gyroscope": "rad/s" if body_motion else "deg/s",
        "gravity_alpha": gravity_alpha,
        "input_shape": [1, in_channels, window_length],
        "tflm_input_shape": [1, 1, window_length, in_channels],
        "num_classes": num_classes,
        "mean": means,
        "std": stds,
    }


def generate_test_sample_header(
    header_path: Path,
    window_normalized: np.ndarray,
    ground_truth_class: int,
    sample_index: int,
    tflite_bytes: bytes,
    int8_model: nn.Module,
    quant_params: dict[str, Any],
    additional_windows: Sequence[tuple[np.ndarray, int, int]] = (),
) -> dict[str, Any]:
    """Atomically generate C++17 ``test_sample.h`` with golden IMU window & expected INT8 logits."""
    validate_artifact_filename(header_path.name, field_name="test_sample_header")
    window_ct = np.asarray(window_normalized, dtype=np.float32)
    if window_ct.ndim != 2:
        raise ValueError(f"Expected 2D IMU window (C, T), got shape {window_ct.shape}")
    if not np.isfinite(window_ct).all():
        raise ValueError("Golden firmware test window contains non-finite values.")
    in_c, win_len = int(window_ct.shape[0]), int(window_ct.shape[1])
    window_tc = np.ascontiguousarray(window_ct.T, dtype=np.float32)  # (T, C)

    in_scale = max(float(quant_params["input_scale"]), 1e-12)
    in_zp = int(quant_params["input_zero_point"]) - 128
    cls_meta = quant_params["classifier"]
    out_scale = max(float(cls_meta["output_scale"]), 1e-12)
    out_zp = int(cls_meta["output_zero_point"]) - 128

    if importlib.util.find_spec("ai_edge_litert") is not None:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]

        interp = Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]

        det_in_s, det_in_zp = in_det.get("quantization", (0.0, 0))
        if det_in_s == 0.0 and "quantization_parameters" in in_det:
            scales = in_det["quantization_parameters"].get("scales", [])
            zps = in_det["quantization_parameters"].get("zero_points", [])
            if len(scales) > 0:
                det_in_s = float(scales[0])
            if len(zps) > 0:
                det_in_zp = int(zps[0])
        if det_in_s > 0.0:
            in_scale = float(det_in_s)
            in_zp = int(det_in_zp)

        det_out_s, det_out_zp = out_det.get("quantization", (0.0, 0))
        if det_out_s == 0.0 and "quantization_parameters" in out_det:
            scales = out_det["quantization_parameters"].get("scales", [])
            zps = out_det["quantization_parameters"].get("zero_points", [])
            if len(scales) > 0:
                det_out_s = float(scales[0])
            if len(zps) > 0:
                det_out_zp = int(zps[0])
        if det_out_s > 0.0:
            out_scale = float(det_out_s)
            out_zp = int(det_out_zp)

        xq_tc = np.clip(np.round(window_tc / in_scale) + in_zp, -128, 127).astype(np.int8)
        xq_nhwc = np.ascontiguousarray(xq_tc.reshape(1, 1, win_len, in_c), dtype=np.int8)
        interp.set_tensor(in_det["index"], xq_nhwc)
        interp.invoke()
        expected_logits_int8 = (
            interp.get_tensor(out_det["index"]).astype(np.int8).reshape(-1)
        )
        expected_logits_fp32 = (
            expected_logits_int8.astype(np.float32) - float(out_zp)
        ) * float(out_scale)
        parity_backend = "ai_edge_litert"
    else:
        xq_tc = np.clip(np.round(window_tc / in_scale) + in_zp, -128, 127).astype(np.int8)
        int8_model.eval()
        with torch.no_grad():
            logits_fp32 = int8_model(torch.from_numpy(window_ct).unsqueeze(0)).cpu().numpy()[0]
        expected_logits_fp32 = logits_fp32.astype(np.float32)
        expected_logits_int8 = np.clip(
            np.round(expected_logits_fp32 / out_scale) + out_zp, -128, 127
        ).astype(np.int8)
        parity_backend = "pytorch_int8_fallback"

    if not np.isfinite(expected_logits_fp32).all():
        raise ValueError("Golden firmware test logits contain non-finite values.")

    expected_class = int(np.argmax(expected_logits_int8))
    vectors = [(sample_index, ground_truth_class, xq_tc, expected_logits_int8)]
    for window, label, index in additional_windows:
        if window.shape != window_ct.shape or not np.isfinite(window).all():
            raise ValueError("Invalid additional golden window")
        codes = np.clip(np.rint(window.T / in_scale) + in_zp, -128, 127).astype(np.int8)
        if parity_backend == "ai_edge_litert":
            interp.set_tensor(in_det["index"], np.ascontiguousarray(codes[None, None]))
            interp.invoke()
            logits = interp.get_tensor(out_det["index"]).reshape(-1).copy()
        else:
            with torch.no_grad():
                scores = int8_model(torch.from_numpy(window)[None]).cpu().numpy()[0]
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite additional golden logits")
            logits = np.clip(np.rint(scores / out_scale) + out_zp, -128, 127).astype(np.int8)
        vectors.append((index, label, codes, logits))

    flat_float = [float(v) for v in window_tc.reshape(-1).tolist()]
    flat_int8 = [int(v) for v in xq_tc.reshape(-1).tolist()]
    logits_int8_list = [int(v) for v in expected_logits_int8.tolist()]
    logits_fp32_list = [float(v) for v in expected_logits_fp32.tolist()]

    def _format_wrapped(items: list[str], per_line: int = 12) -> str:
        return ",\n".join(
            "  " + ", ".join(items[i : i + per_line]) for i in range(0, len(items), per_line)
        )

    guard = re.sub(r"[^0-9A-Za-z_]", "_", header_path.name.upper()) + "_"
    float_body = _format_wrapped([_format_cpp_float(v) for v in flat_float], per_line=8)
    int8_body = _format_wrapped([str(v) for v in flat_int8], per_line=16)
    vector_body = ""
    for index, label, codes, logits in vectors:
        inputs = _format_wrapped([str(int(v)) for v in codes.flat], per_line=16)
        outputs = ", ".join(str(int(v)) for v in logits)
        vector_body += f"  {{{index}, {label}, {int(logits.argmax())}, {{\n{inputs}\n  }}, {{{outputs}}}}},\n"
    digest = hashlib.sha256(tflite_bytes).hexdigest()
    logits_i8_str = ", ".join(str(v) for v in logits_int8_list)
    logits_f32_str = ", ".join(_format_cpp_float(v) for v in logits_fp32_list)

    content = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        '#include "sensor_params.h"\n\n'
        f'inline constexpr char kModelSHA256[] = "{digest}";\n'
        "struct GoldenVector { int index, truth, predicted; int8_t input[kWindowLength * kInputChannels]; int8_t logits[kNumClasses]; };\n"
        f"inline constexpr int kGoldenCount = {len(vectors)};\n"
        f"inline constexpr GoldenVector kGoldenVectors[kGoldenCount] = {{\n{vector_body}}};\n"
        f"inline constexpr bool kGoldenFromLiteRT = {str(parity_backend == 'ai_edge_litert').lower()};\n"
        f"inline constexpr int kTestSampleIndex = {int(sample_index)};\n"
        f"inline constexpr int kTestSampleGroundTruthClass = {int(ground_truth_class)};\n"
        f"inline constexpr int kTestSampleExpectedClass = {expected_class};\n\n"
        f"inline constexpr float kTestSampleInputScale = {_format_cpp_float(in_scale)};\n"
        f"inline constexpr int32_t kTestSampleInputZeroPoint = {int(in_zp)};\n"
        f"inline constexpr float kTestSampleOutputScale = {_format_cpp_float(out_scale)};\n"
        f"inline constexpr int32_t kTestSampleOutputZeroPoint = {int(out_zp)};\n\n"
        f"inline constexpr int8_t kTestSampleExpectedLogitsInt8[kNumClasses] = {{{logits_i8_str}}};\n"
        f"inline constexpr float kTestSampleExpectedLogitsFp32[kNumClasses] = {{{logits_f32_str}}};\n\n"
        "// Normalized test window in row-major [kWindowLength, kInputChannels] order.\n"
        "inline constexpr float kTestSampleWindowFloat[kWindowLength * kInputChannels] = {\n"
        f"{float_body}\n"
        "};\n\n"
        "// Pre-quantized NHWC [1, 1, kWindowLength, kInputChannels] tensor matching TFLM input.\n"
        "inline constexpr int8_t kTestSampleInputInt8[kWindowLength * kInputChannels] = {\n"
        f"{int8_body}\n"
        "};\n\n"
        "static_assert(\n"
        "    sizeof(kTestSampleInputInt8) ==\n"
        "        static_cast<size_t>(kWindowLength) * static_cast<size_t>(kInputChannels),\n"
        '    "Test sample INT8 buffer size mismatch");\n\n'
        f"#endif  // {guard}\n"
    )
    atomic_write_text(header_path, content, encoding="utf-8")

    return {
        "test_sample_header_path": str(header_path),
        "sample_index": int(sample_index),
        "ground_truth_class": int(ground_truth_class),
        "expected_class": expected_class,
        "expected_logits_int8": logits_int8_list,
        "expected_logits_fp32": logits_fp32_list,
        "input_scale": in_scale,
        "input_zero_point": int(in_zp),
        "output_scale": out_scale,
        "output_zero_point": int(out_zp),
        "parity_backend": parity_backend,
        "golden_indices": [int(v[0]) for v in vectors],
        "model_sha256": digest,
    }
