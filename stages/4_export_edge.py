"""Stage 4: Edge export to QDQ/FP32/FP16 ONNX, INT8 TFLite FlatBuffer, and C arrays.

Export Targets:
    1. **MCU / ESP32 (`imu_1d_cnn`)**:
       - Static ``(1, C_in, T)`` QDQ ONNX (`model.onnx`), checked via ``onnx.checker``
         and verified with ``onnxruntime``.
       - INT8 TFLite FlatBuffer (`model_int8.tflite`) via external tools or our
         deterministic TFLite v3 (`TFL3`) FlatBuffer builder.
       - ESP32 / TFLM C byte-array (`model_data.cc`, `model_data.h`).
    2. **Edge GPU / SBC (`edge_vision_2d_cnn`)**:
       - Static ``(1, C_in, H, W)`` BN-folded FP32 ONNX (`model_fp32.onnx`)
         and FP16 ONNX (`model_fp16.onnx`) for TensorRT / ONNX Runtime FP16.
       - Static ``(1, C_in, H, W)`` BN-folded QDQ INT8 ONNX (`model_int8_qdq.onnx`)
         with zero ``BatchNormalization`` nodes, verified with ``onnx.checker`` and ORT.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import re
import warnings
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver

from models.imu_net import compute_conv1d_output_length
from utils.artifacts import StageArtifactManager
from utils.training import load_model_from_checkpoint

_stage3 = importlib.import_module("stages.3_quantize_qat")
extract_folded_fp32_state_dict = _stage3.extract_folded_fp32_state_dict
extract_quant_params = _stage3.extract_quant_params
load_quantized_model_from_checkpoint = _stage3.load_quantized_model_from_checkpoint
load_quantized_imunet_from_checkpoint = load_quantized_model_from_checkpoint

logger = logging.getLogger("edge_compress.stage4_export_edge")


def _make_frozen_fake_quant(
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
    qscheme: torch.qscheme,
) -> FakeQuantize:
    """Create a frozen ``FakeQuantize`` node initialized with exact QParams."""
    fq = FakeQuantize(
        observer=MovingAverageMinMaxObserver,
        quant_min=quant_min,
        quant_max=quant_max,
        dtype=dtype,
        qscheme=qscheme,
        reduce_range=False,
    )
    fq.observer_enabled.fill_(0)
    fq.fake_quant_enabled.fill_(1)
    fq.scale.fill_(max(float(scale), 1e-12))
    fq.zero_point.fill_(int(zero_point))
    return fq


class _FoldedQDQBlock(nn.Module):
    """BN-folded Conv1d + activation block with frozen QDQ FakeQuantize nodes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_relu6: bool,
        weight: torch.Tensor,
        bias: torch.Tensor,
        weight_scale: float,
        weight_zero_point: int,
        output_scale: float,
        output_zero_point: int,
    ) -> None:
        super().__init__()
        self.weight_fq = _make_frozen_fake_quant(
            scale=weight_scale,
            zero_point=weight_zero_point,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        )
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=True,
        )
        with torch.no_grad():
            self.conv.weight.copy_(weight)
            self.conv.bias.copy_(bias)
        self.act: nn.Module = nn.ReLU6() if use_relu6 else nn.ReLU()
        self.act_fq = _make_frozen_fake_quant(
            scale=output_scale,
            zero_point=output_zero_point,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.weight_fq(self.conv.weight)
        out = nn.functional.conv1d(
            x,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
        )
        out = self.act(out)
        return self.act_fq(out)


class FoldedQDQIMUNet(nn.Module):
    """Export-friendly BN-folded QDQ graph matching converted INT8 ``IMUNet``."""

    def __init__(
        self,
        arch_config: dict[str, Any],
        folded_state: dict[str, torch.Tensor],
        quant_params: dict[str, Any],
    ) -> None:
        super().__init__()
        self.in_fq = _make_frozen_fake_quant(
            scale=quant_params["input_scale"],
            zero_point=quant_params["input_zero_point"],
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

        blocks: list[_FoldedQDQBlock] = []
        use_relu6 = bool(arch_config.get("use_relu6", True))
        cur_len = int(arch_config["window_length"])
        for idx, b_meta in enumerate(quant_params["blocks"]):
            k_size = int(b_meta["kernel_size"])
            stride = int(b_meta["stride"])
            cur_len = compute_conv1d_output_length(
                length_in=cur_len,
                kernel_size=k_size,
                stride=stride,
                padding=k_size // 2,
            )
            blocks.append(
                _FoldedQDQBlock(
                    in_channels=int(b_meta["in_channels"]),
                    out_channels=int(b_meta["out_channels"]),
                    kernel_size=k_size,
                    stride=stride,
                    use_relu6=use_relu6,
                    weight=folded_state[f"blocks.{idx}.conv.weight"],
                    bias=folded_state[f"blocks.{idx}.conv.bias"],
                    weight_scale=float(b_meta["weight_scale"]),
                    weight_zero_point=int(b_meta["weight_zero_point"]),
                    output_scale=float(b_meta["output_scale"]),
                    output_zero_point=int(b_meta["output_zero_point"]),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.global_pool = nn.AvgPool1d(kernel_size=cur_len, stride=1)
        self.flatten = nn.Flatten(start_dim=1)

        cls_meta = quant_params["classifier"]
        self.cls_weight_fq = _make_frozen_fake_quant(
            scale=float(cls_meta["weight_scale"]),
            zero_point=int(cls_meta["weight_zero_point"]),
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        )
        self.classifier = nn.Linear(
            int(cls_meta["in_features"]),
            int(cls_meta["out_features"]),
            bias=True,
        )
        with torch.no_grad():
            self.classifier.weight.copy_(folded_state["classifier.weight"])
            self.classifier.bias.copy_(folded_state["classifier.bias"])
        self.cls_out_fq = _make_frozen_fake_quant(
            scale=float(cls_meta["output_scale"]),
            zero_point=int(cls_meta["output_zero_point"]),
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_fq(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        w_q = self.cls_weight_fq(self.classifier.weight)
        logits = nn.functional.linear(x, w_q, self.classifier.bias)
        return self.cls_out_fq(logits)


def export_onnx_qdq(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    quant_params: dict[str, Any],
    onnx_path: Path,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export static ``(1, C_in, T)`` QDQ ONNX graph and validate with ONNXRuntime."""
    qdq_model = FoldedQDQIMUNet(arch_config, folded_state, quant_params).cpu().eval()
    in_channels = int(arch_config["in_channels"])
    window_len = int(arch_config["window_length"])
    dummy_input = torch.randn(1, in_channels, window_len, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            qdq_model,
            dummy_input,
            str(onnx_path),
            opset_version=int(opset_version),
            dynamo=False,
            do_constant_folding=True,
            input_names=["imu_window"],
            output_names=["logits"],
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = sorted({node.op_type for node in onnx_model.graph.node})

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"imu_window": dummy_input.numpy()})[0]
    with torch.no_grad():
        pt_out = qdq_model(dummy_input).numpy()
    max_abs_diff = float(np.max(np.abs(ort_out - pt_out)))

    return {
        "onnx_path": str(onnx_path),
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_shape": [int(d) for d in ort_out.shape],
        "ort_max_abs_diff": max_abs_diff,
        "checker_passed": True,
    }


class _FoldedQDQBlock2d(nn.Module):
    """BN-folded Conv2d + activation block with frozen QDQ FakeQuantize nodes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_relu6: bool,
        weight: torch.Tensor,
        bias: torch.Tensor,
        weight_scale: float,
        weight_zero_point: int,
        output_scale: float,
        output_zero_point: int,
    ) -> None:
        super().__init__()
        self.weight_fq = _make_frozen_fake_quant(
            scale=weight_scale,
            zero_point=weight_zero_point,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        )
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=True,
        )
        with torch.no_grad():
            self.conv.weight.copy_(weight)
            self.conv.bias.copy_(bias)
        self.act: nn.Module = nn.ReLU6() if use_relu6 else nn.ReLU()
        self.act_fq = _make_frozen_fake_quant(
            scale=output_scale,
            zero_point=output_zero_point,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, C_in, H, W)`` through fake-quantized Conv2d and activation."""
        w_q = self.weight_fq(self.conv.weight)
        out = nn.functional.conv2d(
            x,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
        )
        out = self.act(out)
        return self.act_fq(out)


class FoldedQDQVisionNet(nn.Module):
    """Export-friendly BN-folded QDQ graph matching converted INT8 ``EdgeVisionNet``."""

    def __init__(
        self,
        arch_config: dict[str, Any],
        folded_state: dict[str, torch.Tensor],
        quant_params: dict[str, Any],
    ) -> None:
        super().__init__()
        self.in_fq = _make_frozen_fake_quant(
            scale=quant_params["input_scale"],
            zero_point=quant_params["input_zero_point"],
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

        blocks: list[_FoldedQDQBlock2d] = []
        use_relu6 = bool(arch_config.get("use_relu6", True))
        for idx, b_meta in enumerate(quant_params["blocks"]):
            blocks.append(
                _FoldedQDQBlock2d(
                    in_channels=int(b_meta["in_channels"]),
                    out_channels=int(b_meta["out_channels"]),
                    kernel_size=int(b_meta["kernel_size"]),
                    stride=int(b_meta["stride"]),
                    use_relu6=use_relu6,
                    weight=folded_state[f"blocks.{idx}.conv.weight"],
                    bias=folded_state[f"blocks.{idx}.conv.bias"],
                    weight_scale=float(b_meta["weight_scale"]),
                    weight_zero_point=int(b_meta["weight_zero_point"]),
                    output_scale=float(b_meta["output_scale"]),
                    output_zero_point=int(b_meta["output_zero_point"]),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(start_dim=1)

        cls_meta = quant_params["classifier"]
        self.cls_weight_fq = _make_frozen_fake_quant(
            scale=float(cls_meta["weight_scale"]),
            zero_point=int(cls_meta["weight_zero_point"]),
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        )
        self.classifier = nn.Linear(
            int(cls_meta["in_features"]),
            int(cls_meta["out_features"]),
            bias=True,
        )
        with torch.no_grad():
            self.classifier.weight.copy_(folded_state["classifier.weight"])
            self.classifier.bias.copy_(folded_state["classifier.bias"])
        self.cls_out_fq = _make_frozen_fake_quant(
            scale=float(cls_meta["output_scale"]),
            zero_point=int(cls_meta["output_zero_point"]),
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute QDQ logits ``(B, K)`` from ``(B, C_in, H, W)`` input."""
        x = self.in_fq(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        w_q = self.cls_weight_fq(self.classifier.weight)
        logits = nn.functional.linear(x, w_q, self.classifier.bias)
        return self.cls_out_fq(logits)


class FoldedFP32VisionNet(nn.Module):
    """BN-folded floating-point ``EdgeVisionNet`` for clean FP32/FP16 ONNX export."""

    def __init__(
        self,
        arch_config: dict[str, Any],
        folded_state: dict[str, torch.Tensor],
    ) -> None:
        super().__init__()
        in_ch = int(arch_config["in_channels"])
        conv_channels = [int(c) for c in arch_config["conv_channels"]]
        kernel_sizes = [int(k) for k in arch_config["kernel_sizes"]]
        strides = [int(s) for s in arch_config["strides"]]
        use_relu6 = bool(arch_config.get("use_relu6", True))

        blocks: list[nn.Module] = []
        cur_ch = in_ch
        for idx, (c_out, k_size, stride) in enumerate(
            zip(conv_channels, kernel_sizes, strides)
        ):
            conv = nn.Conv2d(
                in_channels=cur_ch,
                out_channels=c_out,
                kernel_size=k_size,
                stride=stride,
                padding=k_size // 2,
                bias=True,
            )
            with torch.no_grad():
                conv.weight.copy_(folded_state[f"blocks.{idx}.conv.weight"])
                conv.bias.copy_(folded_state[f"blocks.{idx}.conv.bias"])
            act: nn.Module = nn.ReLU6() if use_relu6 else nn.ReLU()
            blocks.append(nn.Sequential(conv, act))
            cur_ch = c_out

        self.blocks = nn.ModuleList(blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(start_dim=1)
        self.classifier = nn.Linear(cur_ch, int(arch_config["num_classes"]), bias=True)
        with torch.no_grad():
            self.classifier.weight.copy_(folded_state["classifier.weight"])
            self.classifier.bias.copy_(folded_state["classifier.bias"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute floating-point logits ``(B, K)`` from ``(B, C_in, H, W)``."""
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def export_vision_fp_onnx(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    onnx_path: Path,
    fp16: bool = False,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export static ``(1, C_in, H, W)`` BN-folded FP32 or FP16 ONNX graph."""
    ref_model = FoldedFP32VisionNet(arch_config, folded_state).cpu().eval()
    in_ch = int(arch_config["in_channels"])
    img_sz = int(arch_config["image_size"])
    dummy_fp32 = torch.randn(1, in_ch, img_sz, img_sz, dtype=torch.float32)

    if fp16:
        export_model = FoldedFP32VisionNet(arch_config, folded_state).cpu().eval().half()
        dummy_export = dummy_fp32.half()
        input_feed = dummy_export.numpy()
    else:
        export_model = ref_model
        dummy_export = dummy_fp32
        input_feed = dummy_fp32.numpy()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            export_model,
            dummy_export,
            str(onnx_path),
            opset_version=int(opset_version),
            dynamo=False,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = sorted({node.op_type for node in onnx_model.graph.node})
    if "BatchNormalization" in op_types:
        raise RuntimeError(f"Unfolded BatchNormalization found in {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"image": input_feed})[0]
    with torch.no_grad():
        ref_out = ref_model(dummy_fp32).numpy()
    max_abs_diff = float(np.max(np.abs(ort_out.astype(np.float32) - ref_out)))

    return {
        "onnx_path": str(onnx_path),
        "precision": "fp16" if fp16 else "fp32",
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_dtype": str(ort_out.dtype),
        "ort_output_shape": [int(d) for d in ort_out.shape],
        "ort_max_abs_diff": max_abs_diff,
        "checker_passed": True,
    }


def export_vision_qdq_onnx(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    quant_params: dict[str, Any],
    onnx_path: Path,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export static ``(1, C_in, H, W)`` QDQ INT8 ONNX graph for TensorRT / ORT."""
    qdq_model = FoldedQDQVisionNet(arch_config, folded_state, quant_params).cpu().eval()
    in_ch = int(arch_config["in_channels"])
    img_sz = int(arch_config["image_size"])
    dummy_input = torch.randn(1, in_ch, img_sz, img_sz, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            qdq_model,
            dummy_input,
            str(onnx_path),
            opset_version=int(opset_version),
            dynamo=False,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = sorted({node.op_type for node in onnx_model.graph.node})
    if "BatchNormalization" in op_types:
        raise RuntimeError(f"Unfolded BatchNormalization found in {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"image": dummy_input.numpy()})[0]
    with torch.no_grad():
        pt_out = qdq_model(dummy_input).numpy()
    max_abs_diff = float(np.max(np.abs(ort_out - pt_out)))

    return {
        "onnx_path": str(onnx_path),
        "precision": "int8_qdq",
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_dtype": str(ort_out.dtype),
        "ort_output_shape": [int(d) for d in ort_out.shape],
        "ort_max_abs_diff": max_abs_diff,
        "checker_passed": True,
    }


def _fb_create_int32_vec(builder: flatbuffers.Builder, values: list[int]) -> int:
    builder.StartVector(4, len(values), 4)
    for v in reversed(values):
        builder.PrependInt32(int(v))
    return builder.EndVector()


def _fb_create_int64_vec(builder: flatbuffers.Builder, values: list[int]) -> int:
    builder.StartVector(8, len(values), 8)
    for v in reversed(values):
        builder.PrependInt64(int(v))
    return builder.EndVector()


def _fb_create_float32_vec(builder: flatbuffers.Builder, values: list[float]) -> int:
    builder.StartVector(4, len(values), 4)
    for v in reversed(values):
        builder.PrependFloat32(float(v))
    return builder.EndVector()


def _fb_create_offset_vec(builder: flatbuffers.Builder, offsets: list[int]) -> int:
    builder.StartVector(4, len(offsets), 4)
    for off in reversed(offsets):
        builder.PrependUOffsetTRelative(off)
    return builder.EndVector()


def _fb_create_quant_params(
    builder: flatbuffers.Builder,
    scales: list[float],
    zero_points: list[int],
) -> int:
    scale_vec = _fb_create_float32_vec(builder, scales)
    zp_vec = _fb_create_int64_vec(builder, zero_points)
    builder.StartObject(4)
    builder.PrependUOffsetTRelativeSlot(2, scale_vec, 0)
    builder.PrependUOffsetTRelativeSlot(3, zp_vec, 0)
    return builder.EndObject()


def _fb_create_tensor(
    builder: flatbuffers.Builder,
    shape: list[int],
    tensor_type: int,
    buffer_idx: int,
    name: str,
    quant_offset: int,
) -> int:
    name_off = builder.CreateString(name)
    shape_vec = _fb_create_int32_vec(builder, shape)
    builder.StartObject(5)
    builder.PrependUOffsetTRelativeSlot(0, shape_vec, 0)
    builder.PrependUint8Slot(1, int(tensor_type), 0)
    builder.PrependUint32Slot(2, int(buffer_idx), 0)
    builder.PrependUOffsetTRelativeSlot(3, name_off, 0)
    builder.PrependUOffsetTRelativeSlot(4, quant_offset, 0)
    return builder.EndObject()


def _fb_create_operator_code(builder: flatbuffers.Builder, builtin_code: int) -> int:
    builder.StartObject(4)
    # deprecated_builtin_code (int8) + builtin_code (int32)
    builder.PrependInt8Slot(0, int(builtin_code), 0)
    builder.PrependInt32Slot(2, 1, 1)
    builder.PrependInt32Slot(3, int(builtin_code), 0)
    return builder.EndObject()


def build_tflite_v3_int8_flatbuffer(
    int8_model: nn.Module,
    arch_config: dict[str, Any],
    quant_params: dict[str, Any],
) -> bytes:
    """Serialize the quantized INT8 ``IMUNet`` into a TFLite v3 (``TFL3``) FlatBuffer.

    Layout matches TensorFlow Lite ``schema.fbs`` v3 using NHWC 2D tensors
    ``[1, 1, T, C]`` (standard 1D-CNN lowering in TFLM / ESP-DL):
        * ``CONV_2D`` (``Padding.SAME``, ``stride_w=s``, ``stride_h=1``, fused ``RELU6``)
        * ``AVERAGE_POOL_2D`` (``Padding.VALID``, ``filter_w=final_T``, ``filter_h=1``)
        * ``RESHAPE`` (``[1, 1, 1, C_last] -> [1, C_last]``)
        * ``FULLY_CONNECTED`` (``[1, C_last] -> [1, K]``)

    All INT8 activations use signed zero-points ``Z_tflm = Z_torch_quint8 - 128``
    and biases are quantized to ``int32`` via ``round(b / (S_in * S_w))``.
    """
    # TensorType enum in TFLite schema.fbs
    tfl_int32 = 2
    tfl_int8 = 9
    # BuiltinOperator enum
    op_avg_pool_2d = 1
    op_conv_2d = 3
    op_fully_connected = 9
    op_reshape = 22
    # BuiltinOptions union tags
    opt_conv2d = 1
    opt_pool2d = 5
    opt_fc = 8
    opt_reshape = 17
    # ActivationFunctionType enum
    act_none = 0
    act_relu = 1
    act_relu6 = 3
    # Padding enum
    pad_same = 0
    pad_valid = 1

    act_type = act_relu6 if bool(arch_config.get("use_relu6", True)) else act_relu

    buffers_raw: list[bytes] = [b""]  # Buffer 0 must always remain empty sentinel

    def add_buffer(raw_bytes: bytes) -> int:
        idx = len(buffers_raw)
        buffers_raw.append(raw_bytes)
        return idx

    tensor_specs: list[dict[str, Any]] = []

    def add_tensor(
        name: str,
        shape: list[int],
        t_type: int,
        buf_idx: int,
        scales: list[float],
        zps: list[int],
    ) -> int:
        idx = len(tensor_specs)
        tensor_specs.append(
            {
                "name": name,
                "shape": shape,
                "type": t_type,
                "buffer": buf_idx,
                "scales": scales,
                "zero_points": zps,
            }
        )
        return idx

    cur_len = int(arch_config["window_length"])
    in_c = int(arch_config["in_channels"])
    in_scale = float(quant_params["input_scale"])
    in_zp_tflm = int(quant_params["input_zero_point"]) - 128

    cur_tensor_idx = add_tensor(
        name="imu_window",
        shape=[1, 1, cur_len, in_c],
        t_type=tfl_int8,
        buf_idx=0,
        scales=[in_scale],
        zps=[in_zp_tflm],
    )
    input_tensor_idx = cur_tensor_idx
    prev_scale = in_scale
    prev_zp = in_zp_tflm

    op_specs: list[dict[str, Any]] = []

    for idx, block in enumerate(int8_model.blocks):
        conv = block.conv
        b_meta = quant_params["blocks"][idx]
        w_q = conv.weight()
        # PyTorch Conv1d weight: (C_out, C_in, K) -> TFLite OHWI: (C_out, 1, K, C_in)
        w_int8 = w_q.int_repr().cpu().numpy().astype(np.int8)
        w_ohwi = np.transpose(w_int8, (0, 2, 1))[:, None, :, :]
        w_buf = add_buffer(np.ascontiguousarray(w_ohwi, dtype=np.int8).tobytes())

        w_scale = float(b_meta["weight_scale"])
        w_tensor_idx = add_tensor(
            name=f"blocks.{idx}.conv.weight",
            shape=[int(d) for d in w_ohwi.shape],
            t_type=tfl_int8,
            buf_idx=w_buf,
            scales=[w_scale],
            zps=[0],
        )

        bias_fp32 = (
            conv.bias().detach().cpu().numpy()
            if conv.bias() is not None
            else np.zeros(conv.out_channels, dtype=np.float32)
        )
        bias_scale = max(prev_scale * w_scale, 1e-12)
        bias_int32 = np.round(bias_fp32 / bias_scale).astype(np.int32)
        b_buf = add_buffer(np.ascontiguousarray(bias_int32, dtype="<i4").tobytes())
        b_tensor_idx = add_tensor(
            name=f"blocks.{idx}.conv.bias",
            shape=[int(conv.out_channels)],
            t_type=tfl_int32,
            buf_idx=b_buf,
            scales=[bias_scale],
            zps=[0],
        )

        k_size = int(b_meta["kernel_size"])
        stride = int(b_meta["stride"])
        cur_len = compute_conv1d_output_length(
            length_in=cur_len,
            kernel_size=k_size,
            stride=stride,
            padding=k_size // 2,
        )
        out_scale = float(b_meta["output_scale"])
        out_zp = int(b_meta["output_zero_point"]) - 128
        out_tensor_idx = add_tensor(
            name=f"blocks.{idx}.act",
            shape=[1, 1, cur_len, int(conv.out_channels)],
            t_type=tfl_int8,
            buf_idx=0,
            scales=[out_scale],
            zps=[out_zp],
        )

        op_specs.append(
            {
                "opcode_index": 0,  # CONV_2D
                "inputs": [cur_tensor_idx, w_tensor_idx, b_tensor_idx],
                "outputs": [out_tensor_idx],
                "options_type": opt_conv2d,
                "stride_w": stride,
                "stride_h": 1,
                "padding": pad_same,
                "fused_activation": act_type,
            }
        )
        cur_tensor_idx = out_tensor_idx
        prev_scale = out_scale
        prev_zp = out_zp

    last_c = int(arch_config["conv_channels"][-1])
    pool_out_idx = add_tensor(
        name="global_pool",
        shape=[1, 1, 1, last_c],
        t_type=tfl_int8,
        buf_idx=0,
        scales=[prev_scale],
        zps=[prev_zp],
    )
    op_specs.append(
        {
            "opcode_index": 1,  # AVERAGE_POOL_2D
            "inputs": [cur_tensor_idx],
            "outputs": [pool_out_idx],
            "options_type": opt_pool2d,
            "padding": pad_valid,
            "stride_w": 1,
            "stride_h": 1,
            "filter_width": cur_len,
            "filter_height": 1,
            "fused_activation": act_none,
        }
    )

    reshape_shape_arr = np.asarray([1, last_c], dtype="<i4")
    reshape_shape_buf = add_buffer(reshape_shape_arr.tobytes())
    reshape_shape_tensor = add_tensor(
        name="flatten_shape",
        shape=[2],
        t_type=tfl_int32,
        buf_idx=reshape_shape_buf,
        scales=[1.0],
        zps=[0],
    )
    flat_out_idx = add_tensor(
        name="flatten",
        shape=[1, last_c],
        t_type=tfl_int8,
        buf_idx=0,
        scales=[prev_scale],
        zps=[prev_zp],
    )
    op_specs.append(
        {
            "opcode_index": 2,  # RESHAPE
            "inputs": [pool_out_idx, reshape_shape_tensor],
            "outputs": [flat_out_idx],
            "options_type": opt_reshape,
            "new_shape": [1, last_c],
        }
    )

    cls = int8_model.classifier
    cls_meta = quant_params["classifier"]
    cls_w_int8 = cls.weight().int_repr().cpu().numpy().astype(np.int8)
    cls_w_buf = add_buffer(np.ascontiguousarray(cls_w_int8, dtype=np.int8).tobytes())
    cls_w_scale = float(cls_meta["weight_scale"])
    cls_w_idx = add_tensor(
        name="classifier.weight",
        shape=[int(cls.out_features), int(cls.in_features)],
        t_type=tfl_int8,
        buf_idx=cls_w_buf,
        scales=[cls_w_scale],
        zps=[0],
    )

    cls_bias_fp32 = (
        cls.bias().detach().cpu().numpy()
        if cls.bias() is not None
        else np.zeros(cls.out_features, dtype=np.float32)
    )
    cls_bias_scale = max(prev_scale * cls_w_scale, 1e-12)
    cls_bias_int32 = np.round(cls_bias_fp32 / cls_bias_scale).astype(np.int32)
    cls_b_buf = add_buffer(np.ascontiguousarray(cls_bias_int32, dtype="<i4").tobytes())
    cls_b_idx = add_tensor(
        name="classifier.bias",
        shape=[int(cls.out_features)],
        t_type=tfl_int32,
        buf_idx=cls_b_buf,
        scales=[cls_bias_scale],
        zps=[0],
    )

    logits_idx = add_tensor(
        name="logits",
        shape=[1, int(cls.out_features)],
        t_type=tfl_int8,
        buf_idx=0,
        scales=[float(cls_meta["output_scale"])],
        zps=[int(cls_meta["output_zero_point"]) - 128],
    )
    op_specs.append(
        {
            "opcode_index": 3,  # FULLY_CONNECTED
            "inputs": [flat_out_idx, cls_w_idx, cls_b_idx],
            "outputs": [logits_idx],
            "options_type": opt_fc,
            "fused_activation": act_none,
        }
    )

    builder = flatbuffers.Builder(4096)

    # 1. Buffers
    buffer_offsets: list[int] = []
    for raw_b in buffers_raw:
        if raw_b:
            data_off = builder.CreateByteVector(raw_b)
            builder.StartObject(1)
            builder.PrependUOffsetTRelativeSlot(0, data_off, 0)
            buffer_offsets.append(builder.EndObject())
        else:
            builder.StartObject(1)
            buffer_offsets.append(builder.EndObject())
    buffers_vec = _fb_create_offset_vec(builder, buffer_offsets)

    # 2. Tensors
    tensor_offsets: list[int] = []
    for spec in tensor_specs:
        q_off = _fb_create_quant_params(builder, spec["scales"], spec["zero_points"])
        t_off = _fb_create_tensor(
            builder=builder,
            shape=spec["shape"],
            tensor_type=spec["type"],
            buffer_idx=spec["buffer"],
            name=spec["name"],
            quant_offset=q_off,
        )
        tensor_offsets.append(t_off)
    tensors_vec = _fb_create_offset_vec(builder, tensor_offsets)

    # 3. Operators
    op_offsets: list[int] = []
    for op in op_specs:
        opt_type = op["options_type"]
        if opt_type == opt_conv2d:
            builder.StartObject(6)
            builder.PrependInt8Slot(0, op["padding"], 0)
            builder.PrependInt32Slot(1, op["stride_w"], 0)
            builder.PrependInt32Slot(2, op["stride_h"], 0)
            builder.PrependInt8Slot(3, op["fused_activation"], 0)
            opt_off = builder.EndObject()
        elif opt_type == opt_pool2d:
            builder.StartObject(6)
            builder.PrependInt8Slot(0, op["padding"], 0)
            builder.PrependInt32Slot(1, op["stride_w"], 0)
            builder.PrependInt32Slot(2, op["stride_h"], 0)
            builder.PrependInt32Slot(3, op["filter_width"], 0)
            builder.PrependInt32Slot(4, op["filter_height"], 0)
            builder.PrependInt8Slot(5, op["fused_activation"], 0)
            opt_off = builder.EndObject()
        elif opt_type == opt_reshape:
            new_shape_vec = _fb_create_int32_vec(builder, op["new_shape"])
            builder.StartObject(1)
            builder.PrependUOffsetTRelativeSlot(0, new_shape_vec, 0)
            opt_off = builder.EndObject()
        else:
            builder.StartObject(4)
            builder.PrependInt8Slot(0, op["fused_activation"], 0)
            opt_off = builder.EndObject()

        inputs_vec = _fb_create_int32_vec(builder, op["inputs"])
        outputs_vec = _fb_create_int32_vec(builder, op["outputs"])
        builder.StartObject(5)
        builder.PrependUint32Slot(0, op["opcode_index"], 0)
        builder.PrependUOffsetTRelativeSlot(1, inputs_vec, 0)
        builder.PrependUOffsetTRelativeSlot(2, outputs_vec, 0)
        builder.PrependUint8Slot(3, opt_type, 0)
        builder.PrependUOffsetTRelativeSlot(4, opt_off, 0)
        op_offsets.append(builder.EndObject())
    operators_vec = _fb_create_offset_vec(builder, op_offsets)

    # 4. SubGraph
    sg_inputs = _fb_create_int32_vec(builder, [input_tensor_idx])
    sg_outputs = _fb_create_int32_vec(builder, [logits_idx])
    sg_name = builder.CreateString("main")
    builder.StartObject(5)
    builder.PrependUOffsetTRelativeSlot(0, tensors_vec, 0)
    builder.PrependUOffsetTRelativeSlot(1, sg_inputs, 0)
    builder.PrependUOffsetTRelativeSlot(2, sg_outputs, 0)
    builder.PrependUOffsetTRelativeSlot(3, operators_vec, 0)
    builder.PrependUOffsetTRelativeSlot(4, sg_name, 0)
    subgraph_off = builder.EndObject()
    subgraphs_vec = _fb_create_offset_vec(builder, [subgraph_off])

    # 5. OperatorCodes
    opcode_offsets = [
        _fb_create_operator_code(builder, op_conv_2d),
        _fb_create_operator_code(builder, op_avg_pool_2d),
        _fb_create_operator_code(builder, op_reshape),
        _fb_create_operator_code(builder, op_fully_connected),
    ]
    opcodes_vec = _fb_create_offset_vec(builder, opcode_offsets)

    # 6. Model Root
    desc_off = builder.CreateString("edge-compress-pipeline IMUNet INT8 TFLite v3")
    builder.StartObject(5)
    builder.PrependUint32Slot(0, 3, 0)
    builder.PrependUOffsetTRelativeSlot(1, opcodes_vec, 0)
    builder.PrependUOffsetTRelativeSlot(2, subgraphs_vec, 0)
    builder.PrependUOffsetTRelativeSlot(3, desc_off, 0)
    builder.PrependUOffsetTRelativeSlot(4, buffers_vec, 0)
    model_root = builder.EndObject()
    builder.Finish(model_root, b"TFL3")
    return bytes(builder.Output())


def verify_tflite_flatbuffer_structure(tflite_bytes: bytes) -> dict[str, Any]:
    """Verify structural integrity of a serialized TFLite v3 (``TFL3``) FlatBuffer.

    Validates magic header, schema version, buffer sentinel, operator codes,
    tensor quantization scales, and non-zero Conv2D/Pool2D stride & filter
    parameters read back directly from the binary FlatBuffer vtables.
    """
    if len(tflite_bytes) < 16 or tflite_bytes[4:8] != b"TFL3":
        raise ValueError("Invalid TFLite FlatBuffer: missing 'TFL3' file identifier")

    root_pos = flatbuffers.encode.Get(flatbuffers.packer.uoffset, tflite_bytes, 0)
    root = flatbuffers.table.Table(tflite_bytes, root_pos)

    def _slot_int32(tbl: flatbuffers.table.Table, slot: int, default: int = 0) -> int:
        o = tbl.Offset(4 + 2 * slot)
        return int(tbl.Get(flatbuffers.number_types.Int32Flags, tbl.Pos + o)) if o else default

    def _slot_uint32(tbl: flatbuffers.table.Table, slot: int, default: int = 0) -> int:
        o = tbl.Offset(4 + 2 * slot)
        return int(tbl.Get(flatbuffers.number_types.Uint32Flags, tbl.Pos + o)) if o else default

    def _slot_uint8(tbl: flatbuffers.table.Table, slot: int, default: int = 0) -> int:
        o = tbl.Offset(4 + 2 * slot)
        return int(tbl.Get(flatbuffers.number_types.Uint8Flags, tbl.Pos + o)) if o else default

    def _slot_table_vec(tbl: flatbuffers.table.Table, slot: int) -> list[flatbuffers.table.Table]:
        o = tbl.Offset(4 + 2 * slot)
        if not o:
            return []
        vec_start = tbl.Vector(o)
        vec_len = tbl.VectorLen(o)
        return [
            flatbuffers.table.Table(tflite_bytes, tbl.Indirect(vec_start + idx * 4))
            for idx in range(vec_len)
        ]

    def _slot_int32_vec(tbl: flatbuffers.table.Table, slot: int) -> list[int]:
        o = tbl.Offset(4 + 2 * slot)
        if not o:
            return []
        vec_start = tbl.Vector(o)
        vec_len = tbl.VectorLen(o)
        return [
            int(flatbuffers.encode.Get(flatbuffers.packer.int32, tflite_bytes, vec_start + i * 4))
            for i in range(vec_len)
        ]

    version = _slot_uint32(root, 0, 0)
    if version != 3:
        raise ValueError(f"Expected TFLite schema version 3, got {version}")

    opcodes = _slot_table_vec(root, 1)
    subgraphs = _slot_table_vec(root, 2)
    buffers = _slot_table_vec(root, 4)
    if not opcodes or not subgraphs or len(buffers) < 2:
        raise ValueError(
            f"Incomplete TFLite FlatBuffer: opcodes={len(opcodes)}, "
            f"subgraphs={len(subgraphs)}, buffers={len(buffers)}"
        )

    builtin_codes = [_slot_int32(oc, 3, 0) for oc in opcodes]
    sg = subgraphs[0]
    tensors = _slot_table_vec(sg, 0)
    sg_inputs = _slot_int32_vec(sg, 1)
    sg_outputs = _slot_int32_vec(sg, 2)
    operators = _slot_table_vec(sg, 3)

    if not tensors or not operators or not sg_inputs or not sg_outputs:
        raise ValueError("TFLite primary subgraph missing tensors, operators, inputs, or outputs")

    for t_idx, t_tbl in enumerate(tensors):
        shape = _slot_int32_vec(t_tbl, 0)
        buf_idx = _slot_uint32(t_tbl, 2, 0)
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"TFLite tensor {t_idx} has invalid shape: {shape}")
        if buf_idx >= len(buffers):
            raise ValueError(f"TFLite tensor {t_idx} references out-of-range buffer {buf_idx}")
        q_off = t_tbl.Offset(4 + 2 * 4)
        if not q_off:
            raise ValueError(f"TFLite tensor {t_idx} missing QuantizationParameters")
        q_tbl = flatbuffers.table.Table(tflite_bytes, t_tbl.Indirect(t_tbl.Pos + q_off))
        scale_o = q_tbl.Offset(4 + 2 * 2)
        if not scale_o or q_tbl.VectorLen(scale_o) == 0:
            raise ValueError(f"TFLite tensor {t_idx} missing quantization scale vector")

    conv_strides: list[tuple[int, int]] = []
    pool_filters: list[tuple[int, int]] = []
    for op_idx, op_tbl in enumerate(operators):
        oc_idx = _slot_uint32(op_tbl, 0, 0)
        if oc_idx >= len(builtin_codes):
            raise ValueError(f"TFLite operator {op_idx} opcode_index {oc_idx} out of bounds")
        opt_type = _slot_uint8(op_tbl, 3, 0)
        opt_o = op_tbl.Offset(4 + 2 * 4)
        if opt_type in (1, 5):  # Conv2DOptions or Pool2DOptions
            if not opt_o:
                raise ValueError(f"TFLite operator {op_idx} missing BuiltinOptions table")
            opt_tbl = flatbuffers.table.Table(tflite_bytes, op_tbl.Indirect(op_tbl.Pos + opt_o))
            stride_w = _slot_int32(opt_tbl, 1, 0)
            stride_h = _slot_int32(opt_tbl, 2, 0)
            if stride_w <= 0 or stride_h <= 0:
                raise ValueError(
                    f"TFLite operator {op_idx} invalid strides ({stride_h}, {stride_w})"
                )
            if opt_type == 1:
                conv_strides.append((stride_h, stride_w))
            else:
                fw = _slot_int32(opt_tbl, 3, 0)
                fh = _slot_int32(opt_tbl, 4, 0)
                if fw <= 0 or fh <= 0:
                    raise ValueError(
                        f"TFLite Pool2D operator {op_idx} invalid filter ({fh}, {fw})"
                    )
                pool_filters.append((fh, fw))

    return {
        "version": version,
        "magic": "TFL3",
        "buffer_count": len(buffers),
        "tensor_count": len(tensors),
        "operator_count": len(operators),
        "builtin_codes": builtin_codes,
        "conv_strides": conv_strides,
        "pool_filters": pool_filters,
    }


def generate_c_byte_array(
    tflite_bytes: bytes,
    header_path: Path,
    source_path: Path,
    array_name: str = "model_data",
) -> dict[str, Any]:
    """Generate TFLM/ESP-DL C header and 16-byte aligned source array from ``.tflite``."""
    safe_symbol = re.sub(r"[^0-9A-Za-z_]", "_", str(array_name))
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
    header_path.write_text(header_content, encoding="utf-8")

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
    source_path.write_text(source_content, encoding="utf-8")

    return {
        "c_header_path": str(header_path),
        "c_source_path": str(source_path),
        "c_array_name": safe_symbol,
        "c_length_symbol": len_symbol,
        "c_size_macro": size_macro,
        "c_array_bytes": byte_len,
    }


def _resolve_fp32_folded_state(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    extra: dict[str, Any],
    fallback_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Load and fuse the pre-quantization FP32 model when available for FP32/FP16 ONNX."""
    src_str = extra.get("source_checkpoint")
    src_path = Path(src_str) if isinstance(src_str, str) else None
    if src_path is None or not src_path.is_file():
        src_path = artifact_mgr.resolve_previous_checkpoint("quantize_qat", cfg)
    if src_path is not None and src_path.is_file():
        src_ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
        fp32_model = load_model_from_checkpoint(src_ckpt, device="cpu").eval()
        fp32_model.fuse_model()
        sd = fp32_model.state_dict()
        return {
            k: v.detach().cpu().clone()
            for k, v in sd.items()
            if k.endswith(
                (".conv.weight", ".conv.bias", "classifier.weight", "classifier.bias")
            )
        }
    return fallback_state


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
) -> dict[str, Any]:
    """Execute Stage 4 target-aware edge export (TFLM for ESP32 or ONNX for GPU SBC)."""
    stage_cfg = cfg["stages"]["export_edge"]
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_metrics(metrics_name)
            logger.info("[Stage 4] Loaded existing export metrics '%s'", metrics_name)
            return metrics
        raise FileNotFoundError(
            f"Stage 'export_edge' is disabled and '{metrics_name}' does not exist."
        )

    ckpt_name = str(stage_cfg.get("checkpoint_name", "quantized_qat.pth"))
    if artifact_mgr.checkpoint_exists(ckpt_name):
        ckpt_path = artifact_mgr.checkpoint_path(ckpt_name)
    else:
        resolved = artifact_mgr.resolve_previous_checkpoint("export_edge", cfg)
        if resolved is None:
            raise FileNotFoundError(
                f"No quantized checkpoint found for Stage 4 in {artifact_mgr.experiment_dir}"
            )
        ckpt_path = resolved

    ckpt = artifact_mgr.load_checkpoint(ckpt_path.name, map_location="cpu")
    arch_config = ckpt.get("arch_config") or ckpt["model_config"]
    arch = str(arch_config.get("architecture", "imu_1d_cnn"))
    target_name = str(cfg.get("target", {}).get("name", "esp32"))
    extra = ckpt.get("extra", {})

    int8_model = load_quantized_model_from_checkpoint(ckpt)
    quant_params = extra.get("quant_params") or extract_quant_params(int8_model)
    folded_state = extra.get("folded_fp32_state_dict") or extract_folded_fp32_state_dict(
        int8_model
    )

    exp_dir = artifact_mgr.experiment_dir
    export_metrics: dict[str, Any] = {
        "stage": "export_edge",
        "target": target_name,
        "source_checkpoint": str(ckpt_path),
        "arch_config": arch_config,
    }

    if arch == "edge_vision_2d_cnn" or target_name == "gpu_sbc":
        if bool(stage_cfg.get("export_onnx", True)):
            opset = int(stage_cfg.get("onnx_opset", 17))
            fp32_folded_state = _resolve_fp32_folded_state(
                cfg=cfg,
                artifact_mgr=artifact_mgr,
                extra=extra,
                fallback_state=folded_state,
            )
            export_metrics["onnx_fp32"] = export_vision_fp_onnx(
                arch_config=arch_config,
                folded_state=fp32_folded_state,
                onnx_path=exp_dir / "model_fp32.onnx",
                fp16=False,
                opset_version=opset,
            )
            if bool(stage_cfg.get("export_onnx_fp16", True)):
                export_metrics["onnx_fp16"] = export_vision_fp_onnx(
                    arch_config=arch_config,
                    folded_state=fp32_folded_state,
                    onnx_path=exp_dir / "model_fp16.onnx",
                    fp16=True,
                    opset_version=opset,
                )
            qdq_info = export_vision_qdq_onnx(
                arch_config=arch_config,
                folded_state=folded_state,
                quant_params=quant_params,
                onnx_path=exp_dir / "model_int8_qdq.onnx",
                opset_version=opset,
            )
            export_metrics["onnx_int8_qdq"] = qdq_info
            export_metrics["onnx"] = qdq_info

        logger.info(
            "[Stage 4] GPU/SBC export complete | FP32 ONNX=%.2f KB | FP16 ONNX=%.2f KB | INT8 QDQ ONNX=%.2f KB (TFLite/C-array skipped)",
            export_metrics.get("onnx_fp32", {}).get("onnx_size_kb", 0.0),
            export_metrics.get("onnx_fp16", {}).get("onnx_size_kb", 0.0),
            export_metrics.get("onnx_int8_qdq", {}).get("onnx_size_kb", 0.0),
        )
    else:
        if bool(stage_cfg.get("export_onnx", True)):
            onnx_path = exp_dir / "model.onnx"
            onnx_info = export_onnx_qdq(
                arch_config=arch_config,
                folded_state=folded_state,
                quant_params=quant_params,
                onnx_path=onnx_path,
                opset_version=int(stage_cfg.get("onnx_opset", 17)),
            )
            export_metrics["onnx"] = onnx_info

        tflite_bytes: bytes | None = None
        if bool(stage_cfg.get("export_tflite_int8", True)):
            tflite_path = exp_dir / "model_int8.tflite"
            has_external = any(
                importlib.util.find_spec(pkg) is not None
                for pkg in ("ai_edge_torch", "onnx2tf")
            )
            if not has_external:
                logger.info(
                    "[Stage 4] ai_edge_torch/onnx2tf not installed; using deterministic "
                    "INT8 TFLite v3 (TFL3) FlatBuffer builder."
                )
            tflite_bytes = build_tflite_v3_int8_flatbuffer(
                int8_model=int8_model,
                arch_config=arch_config,
                quant_params=quant_params,
            )
            tflite_path.write_bytes(tflite_bytes)
            magic = tflite_bytes[4:8].decode("ascii", errors="replace")
            if magic != "TFL3":
                raise RuntimeError(f"Generated .tflite invalid magic header: {magic!r}")
            fb_structure = verify_tflite_flatbuffer_structure(tflite_bytes)
            export_metrics["tflite"] = {
                "tflite_path": str(tflite_path),
                "tflite_backend": "flatbuffers_tfl3_int8",
                "tflite_magic": magic,
                "tflite_size_bytes": len(tflite_bytes),
                "tflite_size_kb": len(tflite_bytes) / 1024.0,
                "tensor_count": fb_structure["tensor_count"],
                "operator_count": fb_structure["operator_count"],
            }

        if bool(stage_cfg.get("generate_c_array", True)):
            if tflite_bytes is None:
                tflite_bytes = build_tflite_v3_int8_flatbuffer(
                    int8_model=int8_model,
                    arch_config=arch_config,
                    quant_params=quant_params,
                )
            header_path = exp_dir / str(stage_cfg.get("c_header_name", "model_data.h"))
            source_path = exp_dir / str(stage_cfg.get("c_source_name", "model_data.cc"))
            c_info = generate_c_byte_array(
                tflite_bytes=tflite_bytes,
                header_path=header_path,
                source_path=source_path,
                array_name=str(stage_cfg.get("c_array_name", "model_data")),
            )
            export_metrics["c_array"] = c_info

        logger.info(
            "[Stage 4] Edge export complete | ONNX=%.2f KB | INT8 TFLite=%.2f KB | C array=%d bytes",
            export_metrics.get("onnx", {}).get("onnx_size_kb", 0.0),
            export_metrics.get("tflite", {}).get("tflite_size_kb", 0.0),
            export_metrics.get("c_array", {}).get("c_array_bytes", 0),
        )

    artifact_mgr.save_metrics(metrics_name, export_metrics)
    return export_metrics
