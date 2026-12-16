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
import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np
import onnx
import onnxruntime as ort
import tflite
import torch
import torch.nn as nn
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver

from data import build_dataloaders
from models.imu_net import compute_conv1d_output_length
from utils.artifacts import StageArtifactManager, file_sha256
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
    # ONNX per-tensor QDQ requires scalars for ORT's fused quantized pool.
    fq.scale = fq.scale.reshape(())
    fq.zero_point = fq.zero_point.reshape(())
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
        # Eager Conv requantizes before ReLU6. Keep the clipped output on
        # that same grid (the upper bound 6 may fall between two codes).
        return self.act_fq(self.act(self.act_fq(out)))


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
        # Quantized average pooling preserves input qparams and rounds its mean.
        x = self.blocks[-1].act_fq(self.global_pool(x))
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
    output_step = float(qdq_model.cls_out_fq.scale.item())
    if not math.isfinite(max_abs_diff):
        raise ValueError(f"Nonfinite ONNX output at {onnx_path}")

    return {
        "output_step": output_step,
        "ort_max_diff_steps": max_abs_diff / output_step,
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
        # Eager Conv requantizes before ReLU6. Keep the clipped output on
        # that same grid (the upper bound 6 may fall between two codes).
        return self.act_fq(self.act(self.act_fq(out)))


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
        # Quantized average pooling preserves input qparams and rounds its mean.
        x = self.blocks[-1].act_fq(self.global_pool(x))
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


def _signed_activation(affine: FakeQuantize) -> FakeQuantize:
    """Cover both calibrated affine endpoints with a zero-centered INT8 grid."""
    zp = int(affine.zero_point.item())
    radius = max(zp, 255 - zp) * float(affine.scale.item())
    return _make_frozen_fake_quant(radius / 127, 0, -128, 127, torch.qint8, torch.per_tensor_symmetric)


def _check_signed_qdq(model: onnx.ModelProto) -> None:
    """Require constant, signed, zero-valued zero points for every TensorRT Q/DQ."""
    constants = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    seen = set()
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = onnx.numpy_helper.to_array(attr.t)
        elif node.op_type == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]
        elif node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            seen.add(node.op_type)
            scale = constants.get(node.input[1])
            zp = constants.get(node.input[2]) if len(node.input) == 3 else None
            if (zp is None or zp.dtype != np.int8 or np.any(zp != 0) or scale is None
                    or not np.isfinite(scale).all() or np.any(scale <= 0)):
                raise ValueError(f"Invalid symmetric INT8 QDQ parameters at {node.name}")
    if len(seen) != 2:
        raise ValueError("Missing signed QDQ operators")


def export_vision_qdq_onnx(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    quant_params: dict[str, Any],
    onnx_path: Path,
    opset_version: int = 17,
    *,
    tensorrt: bool = False,
) -> dict[str, Any]:
    """Export eager affine QDQ or a separately labeled symmetric TensorRT candidate."""
    qdq_model = FoldedQDQVisionNet(arch_config, folded_state, quant_params).cpu()
    if tensorrt:
        qdq_model.in_fq = _signed_activation(qdq_model.in_fq)
        qdq_model.cls_out_fq = _signed_activation(qdq_model.cls_out_fq)
        for block in qdq_model.blocks:
            block.act_fq = _signed_activation(block.act_fq)
    qdq_model.eval()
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

    if tensorrt:
        _check_signed_qdq(onnx_model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"image": dummy_input.numpy()})[0]
    with torch.no_grad():
        pt_out = qdq_model(dummy_input).numpy()
    max_abs_diff = float(np.max(np.abs(ort_out - pt_out)))
    output_step = float(qdq_model.cls_out_fq.scale.item())
    if not math.isfinite(max_abs_diff):
        raise ValueError(f"Nonfinite ONNX output at {onnx_path}")

    return {
        "output_step": output_step,
        "ort_max_diff_steps": max_abs_diff / output_step,
        "onnx_path": str(onnx_path),
        "precision": "int8_qdq",
        "profile": "tensorrt_symmetric" if tensorrt else "ort_affine",
        "verified_runtime": "onnxruntime_cpu",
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


def _fb_create_operator_code(builder: flatbuffers.Builder, builtin_code: int, version: int = 1) -> int:
    builder.StartObject(4)
    # deprecated_builtin_code (int8) + builtin_code (int32)
    builder.PrependInt8Slot(0, int(builtin_code), 0)
    builder.PrependInt32Slot(2, version, 1)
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
        * ``PAD`` (symmetric temporal zero padding), then ``CONV_2D`` (``Padding.VALID``, ``stride_w=s``, ``stride_h=1``, fused ``RELU6``)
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
        pad = int(conv.padding[0])
        if pad:
            # SAME rounds an odd total down on the left. Explicit PAD preserves
            # PyTorch's receptive field and fills with the signed input zero point.
            pads = np.array([[0, 0], [0, 0], [pad, pad], [0, 0]], dtype="<i4")
            pad_idx = add_tensor(f"blocks.{idx}.paddings", [4, 2], tfl_int32,
                                 add_buffer(pads.tobytes()), [1.0], [0])
            padded = add_tensor(f"blocks.{idx}.padded", [1, 1, cur_len + 2 * pad, conv.in_channels],
                                tfl_int8, 0, [prev_scale], [prev_zp])
            op_specs.append({
                "opcode_index": 4,
                "inputs": [cur_tensor_idx, pad_idx],
                "outputs": [padded],
                "options_type": tflite.BuiltinOptions.PadOptions,
            })
            cur_tensor_idx = padded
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
            scales=[w_scale] * conv.out_channels,
            zps=[0] * conv.out_channels,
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
            scales=[bias_scale] * conv.out_channels,
            zps=[0] * conv.out_channels,
        )

        k_size = int(b_meta["kernel_size"])
        stride = int(b_meta["stride"])
        cur_len = compute_conv1d_output_length(
            length_in=cur_len,
            kernel_size=k_size,
            stride=stride,
            padding=pad,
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
                "padding": pad_valid,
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
        elif opt_type == tflite.BuiltinOptions.PadOptions:
            builder.StartObject(0)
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
        _fb_create_operator_code(builder, op_conv_2d, 3),
        _fb_create_operator_code(builder, op_avg_pool_2d, 2),
        _fb_create_operator_code(builder, op_reshape),
        _fb_create_operator_code(builder, op_fully_connected, 4),
        _fb_create_operator_code(builder, tflite.BuiltinOperator.PAD, 2),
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

    model = tflite.Model.GetRootAsModel(tflite_bytes, 0)
    if model.Version() != 3 or model.SubgraphsLength() != 1 or model.BuffersLength() < 2:
        raise ValueError("Invalid TFLite v3 model structure")
    graph = model.Subgraphs(0)
    if graph.InputsLength() != 1 or graph.OutputsLength() != 1 or not graph.OperatorsLength():
        raise ValueError("Expected a single-input, single-output IMU graph")
    codes = [model.OperatorCodes(i).BuiltinCode() for i in range(model.OperatorCodesLength())]
    versions = {3: 3, 1: 2, 22: 1, 9: 4, 34: 2}
    for i, code in enumerate(codes):
        if versions.get(code) != model.OperatorCodes(i).Version():
            raise ValueError(f"Unexpected TFLite operator or version at {i}")

    def tensor(index: int) -> tflite.Tensor:
        if not 0 <= index < graph.TensorsLength():
            raise ValueError(f"Unknown tensor {index}")
        return graph.Tensors(index)

    for i in range(graph.TensorsLength()):
        t = tensor(i)
        if not t.ShapeLength() or np.any(t.ShapeAsNumpy() <= 0) or t.Buffer() >= model.BuffersLength():
            raise ValueError(f"Invalid tensor shape or buffer at {i}")
        q = t.Quantization()
        if not q or not q.ScaleLength() or q.ScaleLength() != q.ZeroPointLength():
            raise ValueError(f"Missing quantization parameters at {i}")
        if not np.all(np.isfinite(q.ScaleAsNumpy()) & (q.ScaleAsNumpy() > 0)):
            raise ValueError(f"Invalid quantization scale at {i}")

    strides, filters, padding = [], [], []
    peak = 0
    current = graph.Inputs(0)
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if op.OpcodeIndex() >= len(codes) or op.Inputs(0) != current:
            raise ValueError(f"Invalid operator or disconnected IMU graph at {i}")
        code = codes[op.OpcodeIndex()]
        x, y = tensor(current), tensor(op.Outputs(0))
        current = op.Outputs(0)
        if x.Type() != tflite.TensorType.INT8 or y.Type() != tflite.TensorType.INT8:
            raise ValueError("Expected INT8 activations")
        peak = max(peak, int(np.prod(x.ShapeAsNumpy()) + np.prod(y.ShapeAsNumpy())))
        if code in (34, 1, 22):
            for field in ("ScaleAsNumpy", "ZeroPointAsNumpy"):
                if not np.array_equal(getattr(x.Quantization(), field)(), getattr(y.Quantization(), field)()):
                    raise ValueError("PAD, pooling and reshape must preserve quantization")
        if code == tflite.BuiltinOperator.PAD:
            raw = model.Buffers(tensor(op.Inputs(1)).Buffer()).DataAsNumpy()
            pads = np.frombuffer(raw, dtype="<i4").reshape(4, 2)
            p = int(pads[2, 0])
            shape = x.ShapeAsNumpy().copy()
            shape[2] += 2 * p
            if (p <= 0 or not np.array_equal(pads, [[0, 0], [0, 0], [p, p], [0, 0]])
                    or not np.array_equal(shape, y.ShapeAsNumpy())):
                raise ValueError("Expected symmetric temporal padding")
            padding.append(p)
        if code in (3, 9):
            w, b = tensor(op.Inputs(1)), tensor(op.Inputs(2))
            weights = model.Buffers(w.Buffer()).DataAsNumpy().view(np.int8)
            if (weights.size != np.prod(w.ShapeAsNumpy()) or np.any(weights == -128)
                    or np.any(w.Quantization().ZeroPointAsNumpy() != 0)):
                raise ValueError("Invalid symmetric INT8 weights")
            expected = x.Quantization().Scale(0) * w.Quantization().ScaleAsNumpy()
            if not np.allclose(b.Quantization().ScaleAsNumpy(), expected, atol=0, rtol=1e-5):
                raise ValueError("Invalid bias quantization")
        if code in (3, 1):
            opts = tflite.Conv2DOptions() if code == 3 else tflite.Pool2DOptions()
            table = op.BuiltinOptions()
            opts.Init(table.Bytes, table.Pos)
            if opts.Padding() != tflite.Padding.VALID or min(opts.StrideH(), opts.StrideW()) < 1:
                raise ValueError("Expected VALID convolution/pooling with positive strides")
            if code == 3:
                strides.append((opts.StrideH(), opts.StrideW()))
            else:
                if min(opts.FilterHeight(), opts.FilterWidth()) < 1:
                    raise ValueError("Invalid pooling dimensions")
                filters.append((opts.FilterHeight(), opts.FilterWidth()))
    if current != graph.Outputs(0):
        raise ValueError("Disconnected classifier output")
    return {
        "version": model.Version(), "magic": "TFL3",
        "buffer_count": model.BuffersLength(), "tensor_count": graph.TensorsLength(),
        "operator_count": graph.OperatorsLength(), "builtin_codes": codes,
        "conv_strides": strides, "pool_filters": filters,
        "temporal_padding": padding, "peak_adjacent_int8_bytes": peak,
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
    """Generate C++17 ``sensor_params.h`` containing normalization stats & geometry.

    Args:
        header_path: Destination header path (typically ``sensor_params.h``).
        arch_config: Pruned architecture metadata dict containing ``in_channels``,
            ``window_length``, and ``num_classes``.
        standardizer: Optional serialized ``ChannelStandardizer`` dict with
            ``mean`` and ``std`` lists fit strictly on training data. Falls back
            to identity normalization (``mean=0.0f``, ``std=1.0f``) if absent.
        class_names: Optional ordered class labels of length ``num_classes``.
        channel_names: Optional ordered channel names of length ``in_channels``.

    Returns:
        Metadata dictionary describing exported channel stats and shape constants.
    """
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
    header_path.write_text(content, encoding="utf-8")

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
) -> dict[str, Any]:
    """Generate C++17 ``test_sample.h`` with a golden IMU window & expected INT8 logits.

    Prefers direct ``ai_edge_litert`` execution of ``tflite_bytes`` so the
    exported ``kTestSampleInputInt8``, ``kTestSampleExpectedLogitsInt8``, and
    ``kTestSampleExpectedClass`` provide bit-for-bit parity against TFLM on device.
    Falls back cleanly to the PyTorch INT8 model if ``ai_edge_litert`` is absent.
    """
    window_ct = np.asarray(window_normalized, dtype=np.float32)
    if window_ct.ndim != 2:
        raise ValueError(f"Expected 2D IMU window (C, T), got shape {window_ct.shape}")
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

    expected_class = int(np.argmax(expected_logits_int8))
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
    logits_i8_str = ", ".join(str(v) for v in logits_int8_list)
    logits_f32_str = ", ".join(_format_cpp_float(v) for v in logits_fp32_list)

    content = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        '#include "sensor_params.h"\n\n'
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
    header_path.write_text(content, encoding="utf-8")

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
    }


def _resolve_fp32_folded_state(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    checkpoint: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Only export FP weights from the verified pre-quantization parent."""
    source = Path(checkpoint["extra"]["source_checkpoint"]).name
    if source not in checkpoint["provenance"]["parents"]:
        raise ValueError("Missing FP32 parent in quantization provenance")
    src_ckpt = artifact_mgr.load_checkpoint(source, map_location="cpu")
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


def _resolve_esp32_standardizer(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    extra: dict[str, Any],
    exp_dir: Path,
) -> dict[str, Any] | None:
    """Resolve train-split z-score standardizer without pulling stale stats when disabled."""
    if "standardizer" in extra:
        return extra["standardizer"]
    base_ckpt_name = str(
        cfg.get("stages", {}).get("train_base", {}).get("checkpoint_name", "base_fp32.pth")
    )
    base_ckpt_path = exp_dir / base_ckpt_name
    if base_ckpt_path.is_file():
        base_ckpt = artifact_mgr.load_checkpoint(base_ckpt_name, map_location="cpu")
        return base_ckpt.get("extra", {}).get("standardizer")
    return None


def _resolve_esp32_golden_sample(
    cfg: dict[str, Any],
    extra: dict[str, Any],
    arch_config: dict[str, Any],
    data_bundle: Any | None,
) -> tuple[np.ndarray, int, int, Sequence[str] | None]:
    """Resolve golden normalized ``(C, T)`` test window, label, index, and class names."""
    class_names = (
        list(data_bundle.class_names)
        if data_bundle is not None and hasattr(data_bundle, "class_names")
        else cfg.get("dataset", {}).get("class_names")
    )
    golden_meta = extra.get("golden_test_sample")
    if isinstance(golden_meta, dict) and "window" in golden_meta:
        return (
            np.asarray(golden_meta["window"], dtype=np.float32),
            int(golden_meta.get("label", 0)),
            int(golden_meta.get("index", 0)),
            class_names,
        )

    bundle = data_bundle
    if bundle is None:
        try:
            bundle = build_dataloaders(cfg)
        except (FileNotFoundError, ValueError, OSError):
            bundle = None

    if bundle is not None:
        class_names = getattr(bundle, "class_names", class_names)
        test_ds = bundle.datasets.get("test") if hasattr(bundle, "datasets") else None
        if test_ds is not None and len(test_ds) > 0:
            x0, y0 = test_ds[0]
            return (
                x0.detach().cpu().numpy().astype(np.float32),
                int(y0),
                0,
                class_names,
            )

    seed = int(cfg.get("experiment", {}).get("seed", 42))
    rng = np.random.default_rng(seed)
    c_in = int(arch_config["in_channels"])
    t_len = int(arch_config["window_length"])
    return rng.normal(0.0, 1.0, size=(c_in, t_len)).astype(np.float32), 0, 0, class_names


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
) -> dict[str, Any]:
    """Execute Stage 4 target-aware edge export (TFLM for ESP32 or ONNX for GPU SBC)."""
    stage_cfg = cfg["stages"]["export_edge"]
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_metrics(metrics_name)
            artifact_mgr.bind_run(cfg, data_bundle or build_dataloaders(cfg))
            name = stage_cfg["checkpoint_name"]
            artifact_mgr.load_checkpoint(name)
            if metrics.get("source_sha256") != file_sha256(artifact_mgr.checkpoint_path(name)):
                raise ValueError("Export provenance mismatch. Rerun Stage 4.")
            for filename, digest in metrics["artifact_sha256"].items():
                if file_sha256(artifact_mgr.experiment_dir / filename) != digest:
                    raise ValueError(f"Export provenance mismatch for {filename}")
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

    data_bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, data_bundle)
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
        "source_sha256": file_sha256(ckpt_path),
        "arch_config": arch_config,
    }

    if arch == "edge_vision_2d_cnn" or target_name == "gpu_sbc":
        if bool(stage_cfg.get("export_onnx", True)):
            opset = int(stage_cfg.get("onnx_opset", 17))
            fp32_folded_state = _resolve_fp32_folded_state(
                cfg=cfg,
                artifact_mgr=artifact_mgr,
                checkpoint=ckpt,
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
            if stage_cfg.get("export_tensorrt_qdq", False):
                export_metrics["onnx_tensorrt_qdq"] = export_vision_qdq_onnx(
                    arch_config=arch_config,
                    folded_state=folded_state,
                    quant_params=quant_params,
                    onnx_path=exp_dir / "model_int8_trt_qdq.onnx",
                    opset_version=opset,
                    tensorrt=True,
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
            magic = tflite_bytes[4:8].decode("ascii", errors="replace")
            if magic != "TFL3":
                raise RuntimeError(f"Generated .tflite invalid magic header: {magic!r}")
            fb_structure = verify_tflite_flatbuffer_structure(tflite_bytes)
            tflite_path.write_bytes(tflite_bytes)
            export_metrics["tflite"] = {
                "peak_adjacent_int8_bytes": fb_structure["peak_adjacent_int8_bytes"],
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

            standardizer_meta = _resolve_esp32_standardizer(
                cfg=cfg,
                artifact_mgr=artifact_mgr,
                extra=extra,
                exp_dir=exp_dir,
            )
            golden_window, golden_label, golden_index, class_names = (
                _resolve_esp32_golden_sample(
                    cfg=cfg,
                    extra=extra,
                    arch_config=arch_config,
                    data_bundle=data_bundle,
                )
            )
            sensor_params_info = generate_sensor_params_header(
                header_path=exp_dir / "sensor_params.h",
                arch_config=arch_config,
                standardizer=standardizer_meta,
                dataset_type=cfg["dataset"]["type"],
                sample_rate_hz=float(cfg["dataset"].get("sample_rate_hz", 100.0)),
                sensor_axes=cfg["dataset"].get("sensor_axes", [1, 2, 3]),
                class_names=class_names,
            )
            test_sample_info = generate_test_sample_header(
                header_path=exp_dir / "test_sample.h",
                window_normalized=golden_window,
                ground_truth_class=golden_label,
                sample_index=golden_index,
                tflite_bytes=tflite_bytes,
                int8_model=int8_model,
                quant_params=quant_params,
            )
            export_metrics["sensor_params"] = sensor_params_info
            export_metrics["test_sample"] = test_sample_info

        logger.info(
            "[Stage 4] Edge export complete | ONNX=%.2f KB | INT8 TFLite=%.2f KB | C array=%d bytes",
            export_metrics.get("onnx", {}).get("onnx_size_kb", 0.0),
            export_metrics.get("tflite", {}).get("tflite_size_kb", 0.0),
            export_metrics.get("c_array", {}).get("c_array_bytes", 0),
        )

    export_metrics["artifact_sha256"] = {
        Path(item[key]).name: file_sha256(Path(item[key]))
        for item in export_metrics.values() if isinstance(item, dict)
        for key in ("onnx_path", "tflite_path") if key in item
    }
    artifact_mgr.save_metrics(metrics_name, export_metrics)
    return export_metrics
