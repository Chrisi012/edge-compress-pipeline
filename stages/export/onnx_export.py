"""ONNX FP32/FP16/QDQ wrappers and transactional ORT parity exporters."""

from __future__ import annotations

import copy
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
from torch.ao.quantization import (
    FakeQuantize,
    MovingAverageMinMaxObserver,
    PerChannelMinMaxObserver,
)

from deployment.inference import ort_session
from models.compact_qdq import compact_qdq
from models.imu_net import compute_conv1d_output_length
from stages.export.integrity import ParityThresholds
from stages.export.quality import (
    ParityAudit,
    paired_quality,
    validate_probes,
)
from utils.artifacts import _validate_quant_params_dict, atomic_output_path
from utils.reproducibility import make_torch_generator


def _make_frozen_fake_quant(
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
    qscheme: torch.qscheme,
) -> FakeQuantize:
    """Create a frozen ``FakeQuantize`` node initialized with exact QParams."""
    if (type(scale) not in (int,float) or not np.finfo(np.float32).tiny <= scale <= float(np.finfo(np.float32).max)
            or type(zero_point) is not int or not quant_min <= zero_point <= quant_max):
        raise ValueError("Invalid fake quantization scale or zero point")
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
    fq.scale.fill_(float(scale))
    fq.zero_point.fill_(int(zero_point))
    # ONNX per-tensor QDQ requires scalars for ORT's fused quantized pool.
    fq.scale = fq.scale.reshape(())
    fq.zero_point = fq.zero_point.reshape(())
    return fq


def _accumulator_bias(bias, input_scale, weight_scale):
    """Project FP32 Conv bias onto the INT32 accumulator grid, once per output."""
    x = torch.as_tensor(input_scale, device=bias.device, dtype=torch.float64)
    w = torch.as_tensor(weight_scale, device=bias.device, dtype=torch.float64)
    if bias.ndim != 1 or not bias.numel() or x.ndim or (w.ndim and w.shape != bias.shape):
        raise ValueError("Expected scalar input and scalar or per-output-channel weight scales")
    step = x * w
    bounds = torch.finfo(torch.float32)
    for scale in (x, w, step):
        if not ((scale >= bounds.tiny) & (scale <= bounds.max)).all():
            raise ValueError("Invalid convolution bias scale")
    # Round ties to even in double precision before checking the signed limits.
    codes = torch.round(bias.double() / step)
    limits = torch.iinfo(torch.int32)
    if not ((codes >= limits.min) & (codes <= limits.max)).all():
        raise ValueError("INT32 convolution bias overflow")
    result = (codes * step).float()
    if not torch.isfinite(result).all() or not torch.equal(torch.round(result.double() / step), codes):
        raise ValueError("INT32 convolution bias cannot round-trip through FP32")
    return result


@torch.no_grad()
def _align_conv_bias(model):
    scale = model.in_fq.scale
    for block in model.blocks:
        # Signed conversion changes the input grid. Never round the affine result twice.
        if block.original_bias.shape != block.conv.bias.shape:
            raise ValueError("Expected one convolution bias per output channel")
        block.conv.bias.copy_(_accumulator_bias(block.original_bias, scale, block.weight_fq.scale))
        scale = block.act_fq.scale


def _conv_weight_fq(scale, zero_point, channels):
    if not isinstance(scale, (list, tuple)):
        return _make_frozen_fake_quant(
            scale, zero_point, -128, 127, torch.qint8, torch.per_tensor_symmetric
        )
    if len(scale) != channels or zero_point != 0:
        raise ValueError("Invalid per-channel convolution weight grid")
    fq = FakeQuantize(
        observer=PerChannelMinMaxObserver, ch_axis=0, dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric, quant_min=-128, quant_max=127,
    )
    fq.disable_observer()
    fq.scale = torch.tensor(scale, dtype=torch.float32)
    fq.zero_point = torch.zeros(channels, dtype=torch.int32)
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
        weight_scale: float | list[float],
        weight_zero_point: int,
        output_scale: float,
        output_zero_point: int,
    ) -> None:
        super().__init__()
        self.weight_fq = _conv_weight_fq(weight_scale, weight_zero_point, out_channels)
        self.register_buffer("original_bias", bias.detach().clone(), persistent=False)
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
        # Eager Conv requantizes before ReLU6; preserve the same quantized grid.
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
        _validate_quant_params_dict(quant_params, arch_config, allow_channel_weights=True)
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
                    weight_scale=b_meta["weight_scale"],
                    weight_zero_point=int(b_meta["weight_zero_point"]),
                    output_scale=float(b_meta["output_scale"]),
                    output_zero_point=int(b_meta["output_zero_point"]),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        _align_conv_bias(self)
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
        x = self.blocks[-1].act_fq(self.global_pool(x))
        x = self.flatten(x)
        w_q = self.cls_weight_fq(self.classifier.weight)
        logits = nn.functional.linear(x, w_q, self.classifier.bias)
        return self.cls_out_fq(logits)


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
        weight_scale: float | list[float],
        weight_zero_point: int,
        output_scale: float,
        output_zero_point: int,
    ) -> None:
        super().__init__()
        self.weight_fq = _conv_weight_fq(weight_scale, weight_zero_point, out_channels)
        self.register_buffer("original_bias", bias.detach().clone(), persistent=False)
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
        _validate_quant_params_dict(quant_params, arch_config, allow_channel_weights=True)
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
                    weight_scale=b_meta["weight_scale"],
                    weight_zero_point=int(b_meta["weight_zero_point"]),
                    output_scale=float(b_meta["output_scale"]),
                    output_zero_point=int(b_meta["output_zero_point"]),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        _align_conv_bias(self)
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


def _signed_activation(affine: FakeQuantize) -> FakeQuantize:
    """Cover both calibrated affine endpoints with a zero-centered INT8 grid."""
    zp = int(affine.zero_point.item())
    radius = max(zp, 255 - zp) * float(affine.scale.item())
    return _make_frozen_fake_quant(
        radius / 127, 0, -128, 127, torch.qint8, torch.per_tensor_symmetric
    )


def use_signed_activations(model):
    model.in_fq = _signed_activation(model.in_fq)
    model.cls_out_fq = _signed_activation(model.cls_out_fq)
    for block in model.blocks:
        block.act_fq = _signed_activation(block.act_fq)
    _align_conv_bias(model)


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
            if len(node.input) != 3:
                raise ValueError("Missing signed QDQ constants")
            scale = constants.get(node.input[1])
            zp = constants.get(node.input[2]) if len(node.input) == 3 else None
            if (
                zp is None
                or zp.dtype != np.int8
                or np.any(zp != 0)
                or zp.size != 1
                or scale is None
                or scale.size != 1
                or scale.dtype != np.float32
                or not np.isfinite(scale).all()
                or np.any(scale <= 0)
            ):
                raise ValueError(f"Invalid symmetric INT8 QDQ parameters at {node.name}")
    if len(seen) != 2:
        raise ValueError("Missing signed QDQ operators")


def _build_probe_batch(
    single_shape: tuple[int, ...],
    *,
    eval_inputs: torch.Tensor | None,
    seed: int,
    max_samples: int,
) -> torch.Tensor:
    """Combine up to ``max_samples`` real samples with a seeded deterministic probe."""
    gen = make_torch_generator(seed)
    probe = torch.randn(single_shape, generator=gen, dtype=torch.float32)
    if tuple(eval_inputs.shape[1:]) != single_shape[1:]:
        raise ValueError("Wrong validation input shape")
    real_slice = eval_inputs[:max_samples].detach().cpu().to(torch.float32)
    return torch.cat([real_slice, torch.zeros_like(probe), probe], dim=0)


def _evaluate_ort_parity(
    onnx_path: Path,
    *,
    input_name: str,
    ref_model: nn.Module,
    probes: torch.Tensor,
    num_classes: int,
    fp16_input: bool = False,
    eager_logits=None,
    eager_step=None,
    eval_labels: np.ndarray | None,
    thresholds: ParityThresholds,
    step: float | None = None,
    audit: ParityAudit,
    filename: str,
) -> tuple[float, tuple[int, ...], np.dtype[Any], dict]:
    """Run ORT sample-by-sample against ``ref_model`` and return max abs diff."""
    if eval_labels is None or probes is None or len(probes) != len(eval_labels) + 2:
        raise ValueError("Incomplete ONNX validation evidence")
    references, outputs = [], []
    session = ort_session(str(onnx_path))
    max_abs_diff = 0.0
    out_shape: tuple[int, ...] = ()
    out_dtype: np.dtype[Any] = np.dtype(np.float32)
    expected_shape = (1, num_classes)

    with torch.no_grad():
        for i in range(int(probes.shape[0])):
            sample_fp32 = probes[i : i + 1]
            feed_arr = (
                sample_fp32.half().numpy() if fp16_input else sample_fp32.numpy()
            )
            if not np.isfinite(feed_arr).all():
                raise ValueError("Non-finite ONNX input")
            ort_out = session.run(None, {input_name: feed_arr})[0]
            out_shape = tuple(int(d) for d in ort_out.shape)
            out_dtype = ort_out.dtype
            if out_shape != expected_shape:
                raise ValueError(
                    f"ONNX output shape mismatch at {onnx_path}: got {out_shape}, expected {expected_shape}"
                )
            if not np.isfinite(ort_out).all():
                raise ValueError(f"Non-finite ORT output detected for {onnx_path}")
            ref_out = ref_model(sample_fp32).numpy()
            if not np.isfinite(ref_out).all():
                raise ValueError(f"Non-finite PyTorch reference output detected for {onnx_path}")
            references.append(ref_out)
            outputs.append(ort_out)
            diff = float(np.max(np.abs(ort_out.astype(np.float32) - ref_out)))
            if not math.isfinite(diff):
                raise ValueError(f"Non-finite ONNX output delta at {onnx_path}")
            max_abs_diff = max(max_abs_diff, diff)

    n = len(eval_labels)
    wrapper = np.concatenate(references[:n])
    graph = np.concatenate(outputs[:n])
    quality = paired_quality(wrapper, graph, eval_labels, step=step)
    audit.compare(filename, "wrapper_to_graph", quality, thresholds, floating=step is None)
    if step is not None:
        if eager_logits is None or eager_step is None:
            raise ValueError("Missing eager INT8 parity evidence")
        quality = {"wrapper_to_graph": quality}
        for leg, candidate in (("eager_to_wrapper", wrapper), ("eager_to_graph", graph)):
            result = paired_quality(eager_logits, candidate, eval_labels, step=eager_step)
            result["max_diff_graph_steps"] = result["max_abs_diff"] / step
            audit.compare(filename, leg, result, thresholds, conversion=True)
            quality[leg] = result
    return max_abs_diff, out_shape, out_dtype, quality


def export_onnx_qdq(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    quant_params: dict[str, Any],
    onnx_path: Path,
    opset_version: int = 17,
    *,
    eager_logits: np.ndarray,
    eval_inputs: torch.Tensor | None = None,
    eval_labels: np.ndarray | None = None,
    seed: int = 0,
    thresholds: ParityThresholds | None = None,
    _audit: ParityAudit | None = None,
) -> dict[str, Any]:
    """Export static ``(1, C_in, T)`` QDQ ONNX atomically and enforce ORT parity."""
    thr = thresholds or ParityThresholds()
    audit = _audit or ParityAudit()
    qdq_model = FoldedQDQIMUNet(arch_config, folded_state, quant_params).cpu().eval()
    in_channels = int(arch_config["in_channels"])
    window_len = int(arch_config["window_length"])
    num_classes = int(arch_config["num_classes"])
    validate_probes(eval_inputs, eval_labels, num_classes, thr.eval_samples)
    probes = _build_probe_batch(
        (1, in_channels, window_len),
        eval_inputs=eval_inputs,
        seed=seed,
        max_samples=thr.eval_samples,
    )
    dummy_input = probes[-1:]

    with atomic_output_path(onnx_path) as tmp_onnx:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                copy.deepcopy(qdq_model),
                dummy_input,
                str(tmp_onnx),
                opset_version=int(opset_version),
                dynamo=False,
                do_constant_folding=True,
                input_names=["imu_window"],
                output_names=["logits"],
            )

        onnx_model = onnx.load(str(tmp_onnx))
        onnx.checker.check_model(onnx_model)
        op_types = sorted({node.op_type for node in onnx_model.graph.node})
        if "BatchNormalization" in op_types:
            raise RuntimeError(f"Unfolded BatchNormalization found in {onnx_path}")
        if "QuantizeLinear" not in op_types or "DequantizeLinear" not in op_types:
            raise ValueError(f"Missing QDQ operators in {onnx_path}: {op_types}")

        max_abs_diff, out_shape, _, quality = _evaluate_ort_parity(
            tmp_onnx,
            input_name="imu_window",
            ref_model=qdq_model,
            probes=probes,
            eval_labels=eval_labels,
            thresholds=thr, audit=audit, filename=onnx_path.name,
            num_classes=num_classes,
            fp16_input=False,
            eager_logits=eager_logits,
            eager_step=quant_params["classifier"]["output_scale"],
            step=float(qdq_model.cls_out_fq.scale.item()),
        )
        output_step = float(qdq_model.cls_out_fq.scale.item())
        max_diff_steps = max_abs_diff / output_step
        audit.limit(onnx_path.name, "wrapper_to_graph", "max_probe_diff_steps",
                    max_diff_steps, thr.onnx_qdq_max_diff_steps)
        audit.finish_artifact(onnx_path)

    return {
        "output_step": output_step,
        "ort_max_diff_steps": max_diff_steps,
        "onnx_path": str(onnx_path),
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_shape": list(out_shape),
        "ort_max_abs_diff": max_abs_diff,
        "validation_quality": quality["wrapper_to_graph"],
        "comparisons": quality,
        "activation_scales": [float(fq.scale.item()) for fq in
                              (qdq_model.in_fq, *(b.act_fq for b in qdq_model.blocks), qdq_model.cls_out_fq)],
        "ort_graph_optimization": "ORT_ENABLE_BASIC",
        "eval_probes": int(probes.shape[0]),
        "checker_passed": True,
    }


def export_vision_fp_onnx(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    onnx_path: Path,
    fp16: bool = False,
    opset_version: int = 17,
    *,
    eval_inputs: torch.Tensor | None = None,
    eval_labels: np.ndarray | None = None,
    seed: int = 0,
    thresholds: ParityThresholds | None = None,
    _audit: ParityAudit | None = None,
) -> dict[str, Any]:
    """Export static ``(1, C_in, H, W)`` BN-folded FP32 or FP16 ONNX atomically."""
    thr = thresholds or ParityThresholds()
    audit = _audit or ParityAudit()
    ref_model = FoldedFP32VisionNet(arch_config, folded_state).cpu().eval()
    in_ch = int(arch_config["in_channels"])
    img_sz = int(arch_config["image_size"])
    num_classes = int(arch_config["num_classes"])
    validate_probes(eval_inputs, eval_labels, num_classes, thr.eval_samples)
    probes = _build_probe_batch(
        (1, in_ch, img_sz, img_sz),
        eval_inputs=eval_inputs,
        seed=seed,
        max_samples=thr.eval_samples,
    )
    dummy_fp32 = probes[-1:]

    if fp16:
        export_model: nn.Module = FoldedFP32VisionNet(arch_config, folded_state).cpu().eval().half()
        dummy_export = dummy_fp32.half()
    else:
        export_model = copy.deepcopy(ref_model)
        dummy_export = dummy_fp32

    with atomic_output_path(onnx_path) as tmp_onnx:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                export_model,
                dummy_export,
                str(tmp_onnx),
                opset_version=int(opset_version),
                dynamo=False,
                do_constant_folding=True,
                input_names=["image"],
                output_names=["logits"],
            )

        onnx_model = onnx.load(str(tmp_onnx))
        onnx.checker.check_model(onnx_model)
        op_types = sorted({node.op_type for node in onnx_model.graph.node})
        if "BatchNormalization" in op_types:
            raise RuntimeError(f"Unfolded BatchNormalization found in {onnx_path}")

        max_abs_diff, out_shape, out_dtype, quality = _evaluate_ort_parity(
            tmp_onnx,
            input_name="image",
            ref_model=ref_model,
            probes=probes,
            eval_labels=eval_labels,
            thresholds=thr, audit=audit, filename=onnx_path.name,
            num_classes=num_classes,
            fp16_input=fp16,
        )
        limit = thr.onnx_fp16_max_abs_diff if fp16 else thr.onnx_fp32_max_abs_diff
        audit.limit(onnx_path.name, "wrapper_to_graph", "max_probe_abs_diff", max_abs_diff, limit)
        audit.finish_artifact(onnx_path)

    return {
        "onnx_path": str(onnx_path),
        "precision": "fp16" if fp16 else "fp32",
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_dtype": str(out_dtype),
        "ort_output_shape": list(out_shape),
        "ort_max_abs_diff": max_abs_diff,
        "validation_quality": quality,
        "eval_probes": int(probes.shape[0]),
        "checker_passed": True,
    }


def export_vision_qdq_onnx(
    arch_config: dict[str, Any],
    folded_state: dict[str, torch.Tensor],
    quant_params: dict[str, Any],
    onnx_path: Path,
    opset_version: int = 17,
    *,
    eager_logits: np.ndarray,
    compact_source: Path | None = None,
    tensorrt: bool = False,
    eval_inputs: torch.Tensor | None = None,
    eval_labels: np.ndarray | None = None,
    seed: int = 0,
    thresholds: ParityThresholds | None = None,
    _audit: ParityAudit | None = None,
) -> dict[str, Any]:
    """Export eager affine QDQ or symmetric TensorRT candidate ONNX atomically."""
    thr = thresholds or ParityThresholds()
    audit = _audit or ParityAudit()
    qdq_model = FoldedQDQVisionNet(arch_config, folded_state, quant_params).cpu()
    if tensorrt:
        use_signed_activations(qdq_model)
    qdq_model.eval()

    in_ch = int(arch_config["in_channels"])
    img_sz = int(arch_config["image_size"])
    num_classes = int(arch_config["num_classes"])
    validate_probes(eval_inputs, eval_labels, num_classes, thr.eval_samples)
    probes = _build_probe_batch(
        (1, in_ch, img_sz, img_sz),
        eval_inputs=eval_inputs,
        seed=seed,
        max_samples=thr.eval_samples,
    )
    dummy_input = probes[-1:]

    with atomic_output_path(onnx_path) as tmp_onnx:
        compact_info = {}
        if compact_source is not None:
            compact_info = compact_qdq(compact_source, tmp_onnx, eval_inputs.cpu().numpy())
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                torch.onnx.export(
                    copy.deepcopy(qdq_model),
                    dummy_input,
                    str(tmp_onnx),
                    opset_version=int(opset_version),
                    dynamo=False,
                    do_constant_folding=True,
                    input_names=["image"],
                    output_names=["logits"],
                )

        onnx_model = onnx.load(str(tmp_onnx))
        onnx.checker.check_model(onnx_model)
        op_types = sorted({node.op_type for node in onnx_model.graph.node})
        if "BatchNormalization" in op_types:
            raise RuntimeError(f"Unfolded BatchNormalization found in {onnx_path}")
        if "QuantizeLinear" not in op_types or "DequantizeLinear" not in op_types:
            raise ValueError(f"Missing QDQ operators in {onnx_path}: {op_types}")

        if tensorrt:
            _check_signed_qdq(onnx_model)

        max_abs_diff, out_shape, out_dtype, quality = _evaluate_ort_parity(
            tmp_onnx,
            input_name="image",
            ref_model=qdq_model,
            probes=probes,
            eval_labels=eval_labels,
            thresholds=thr, audit=audit, filename=onnx_path.name,
            num_classes=num_classes,
            fp16_input=False,
            eager_logits=eager_logits,
            eager_step=quant_params["classifier"]["output_scale"],
            step=float(qdq_model.cls_out_fq.scale.item()),
        )
        output_step = float(qdq_model.cls_out_fq.scale.item())
        max_diff_steps = max_abs_diff / output_step
        audit.limit(onnx_path.name, "wrapper_to_graph", "max_probe_diff_steps",
                    max_diff_steps, thr.onnx_qdq_max_diff_steps)
        audit.finish_artifact(onnx_path)

    return {
        "output_step": output_step,
        "ort_max_diff_steps": max_diff_steps,
        **compact_info,
        "onnx_path": str(onnx_path),
        "precision": "int8_qdq",
        "profile": "tensorrt_symmetric" if tensorrt else "ort_affine",
        "verified_runtime": "onnxruntime_cpu",
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_size_kb": onnx_path.stat().st_size / 1024.0,
        "opset_version": int(opset_version),
        "op_types": op_types,
        "ort_output_dtype": str(out_dtype),
        "ort_output_shape": list(out_shape),
        "ort_max_abs_diff": max_abs_diff,
        "validation_quality": quality["wrapper_to_graph"],
        "comparisons": quality,
        "activation_scales": [float(fq.scale.item()) for fq in
                              (qdq_model.in_fq, *(b.act_fq for b in qdq_model.blocks), qdq_model.cls_out_fq)],
        "ort_graph_optimization": "ORT_ENABLE_BASIC",
        "eval_probes": int(probes.shape[0]),
        "checker_passed": True,
    }
