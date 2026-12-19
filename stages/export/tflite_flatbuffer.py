"""TFLite v3 (``TFL3``) INT8 FlatBuffer builder, structural verifier, and LiteRT parity checks."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import flatbuffers
import numpy as np
import tflite
import torch
import torch.nn as nn

from models.imu_net import compute_conv1d_output_length
from stages.export.integrity import ParityThresholds
from stages.export.quality import (
    ExportQualityError,
    enforce_quality,
    paired_quality,
    validate_probes,
)
from utils.artifacts import _validate_quant_params_dict


def _bias_codes(values, scale):
    bounds = np.finfo(np.float32)
    if not bounds.tiny <= scale <= float(bounds.max):
        raise ValueError("Invalid bias quantization scale")
    codes = np.rint(np.asarray(values, dtype=np.float64) / scale)
    limits = np.iinfo(np.int32)
    if not np.isfinite(codes).all() or np.any((codes < limits.min) | (codes > limits.max)):
        raise ValueError("INT32 bias overflow")
    return codes.astype(np.int32)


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


def _fb_create_operator_code(
    builder: flatbuffers.Builder,
    builtin_code: int,
    version: int = 1,
) -> int:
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
    """Serialize quantized INT8 ``IMUNet`` into a TFLite v3 (``TFL3``) FlatBuffer."""
    _validate_quant_params_dict(quant_params, arch_config)
    tfl_int32 = 2
    tfl_int8 = 9
    op_avg_pool_2d = 1
    op_conv_2d = 3
    op_fully_connected = 9
    op_reshape = 22
    opt_conv2d = 1
    opt_pool2d = 5
    opt_fc = 8
    opt_reshape = 17
    act_none = 0
    act_relu = 1
    act_relu6 = 3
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
            # Explicit symmetric PAD preserves PyTorch receptive field alignment.
            pads = np.array([[0, 0], [0, 0], [pad, pad], [0, 0]], dtype="<i4")
            pad_idx = add_tensor(
                f"blocks.{idx}.paddings",
                [4, 2],
                tfl_int32,
                add_buffer(pads.tobytes()),
                [1.0],
                [0],
            )
            padded = add_tensor(
                f"blocks.{idx}.padded",
                [1, 1, cur_len + 2 * pad, conv.in_channels],
                tfl_int8,
                0,
                [prev_scale],
                [prev_zp],
            )
            op_specs.append(
                {
                    "opcode_index": 4,
                    "inputs": [cur_tensor_idx, pad_idx],
                    "outputs": [padded],
                    "options_type": tflite.BuiltinOptions.PadOptions,
                }
            )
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
        bias_scale = prev_scale * w_scale
        bias_int32 = _bias_codes(bias_fp32, bias_scale)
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
    cls_bias_scale = prev_scale * cls_w_scale
    cls_bias_int32 = _bias_codes(cls_bias_fp32, cls_bias_scale)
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

    opcode_offsets = [
        _fb_create_operator_code(builder, op_conv_2d, 3),
        _fb_create_operator_code(builder, op_avg_pool_2d, 2),
        _fb_create_operator_code(builder, op_reshape),
        _fb_create_operator_code(builder, op_fully_connected, 4),
        _fb_create_operator_code(builder, tflite.BuiltinOperator.PAD, 2),
    ]
    opcodes_vec = _fb_create_offset_vec(builder, opcode_offsets)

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
    """Verify structural integrity of a serialized TFLite v3 (``TFL3``) FlatBuffer."""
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
        if (
            not t.ShapeLength()
            or np.any(t.ShapeAsNumpy() <= 0)
            or t.Buffer() >= model.BuffersLength()
        ):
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
        for activation in (x,y):
            q = activation.Quantization()
            if q.ScaleLength() != 1 or not -128 <= q.ZeroPoint(0) <= 127:
                raise ValueError("Invalid INT8 activation quantization")
        peak = max(peak, sum(math.prod(map(int,t.ShapeAsNumpy())) for t in (x,y)))
        if code in (34, 1, 22):
            for field in ("ScaleAsNumpy", "ZeroPointAsNumpy"):
                if not np.array_equal(
                    getattr(x.Quantization(), field)(), getattr(y.Quantization(), field)()
                ):
                    raise ValueError("PAD, pooling and reshape must preserve quantization")
        if code == tflite.BuiltinOperator.PAD:
            raw = model.Buffers(tensor(op.Inputs(1)).Buffer()).DataAsNumpy()
            pads = np.frombuffer(raw, dtype="<i4").reshape(4, 2)
            p = int(pads[2, 0])
            shape = x.ShapeAsNumpy().copy()
            shape[2] += 2 * p
            if (
                p <= 0
                or not np.array_equal(pads, [[0, 0], [0, 0], [p, p], [0, 0]])
                or not np.array_equal(shape, y.ShapeAsNumpy())
            ):
                raise ValueError("Expected symmetric temporal padding")
            padding.append(p)
        if code in (3, 9):
            w, b = tensor(op.Inputs(1)), tensor(op.Inputs(2))
            weights = model.Buffers(w.Buffer()).DataAsNumpy().view(np.int8)
            if (
                w.Type() != tflite.TensorType.INT8 or b.Type() != tflite.TensorType.INT32
                or weights.size != math.prod(map(int,w.ShapeAsNumpy()))
                or w.Quantization().ScaleLength() != (w.Shape(0) if code == 3 else 1)
                or w.Quantization().QuantizedDimension() != 0
                or b.Quantization().ScaleLength() != w.Quantization().ScaleLength()
                or np.any(b.Quantization().ZeroPointAsNumpy() != 0)
                or list(b.ShapeAsNumpy()) != [w.Shape(0)]
                or model.Buffers(b.Buffer()).DataLength() != 4 * w.Shape(0)
                or np.any(weights == -128)
                or np.any(w.Quantization().ZeroPointAsNumpy() != 0)
            ):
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
        "version": model.Version(),
        "magic": "TFL3",
        "buffer_count": model.BuffersLength(),
        "tensor_count": graph.TensorsLength(),
        "operator_count": graph.OperatorsLength(),
        "builtin_codes": codes,
        "conv_strides": strides,
        "pool_filters": filters,
        "temporal_padding": padding,
        "peak_adjacent_int8_bytes": peak,
    }


def verify_tflite_int8_parity(
    tflite_bytes: bytes,
    int8_model: nn.Module,
    *,
    eval_inputs: torch.Tensor | None = None,
    eval_labels: np.ndarray | None = None,
    thresholds: ParityThresholds | None = None,
) -> dict[str, Any]:
    """Check FlatBuffer structure and LiteRT numerical parity before persisting ``.tflite``."""
    fb_structure = verify_tflite_flatbuffer_structure(tflite_bytes)
    thr = thresholds or ParityThresholds()
    validate_probes(eval_inputs, eval_labels, int8_model.classifier.out_features, thr.eval_samples)
    if importlib.util.find_spec("ai_edge_litert") is None:
        return {
            **fb_structure,
            "litert_checked": False,
        }

    from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]

    interp = Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_s, in_zp = in_det["quantization"]
    out_s, out_zp = out_det["quantization"]
    if (
        in_det["dtype"] != np.int8
        or out_det["dtype"] != np.int8
        or not np.isfinite(in_s)
        or in_s <= 0
        or not np.isfinite(out_s)
        or out_s <= 0
    ):
        raise ValueError("Exported TFLite interpreter tensors must be INT8 with positive scales.")

    sample_x = eval_inputs[: thr.eval_samples].detach().cpu()
    was_training = int8_model.training
    try:
        int8_model.eval()
        with torch.no_grad():
            eager_logits = int8_model(sample_x).numpy()
    finally:
        int8_model.train(was_training)

    tfl_logits: list[np.ndarray] = []
    windows = sample_x.numpy().transpose(0, 2, 1)
    with np.errstate(over="raise", invalid="raise"):
        xq = np.clip(np.rint(windows / in_s) + in_zp, -128, 127).astype(np.int8)
    for win_q in xq:
        interp.set_tensor(in_det["index"], np.ascontiguousarray(win_q[None, None, :, :]))
        interp.invoke()
        yq = interp.get_tensor(out_det["index"]).astype(np.float32)
        tfl_logits.append((yq - float(out_zp)) * float(out_s))

    litert_arr = np.concatenate(tfl_logits, axis=0)
    if not np.isfinite(litert_arr).all() or not np.isfinite(eager_logits).all():
        raise ValueError("Non-finite output encountered during LiteRT export parity verification.")

    quality = paired_quality(eager_logits, litert_arr, eval_labels, step=float(out_s))
    enforce_quality(quality, thr)
    diff = np.abs(eager_logits - litert_arr)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())
    max_diff_steps = max_abs_diff / float(out_s)
    mean_diff_steps = mean_abs_diff / float(out_s)
    agreement_pct = float(
        100.0 * np.mean(eager_logits.argmax(axis=1) == litert_arr.argmax(axis=1))
    )

    if max_diff_steps > thr.tflite_max_diff_steps:
        raise ExportQualityError(
            f"TFLite INT8 parity failure: max_diff_steps={max_diff_steps:.3f} exceeds limit {thr.tflite_max_diff_steps:.3f}"
        )
    if mean_diff_steps > thr.tflite_max_mean_diff_steps:
        raise ExportQualityError(
            f"TFLite INT8 parity failure: mean_diff_steps={mean_diff_steps:.3f} exceeds limit {thr.tflite_max_mean_diff_steps:.3f}"
        )
    if thr.min_top1_agreement_pct is not None and agreement_pct < thr.min_top1_agreement_pct:
        raise ExportQualityError(
            f"TFLite INT8 parity failure: top-1 agreement {agreement_pct:.2f}% below {thr.min_top1_agreement_pct:.2f}%"
        )

    return {
        **fb_structure,
        "litert_checked": True,
        "validation_quality": quality,
        "litert_eval_samples": int(sample_x.shape[0]),
        "litert_max_abs_diff": max_abs_diff,
        "litert_max_diff_steps": max_diff_steps,
        "litert_mean_diff_steps": mean_diff_steps,
        "litert_top1_agreement_pct": agreement_pct,
    }
