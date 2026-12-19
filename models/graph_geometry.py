"""Cross-check deployment operator geometry against the verified pruned checkpoint."""

import math
from pathlib import Path

import onnx
import tflite


def _onnx_layers(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    shapes = {t.name: tuple(t.dims) for t in graph.initializer}
    for v in (*graph.input, *graph.value_info, *graph.output):
        shapes[v.name] = tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
    layers = []
    for node in graph.node:
        if node.op_type not in {"Conv", "Gemm"}:
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("group", 1) != 1 or (node.op_type == "Gemm" and attrs.get("transB") != 1):
            raise ValueError("Unexpected deployment operator geometry")
        layers.append(
            (shapes[node.input[1]], tuple(attrs.get("strides", ())), shapes[node.output[0]])
        )
    return shapes[graph.input[0].name], layers


def _tflite_layers(path):
    model = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)

    def shape(index):
        return tuple(map(int, graph.Tensors(index).ShapeAsNumpy()))

    def temporal(dims):
        batch, height, length, channels = dims
        if height != 1:
            raise ValueError("Expected temporal tensors")
        return batch, channels, length

    layers = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code == tflite.BuiltinOperator.CONV_2D:
            options = tflite.Conv2DOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            layers.append(
                (
                    temporal(shape(op.Inputs(1))),
                    (options.StrideW(),),
                    temporal(shape(op.Outputs(0))),
                )
            )
        elif code == tflite.BuiltinOperator.FULLY_CONNECTED:
            layers.append((shape(op.Inputs(1)), (), shape(op.Outputs(0))))
    return temporal(shape(graph.Inputs(0))), layers


def verify_geometry(path: Path, arch, input_shape, profile):
    """Match shapes, strides, MACs and folded INT8 weight + INT32 bias storage."""
    actual, layers = (_onnx_layers if path.suffix == ".onnx" else _tflite_layers)(path)
    dims = len(input_shape) - 2
    prev = arch["in_channels"]
    spatial = tuple(input_shape[2:])
    expected = []
    for width, k, stride in zip(
        arch["conv_channels"], arch["kernel_sizes"], arch["strides"], strict=True
    ):
        spatial = tuple((n + 2 * (k // 2) - k) // stride + 1 for n in spatial)
        expected.append(((width, prev, *((k,) * dims)), (stride,) * dims, (1, width, *spatial)))
        prev = width
    expected.append(((arch["num_classes"], prev), (), (1, arch["num_classes"])))
    if actual != tuple(input_shape) or layers != expected:
        raise ValueError(f"Export provenance mismatch: graph geometry for {path.name}")
    macs = sum(math.prod(weight) * math.prod(out[2:]) for weight, _, out in layers)
    folded = sum(math.prod(weight) + 4 * weight[0] for weight, _, _ in layers)
    if macs != profile.total_macs or folded != profile.weight_bytes_int8_est:
        raise ValueError("Export provenance mismatch: deployment MACs or folded weights")
