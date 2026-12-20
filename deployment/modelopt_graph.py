"""Validate the static ModelOpt CNN graph independently of the scalar affine path."""

import numpy as np
import onnx
from onnx import numpy_helper


def separate_conv_bias(model):
    """Keep the original ModelOpt FP32 bias outside ORT's QDQ Conv bias projection."""
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    original = list(graph.node)
    del graph.node[:]
    for node in original:
        if node.op_type != "Conv":
            graph.node.append(node)
            continue
        if len(node.input) != 3 or node.input[2] not in initializers:
            raise ValueError(f"Missing constant convolution bias at {node.name}")
        bias = initializers[node.input[2]]
        if bias.data_type != onnx.TensorProto.FLOAT or len(bias.dims) != 1:
            raise ValueError(f"Expected FP32 channel bias at {node.name}")
        # NCHW broadcasting changes only the initializer shape, never its values.
        bias.dims[:] = [1, bias.dims[0], 1, 1]
        del node.input[2]
        output = node.output[0]
        node.output[0] = output + ".acc"
        graph.node.append(node)
        graph.node.append(
            onnx.helper.make_node(
                "Add", [node.output[0], bias.name], [output], name=node.name + "/BiasAdd"
            )
        )


def inspect_qdq(model, arch):
    """Trace paired Q/DQ inputs at every compute node, including global pooling."""
    onnx.checker.check_model(model)
    graph = model.graph
    nodes = {out: node for node in graph.node for out in node.output}
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)
        elif node.op_type == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]

    def require(source, kind):
        node = nodes.get(source)
        if node is None or node.op_type != kind or node.domain:
            raise ValueError(f"Expected {kind} at {source}")
        return node

    seen = set()
    scales = {}

    def pair(source, key, width=None):
        dq = require(source, "DequantizeLinear")
        q = require(dq.input[0], "QuantizeLinear")
        for node in (q, dq):
            if len(node.input) != 3 or node.output[0] in seen:
                raise ValueError(f"Missing or shared QDQ parameters at {key}")
            seen.add(node.output[0])
            scale, zero = (constants.get(k) for k in node.input[1:])
            if (
                scale is None
                or zero is None
                or scale.dtype != np.float32
                or zero.dtype != np.int8
                or zero.any()
                or zero.shape != scale.shape
                or not np.isfinite(scale).all()
                or (scale <= 0).any()
            ):
                raise ValueError(f"Invalid symmetric INT8 QDQ parameters at {key}")
            if width is None:
                if scale.ndim:
                    raise ValueError("Expected per-tensor activation")
            elif scale.shape != (width,) or not any(
                a.name == "axis" and a.i == 0 for a in node.attribute
            ):
                raise ValueError("Expected per-output-channel weights on axis 0")
            if key in scales and not np.array_equal(scale, scales[key]):
                raise ValueError(f"Mismatched Q/DQ scales at {key}")
            scales[key] = scale.tolist()
        return q.input[0]

    if (
        len(graph.output) != 1
        or graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
    ):
        raise ValueError("Expected floating-point logits")
    head = require(graph.output[0].name, "Gemm")
    if not any(a.name == "transB" and a.i == 1 for a in head.attribute):
        raise ValueError("Expected output-major classifier weights")

    def weighted(node, key, shape):
        weight = constants.get(pair(node.input[1], key + ".weight", shape[0]))
        if weight is None or weight.shape != shape or not np.isfinite(weight).all():
            raise ValueError("Incompatible FP32 weight initializer")
        return pair(node.input[0], key + ".input")

    widths = [arch["in_channels"], *arch["conv_channels"]]
    pooled = weighted(head, "classifier", (arch["num_classes"], widths[-1]))
    pool = require(require(pooled, "Flatten").input[0], "GlobalAveragePool")
    source = pair(pool.input[0], "global_pool.input")
    for i in reversed(range(len(widths) - 1)):
        activation = require(source, "Clip" if arch["use_relu6"] else "Relu")
        add = require(activation.input[0], "Add")
        conv = require(add.input[0], "Conv")
        bias = constants.get(add.input[1])
        if (
            len(conv.input) != 2
            or add.input[1] != f"blocks.{i}.conv.bias"
            or bias is None
            or bias.dtype != np.float32
            or bias.shape != (1, widths[i + 1], 1, 1)
            or not np.isfinite(bias).all()
        ):
            raise ValueError(f"Invalid explicit convolution bias at block {i}")
        k = arch["kernel_sizes"][i]
        source = weighted(conv, f"blocks.{i}.conv", (widths[i + 1], widths[i], k, k))
    if (
        len(graph.input) != 1
        or source != graph.input[0].name
        or len(seen) != sum(n.op_type in {"QuantizeLinear", "DequantizeLinear"} for n in graph.node)
    ):
        raise ValueError("Unexpected QDQ graph coverage")
    return scales
