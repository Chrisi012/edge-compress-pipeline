"""Optional static ModelOpt layout for strongly typed TensorRT diagnostics."""

import copy

import numpy as np
import onnx
from onnx import helper, numpy_helper

from deployment.evidence import sample_hash
from deployment.inference import ort_session
from deployment.modelopt_graph import inspect_qdq
from models.deployment import compute_ops
from utils.artifacts import file_sha256

LAYOUT = "modelopt_trt_qdq.onnx"


def projection_layout(canonical, arch):
    """Commute scalar QDQ with Flatten and apply the same linear map at H=W=1."""
    inspect_qdq(canonical, arch)
    model = copy.deepcopy(canonical)
    graph = model.graph
    head = graph.node[-1]
    producers = {output: node for node in graph.node for output in node.output}
    params = {t.name: t for t in graph.initializer}
    if (
        head.op_type != "Gemm"
        or len(head.input) != 3
        or list(head.output) != [graph.output[0].name]
    ):
        raise ValueError("Expected terminal biased Gemm")
    attrs = {a.name: helper.get_attribute_value(a) for a in head.attribute}
    quant = producers[producers[head.input[0]].input[0]]
    weight_quant = producers[producers[head.input[1]].input[0]]
    flat = producers[quant.input[0]]
    pool = producers[flat.input[0]]
    weight = params[weight_quant.input[0]]
    bias = params[head.input[2]]
    classes, channels = arch["num_classes"], arch["conv_channels"][-1]
    shapes = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph.value_info
    dims = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in shapes}
    if (
        attrs.get("transA", 0) != 0
        or attrs.get("alpha", 1) != 1
        or attrs.get("beta", 1) != 1
        or any(a.name == "axis" and a.i != 1 for a in flat.attribute)
        or dims.get(pool.output[0]) != [1, channels, 1, 1]
        or list(bias.dims) != [classes]
        or not np.isfinite(numpy_helper.to_array(bias)).all()
        or any(t.data_type != onnx.TensorProto.FLOAT for t in (bias, weight))
        or any(
            sum(list(n.input).count(key) for n in graph.node) != 1
            for key in (flat.output[0], weight.name, bias.name)
        )
    ):
        raise ValueError("Unsupported classifier geometry or arithmetic")

    # inspect_qdq proves output-major weights on axis zero and scalar activation scales.
    # Preserve the PR #21 FP32 bias as a separate broadcast Add, including at the head.
    quant.input[0] = pool.output[0]
    weight.dims[:] = [classes, channels, 1, 1]
    bias.dims[:] = [1, classes, 1, 1]
    graph.node.remove(flat)
    graph.node.remove(head)
    graph.node.extend(
        [
            helper.make_node(
                "Conv", list(head.input[:2]), ["fc"], name="/classifier/Conv", kernel_shape=[1, 1]
            ),
            helper.make_node(
                "Add", ["fc", bias.name], ["fc_bias"], name="/classifier/Conv/BiasAdd"
            ),
            helper.make_node("Flatten", ["fc_bias"], list(head.output), axis=1, name=flat.name),
        ]
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def export_layout(source, arch, probes, reference):
    path = source.with_name(LAYOUT)
    model = projection_layout(onnx.load(source, load_external_data=False), arch)
    onnx.save(model, path)
    session = ort_session(str(path))
    actual = np.concatenate([session.run(None, {"image": x[None]})[0] for x in probes])
    if not np.isfinite(actual).all() or not np.array_equal(actual, reference):
        raise ValueError("TensorRT layout changed ORT logits")
    return dict(
        graph_sha256=file_sha256(path),
        graph_bytes=path.stat().st_size,
        canonical_sha256=file_sha256(source),
        exact_ort_probes=len(actual),
        validation_sha256=sample_hash(probes[:-2]),
        validation_logits_sha256=sample_hash(actual[:-2]),
        expected_ops={**compute_ops(path), model.graph.node[-1].name: "Flatten"},
        deployment_qualified=False,
    )
