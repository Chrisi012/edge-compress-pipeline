"""Lossless folding of static weight QuantizeLinear nodes in scalar QDQ graphs."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def compact_qdq(source: Path, destination: Path, validation=None) -> dict:
    model = onnx.load(source)
    graph = model.graph
    arrays = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    folded = 0
    for node in list(graph.node):
        if node.op_type == "Identity" and node.input[0] in arrays:
            arrays[node.output[0]] = arrays[node.input[0]]
        elif node.op_type == "Constant":
            arrays[node.output[0]] = onnx.numpy_helper.to_array(node.attribute[0].t)
        elif node.op_type == "QuantizeLinear" and node.input[0] in arrays:
            weight, scale, zero = (arrays[n] for n in node.input)
            if scale.size != 1 or zero.dtype != np.int8 or zero.size != 1 or scale.item() <= 0:
                raise ValueError("Compact export requires scalar INT8 weight quantization")
            codes = np.clip(np.rint(weight / scale) + zero, -128, 127).astype(np.int8)
            graph.initializer.append(onnx.numpy_helper.from_array(codes, node.output[0]))
            graph.node.remove(node)
            folded += 1
    used = {name for node in graph.node for name in node.input}
    for tensor in list(graph.initializer):
        if tensor.name not in used:
            graph.initializer.remove(tensor)
    if not folded:
        raise ValueError("No constant weights found for QDQ compaction")
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = [
        ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
        for blob in (str(source), model.SerializeToString())
    ]
    meta = sessions[0].get_inputs()[0]
    rng = np.random.default_rng(42)
    probes = [rng.normal(0, scale, meta.shape).astype(np.float32) for scale in (0, 1, 4)]
    if validation is not None:
        probes.extend(x[None] for x in validation)
    for x in probes:
        a, b = [session.run(None, {meta.name: x})[0] for session in sessions]
        if not np.isfinite(b).all() or not np.array_equal(a, b):
            raise ValueError("Compact ONNX changed reference logits")
    onnx.save(model, destination)
    return dict(
        onnx_path=str(destination),
        onnx_size_bytes=destination.stat().st_size,
        original_bytes=source.stat().st_size,
        folded_weights=folded,
        verified_runtime="onnxruntime_cpu",
        parity_probes=len(probes),
    )
