"""Diagnostic only. Compare global and fixed full-field average pooling in a scratch directory."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx

from deployment.inference import predict, sha, verify
from deployment.tensorrt_runner import build_and_run


def fixed_pool(source, dest):
    model = onnx.load(source)
    inferred = onnx.shape_inference.infer_shapes(model).graph
    (node,) = [n for n in model.graph.node if n.op_type == "GlobalAveragePool"]
    info = next(x for x in inferred.value_info if x.name == node.input[0])
    dims = [int(d.dim_value) for d in info.type.tensor_type.shape.dim]
    if len(dims) != 4 or min(dims) <= 0:
        raise ValueError("Expected static NCHW global pooling")
    original = node.name
    node.op_type = "AveragePool"
    node.name = original.replace("GlobalAveragePool", "AveragePool")
    node.attribute.append(onnx.helper.make_attribute("kernel_shape", dims[2:]))
    onnx.checker.check_model(model)
    onnx.save(model, dest)
    return original, node.name, dims[2:]


def probe(root, output):
    meta = verify(root)
    key = meta["default"]
    if key not in {"int8", "compact_int8"} or root.resolve() in output.resolve().parents:
        raise ValueError("Use a signed vision bundle and a separate output directory")
    filename = meta["models"][key]
    samples = np.load(root / "samples.npy", allow_pickle=False)
    reference = np.stack(list(predict(root, meta, key, samples)))
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        shutil.copyfile(root / "samples.npy", scratch / "samples.npy")
        old, new, kernel = fixed_pool(root / filename, scratch / filename)
        ops = meta["compute_ops"][key]
        if ops.pop(old) != "GlobalAveragePool":
            raise ValueError("Stale graph inventory")
        ops[new] = "AveragePool"
        alternate = np.stack(list(predict(scratch, meta, key, samples)))
        if not np.isfinite(reference).all() or not np.array_equal(reference, alternate):
            raise ValueError("Pool rewrite changed ORT validation logits")
        result = build_and_run(scratch, meta, "int8", output, 100, 512)
        result.update(
            diagnostic_only=True,
            original_sha256=sha(root / filename),
            kernel=kernel,
            ort_max_abs=0.0,
        )
    (output / "probe.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.bundle, args.output)
