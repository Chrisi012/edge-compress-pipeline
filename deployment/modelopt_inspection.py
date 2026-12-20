"""Diagnostic only. Inspect a pinned ModelOpt projection on the current GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deployment.evidence import sample_hash
from deployment.inference import ort_session, sha
from deployment.tensorrt_runner import (
    _ONNX_NODE,
    _QDQ,
    _dtype,
    _matches_compute,
    _matches_operands,
    build_serialized,
    cuda,
    execute,
    precision_report,
)


def _matches(layer, covered, arch):
    tags = _ONNX_NODE.findall(layer.get("Metadata", ""))
    if (
        sorted(t for t in tags if not _QDQ.fullmatch(t.split("/")[-1])) != covered
        or _ONNX_NODE.sub("", layer.get("Metadata", "")).strip()
        or not covered
    ):
        return False

    def geometry(before, after):
        return (
            layer["Inputs"][0].get("Dimensions") == before
            and layer["Outputs"][0].get("Dimensions") == after
        )

    channels, size = arch["in_channels"], arch["image_size"]
    for i, width in enumerate(arch["conv_channels"]):
        k, stride = arch["kernel_sizes"][i], arch["strides"][i]
        spatial = (size + stride - 1) // stride
        conv = f"/blocks.{i}/conv/Conv"
        if covered == sorted([conv, conv + "/BiasAdd", f"/blocks.{i}/act/Clip"]):
            if not arch["use_relu6"] or layer.get("Activation") != "CLIPPED_RELU":
                return False
            break
        channels, size = width, spatial
    else:
        classes = arch["num_classes"]
        if covered == ["/global_pool/GlobalAveragePool"]:
            return (
                _matches_compute(layer, ["GlobalAveragePool"])
                and _matches_operands(layer, False)
                and layer.get("PoolingType") == "AVERAGE"
                and layer.get("WindowSize") == [size, size]
                and layer.get("PrePadding") == layer.get("PostPadding") == [0, 0]
                and layer.get("Stride") == [1, 1]
                and geometry([1, channels, size, size], [1, channels, 1, 1])
            )
        if covered == ["/flatten/Flatten"]:
            return (
                layer.get("LayerType") == "NoOp"
                and layer.get("ParameterType", "NoOp") == "NoOp"
                and "PoolingType" not in layer
                and "Activation" not in layer
                and _matches_operands(layer, False)
                and geometry([1, classes, 1, 1], [1, classes])
            )
        if (
            covered != ["/classifier/Conv", "/classifier/Conv/BiasAdd"]
            or layer.get("Activation") != "NONE"
        ):
            return False
        width = classes
        size = spatial = k = stride = 1

    return (
        _matches_compute(
            layer, ["Conv"] if k == 1 and covered[0] == "/classifier/Conv" else ["Conv", "Clip"]
        )
        and _matches_operands(layer, True)
        and layer.get("HasResidual")
        == layer.get("HasDynamicBias")
        == layer.get("HasDynamicFilter")
        == 0
        and layer.get("HasBias") == layer.get("Groups") == 1
        and layer.get("Kernel") == [k, k]
        and layer.get("Stride") == [stride, stride]
        and layer.get("Dilation") == [1, 1]
        and layer.get("PrePadding") == layer.get("PostPadding") == [k // 2, k // 2]
        and layer.get("OutMaps") == width
        and layer.get("Weights", {}).get("Count") == channels * k * k * width
        and layer.get("Bias", {}).get("Count") == width
        and geometry([1, channels, size, size], [1, width, spatial, spatial])
    )


def inspect_projection(layers, expected, arch):
    # The strict deployment report is deliberately unchanged. Reconcile ownership
    # independently of fallback status, which can hide an unrecognized fusion.
    report = precision_report(layers, "int8", expected)
    by_name = {layer["Name"]: layer for layer in layers}
    if len(by_name) != len(layers):
        raise ValueError("Duplicate engine layer name")
    unknown = list(report["unresolved"])
    unresolved_types = []
    for row in report["layers"]:
        layer = by_name[row["name"]]
        row["fusion_reconciled"] = _matches(layer, row["covered"], arch)
        if not row["fusion_reconciled"]:
            unknown.append(row["name"])
        row["operands"] = dict(
            inputs=[_dtype(x) for x in row["input_formats"]],
            weights=_dtype(row["weight_type"]),
            bias=_dtype((row["bias"] or {}).get("Type")),
            outputs=[_dtype(x) for x in row["output_formats"]],
        )
        required = row["operands"]["inputs"] + row["operands"]["outputs"]
        if any(expected[n] == "Conv" for n in row["covered"]):
            required.extend([row["operands"]["weights"], row["operands"]["bias"]])
        required.extend(_dtype(layer[k]) for k in ("Precision", "ComputePrecision") if k in layer)
        if None in required or not row["fusion_reconciled"]:
            unresolved_types.append(row["name"])
    report["unreconciled"] = unknown
    report["unresolved_operand_types"] = unresolved_types
    report["deployment_qualified"] = False
    return report


def diagnose(directory, digest, samples):
    manifest = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise ValueError("Expected pinned ModelOpt manifest")
    meta = json.loads(manifest)
    layout = meta["tensorrt_layout"]
    graph = (directory / "modelopt_trt_qdq.onnx").read_bytes()
    if (
        meta["profile"] != "nvidia-modelopt-max"
        or hashlib.sha256(graph).hexdigest() != layout["graph_sha256"]
        or sha(directory / "modelopt_max_qdq.onnx") != layout["canonical_sha256"]
        or meta["graph_sha256"] != layout["canonical_sha256"]
        or samples.dtype != np.float32
        or len(samples) + 2 != layout["exact_ort_probes"]
        or sample_hash(samples) != layout["validation_sha256"]
    ):
        raise ValueError("Graph or validation input mismatch")
    session = ort_session(graph)
    reference = np.concatenate([session.run(None, {"image": x[None]})[0] for x in samples])
    if sample_hash(reference) != layout["validation_logits_sha256"]:
        raise ValueError("ORT validation logits changed")

    import tensorrt as trt
    from cuda.bindings import runtime

    logger = trt.Logger(trt.Logger.WARNING)
    plan = build_serialized(trt, logger, graph, "int8", 512, strong=True)
    rt = trt.Runtime(logger)
    engine = rt.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("Engine deserialization failed")
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    inspection = inspect_projection(layers, layout["expected_ops"], meta["arch_config"])
    actual, _ = execute(engine, trt, runtime, samples, 100, (None, None))
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid TensorRT logits")
    error = np.abs(actual.astype(float) - reference)
    props = cuda(runtime.cudaGetDeviceProperties(cuda(runtime.cudaGetDevice())))
    return dict(
        manifest_sha256=digest,
        graph_sha256=layout["graph_sha256"],
        plan_sha256=hashlib.sha256(bytes(plan)).hexdigest(),
        tensorrt=trt.__version__,
        device=bytes(props.name).split(b"\0")[0].decode(),
        strongly_typed=True,
        tf32=False,
        workspace_mib=512,
        samples=len(samples),
        inspection=inspection,
        inspector_layers=layers,
        ort_max_abs=float(error.max()),
        ort_mean_abs=float(error.mean()),
        disagreements=int((actual.argmax(1) != reference.argmax(1)).sum()),
        floating_output_contract="pending",
        deployment_qualified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--validation-npy", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(
        args.directory, args.manifest_sha256, np.load(args.validation_npy, allow_pickle=False)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
