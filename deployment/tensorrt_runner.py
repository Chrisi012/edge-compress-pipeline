"""Build on the deployment GPU. Verify batch-one TensorRT against matching ORT graphs."""

import argparse
import json
import platform
import re
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

if __package__:
    from .evidence import EVIDENCE_KINDS, sample_hash, seal, strict_json
    from .inference import predict, sha, verify
else:
    from evidence import EVIDENCE_KINDS, sample_hash, seal, strict_json
    from inference import predict, sha, verify


def _dtype(value):
    if not isinstance(value, str) or re.search(r"\b(?:unknown|mixed|unresolved)\b", value, re.I):
        return None
    aliases = {"half": "fp16", "float16": "fp16", "float": "fp32", "float32": "fp32"}
    tokens = re.findall(
        r"\b(?:int8|half|fp16|float16|fp32|float32|float|bf16|int32|int4|fp8)\b", str(value), re.I
    )
    types = {aliases.get(t.lower(), t.lower()) for t in tokens}
    return types.pop() if len(types) == 1 else None


_ONNX_NODE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
_QDQ = re.compile(r"(?:Dequantize|Quantize)Linear(?:_\d+)?")
_TRANSPORT = {"reformat", "noop", "shuffle", "constant"}
_WEIGHTED = {"Conv", "Gemm", "MatMul"}


def _matches_compute(layer, ops):
    """Recognize only compute families and fusions produced by the supported graphs."""
    kinds = {str(layer.get("LayerType", "")).lower()}
    if "ParameterType" in layer:
        kinds.add(str(layer["ParameterType"]).lower())
    activation = str(layer.get("Activation", "")).upper()
    if "PoolingType" in layer and not any(op.endswith("Pool") for op in ops):
        return False
    if "Clip" in ops:
        if activation and activation not in {"CLIP", "CLIPPED_RELU"}:
            return False
    elif activation not in {"", "NONE", "IDENTITY"}:
        return False

    if ops == ["Clip"]:
        return kinds <= {"activation", "clip"}
    if ops == ["Conv"] or sorted(ops) == ["Clip", "Conv"]:
        return kinds <= {"convolution", "caskconvolution", "conv"}
    if ops in (["Gemm"], ["MatMul"]):
        return kinds <= {"gemm", "caskgemm", "matmul", "matrixmultiply", "fullyconnected"}
    if len(ops) == 1 and ops[0] in {"GlobalAveragePool", "AveragePool", "MaxPool"}:
        pooling = "MAX" if ops[0] == "MaxPool" else "AVERAGE"
        return kinds <= {"pooling", "caskpooling", ops[0].lower()} and (
            "PoolingType" not in layer or str(layer["PoolingType"]).upper() == pooling
        )
    return False


def _matches_operands(layer, weighted):
    # A single data input plus a dedicated Weights descriptor is unambiguous.
    # A second tensor could be a residual. Its position or name proves no role.
    inputs = layer.get("Inputs")
    outputs = layer.get("Outputs")
    if not (
        isinstance(inputs, list)
        and inputs
        and all(isinstance(v, dict) for v in inputs)
        and isinstance(outputs, list)
        and len(outputs) == 1
        and isinstance(outputs[0], dict)
        and str(inputs[0].get("Role", "data")).lower() in {"activation", "input", "data"}
    ):
        return False
    if not weighted:
        return len(inputs) == 1 and "Weights" not in layer and "Bias" not in layer
    if "Bias" in layer:
        bias = layer["Bias"]
        if (
            not isinstance(bias, dict)
            or type(bias.get("Count", 1)) is not int
            or bias.get("Count", 1) < 0
        ):
            return False
    if "Weights" in layer:
        weights = layer["Weights"]
        return (
            len(inputs) == 1
            and isinstance(weights, dict)
            and str(weights.get("Role", "weight")).lower() in {"weight", "weights"}
            and _dtype(weights.get("Type")) is not None
            and type(weights.get("Count", 1)) is int
            and weights.get("Count", 1) > 0
        )
    return len(inputs) == 2 and str(inputs[1].get("Role", "")).lower() in {"weight", "weights"}


def precision_report(layers, requested, expected=None):
    """Match inspector records to named graph compute nodes, including fused activations."""
    if requested not in ("fp32", "fp16", "int8") or not isinstance(layers, list):
        raise ValueError("Invalid precision inspection")
    expected = expected or {}
    coverage = {name: [] for name in expected}
    compute = []
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("Invalid inspector layer")
        family = str(layer.get("LayerType", "")).lower()
        kind = str(layer.get("LayerType", "")) + " " + str(layer.get("ParameterType", ""))
        name = layer.get("Name") or "<unnamed>"
        metadata = str(layer.get("Metadata", ""))
        nodes = _ONNX_NODE.findall(metadata)
        covered = sorted(node for node in (nodes or [name]) if node in expected)
        # TensorRT includes Q/DQ boundaries alongside fused ONNX compute names.
        # Account for every tag, including duplicates and unparsed metadata.
        complete = not _ONNX_NODE.sub("", metadata).strip() and all(
            node in expected or _QDQ.fullmatch(node.split("/")[-1]) for node in nodes
        )
        boundary = family in _TRANSPORT or (family == "kgen" and nodes)
        if (
            not covered
            and complete
            and boundary
            and str(layer.get("ParameterType", family)).lower() == family
            and not {"Weights", "Bias", "Activation", "PoolingType"}.intersection(layer)
        ):
            continue
        for node in covered:
            coverage[node].append(name)
        operands = layer.get("Inputs") or []
        if not isinstance(operands, list) or not isinstance(layer.get("Outputs", []), list):
            raise ValueError("Invalid inspector operands")
        formats = [v.get("Format/Datatype", "") if isinstance(v, dict) else "" for v in operands]
        weights = layer.get("Weights")
        weight_type = weights.get("Type") if isinstance(weights, dict) else None
        types = [_dtype(v) for v in formats]
        if weights is not None:
            types.append(_dtype(weight_type))
        outputs = [
            v.get("Format/Datatype", "") if isinstance(v, dict) else ""
            for v in layer.get("Outputs", []) or []
        ]
        types.extend(_dtype(v) for v in outputs)
        for field in ("Precision", "ComputePrecision"):
            if field in layer:
                types.append(_dtype(layer[field]))
        bias = layer.get("Bias")
        if bias is not None and (not isinstance(bias, dict) or bias.get("Count", 1)):
            dtype = _dtype(bias.get("Type")) if isinstance(bias, dict) else None
            if (requested, dtype) != ("int8", "int32"):
                types.append(dtype)
        ops = [expected[n] for n in covered]
        unknown = (
            not complete
            or name == "<unnamed>"
            or not _matches_compute(layer, ops)
            or not _matches_operands(layer, bool(_WEIGHTED.intersection(ops)))
            or None in types
        )
        status = (
            "fallback" if set(types) - {None, requested} else "unknown" if unknown else "matched"
        )
        compute.append(
            dict(
                name=name,
                operation=kind.strip(),
                metadata=metadata,
                covered=covered,
                input_formats=formats,
                output_formats=outputs,
                bias=bias,
                weight_type=weight_type,
                status=status,
            )
        )
    unresolved = [n for n, owners in coverage.items() if len(owners) != 1]
    return dict(
        layers=compute,
        coverage=coverage,
        unresolved=unresolved,
        fallback=[x["name"] for x in compute if x["status"] == "fallback"],
        verified_formats=bool(coverage and compute)
        and not unresolved
        and all(x["status"] == "matched" for x in compute),
    )


def parity(reference, actual, atol, rtol):
    if (
        reference.shape != actual.shape
        or reference.ndim != 2
        or not len(reference)
        or not np.isfinite(reference).all()
        or not np.isfinite(actual).all()
        or min(atol, rtol) < 0
        or not np.isfinite([atol, rtol]).all()
    ):
        raise ValueError("Invalid parity inputs")
    error = np.abs(reference - actual)
    same = reference.argmax(1) == actual.argmax(1)
    ok = np.isclose(reference, actual, atol=atol, rtol=rtol)
    return dict(
        samples=len(actual),
        max_abs=float(error.max()),
        mean_abs=float(error.mean()),
        top1_matches=int(same.sum()),
        mismatches=[
            dict(
                sample=int(i),
                reference_class=int(reference[i].argmax()),
                engine_class=int(actual[i].argmax()),
                reference_top_tied=bool(np.count_nonzero(reference[i] == reference[i].max()) > 1),
            )
            for i in np.flatnonzero(~same)
        ],
        out_of_tolerance=int((~ok).sum()),
        atol=atol,
        rtol=rtol,
        passed=bool(ok.all() and same.all()),
    )


def cuda(result):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"CUDA error {status}")
    return values[0] if len(values) == 1 else values


def _system_memory():
    """System-wide shared RAM in use. Do not add process RSS or CUDA allocations."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    data = {
        name: int(value)
        for name, value in re.findall(r"^(MemTotal|MemFree):\s+(\d+)", meminfo.read_text(), re.M)
    }
    return (data["MemTotal"] - data["MemFree"]) * 1024


def execute(engine, trt, runtime, samples, runs, sensors):
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Could not create execution context")
    with ExitStack() as stack:
        stream = cuda(runtime.cudaStreamCreate())
        stack.callback(runtime.cudaStreamDestroy, stream)
        bindings = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = tuple(engine.get_tensor_shape(name))
            if shape[0] != 1 or any(n <= 0 for n in shape):
                raise ValueError(f"Expected static batch-one tensor, got {shape}")
            host = np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(name)))
            ptr = cuda(runtime.cudaMalloc(host.nbytes))
            stack.callback(runtime.cudaFree, ptr)
            if not context.set_tensor_address(name, int(ptr)):
                raise RuntimeError(f"Could not bind {name}")
            bindings[engine.get_tensor_mode(name)] = host, ptr
        if engine.num_io_tensors != 2:
            raise ValueError("Expected one input and one output")
        x, xptr = bindings[trt.TensorIOMode.INPUT]
        y, yptr = bindings[trt.TensorIOMode.OUTPUT]
        kinds = runtime.cudaMemcpyKind

        def invoke():
            if not context.execute_async_v3(stream_handle=int(stream)):
                raise RuntimeError("TensorRT enqueue failed")
            cuda(runtime.cudaStreamSynchronize(stream))

        outputs = []
        for sample in samples:
            if x.shape[1:] != sample.shape:
                raise ValueError("Invalid sample shape")
            x[0] = sample
            cuda(runtime.cudaMemcpy(xptr, x.ctypes.data, x.nbytes, kinds.cudaMemcpyHostToDevice))
            invoke()
            cuda(runtime.cudaMemcpy(y.ctypes.data, yptr, y.nbytes, kinds.cudaMemcpyDeviceToHost))
            outputs.append(y[0].astype(np.float32, copy=True))
        for _ in range(10):
            invoke()
        snapshots = [sensor_snapshot(*sensors)]
        times = []
        start = time.perf_counter_ns()
        for i in range(runs):
            if i == runs // 2 and all(sensors):
                snapshots.append(sensor_snapshot(*sensors))
            t = time.perf_counter_ns()
            invoke()
            times.append((time.perf_counter_ns() - t) / 1e6)
        end = time.perf_counter_ns()
        elapsed = (end - start) / 1e9
        snapshots.append(sensor_snapshot(*sensors))
        return np.stack(outputs), dict(
            snapshots=snapshots,
            durations_ms=times,
            start_ns=start,
            end_ns=end,
            runs=runs,
            warmup=10,
            elapsed_seconds=elapsed,
            throughput_hz=runs / elapsed,
            **{
                f"p{q}_ms": float(np.percentile(times, q, method="inverted_cdf"))
                for q in (50, 95, 99)
            },
        )


def build_serialized(trt, logger, graph, mode, workspace_mib, *, strong=False):
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strong else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024**2)
    config.clear_flag(trt.BuilderFlag.TF32)
    if mode != "fp32" and not strong:
        config.set_flag(trt.BuilderFlag.FP16)
    if mode == "int8":
        if not any(
            network.get_layer(i).type == trt.LayerType.QUANTIZE for i in range(network.num_layers)
        ):
            raise ValueError("INT8 requires explicit QDQ")
        if not strong:
            config.set_flag(trt.BuilderFlag.INT8)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine construction failed")
    return serialized


def build_and_run(root, meta, mode, output, runs, workspace_mib, sensors=(None, None)):
    import tensorrt as trt

    try:
        from cuda.bindings import runtime
    except ImportError:
        from cuda import cudart as runtime

    key = "compact_int8" if mode == "int8" and meta["default"] == "compact_int8" else mode
    if key not in meta["models"]:
        raise ValueError(f"Enable the {mode} export in Stage 4 before building this engine")
    model = root / meta["models"][key]
    samples = np.load(root / "samples.npy", allow_pickle=False)
    reference = np.stack(list(predict(root, meta, key, samples)))
    props = cuda(runtime.cudaGetDeviceProperties(cuda(runtime.cudaGetDevice())))
    logger = trt.Logger(trt.Logger.WARNING)
    serialized = build_serialized(trt, logger, model.read_bytes(), mode, workspace_mib)
    plan = output / f"{mode}.plan"
    plan.write_bytes(bytes(serialized))
    trt_runtime = trt.Runtime(logger)
    engine = trt_runtime.deserialize_cuda_engine(plan.read_bytes())
    if engine is None:
        raise RuntimeError("Engine deserialization failed")
    inspector = engine.create_engine_inspector()
    details = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (output / f"{mode}.layers.json").write_text(details, encoding="utf-8")
    layers = json.loads(details)
    layers = layers["Layers"] if isinstance(layers, dict) else layers
    expected = meta["compute_ops"][key]
    formats = precision_report(layers, mode, expected)
    actual, latency = execute(engine, trt, runtime, samples, runs, sensors)
    atol, rtol = (2 * meta["output_step"] + 1e-5, 0.0) if mode == "int8" else (0.025, 0.02)
    if mode == "fp32":
        atol, rtol = 1e-4, 1e-5
    return dict(
        input_shape=meta["input_shape"],
        machine=platform.machine(),
        board=Path("/proc/device-tree/model").read_text().strip("\x00")
        if Path("/proc/device-tree/model").is_file()
        else None,
        mode=mode,
        device=bytes(props.name).split(b"\0")[0].decode(),
        tensorrt=trt.__version__,
        batch_size=1,
        model_sha256=sha(model),
        plan_sha256=sha(plan),
        plan_bytes=plan.stat().st_size,
        model_bytes=model.stat().st_size,
        workspace_limit_mib=workspace_mib,
        builder=dict(
            workspace_limit_mib=workspace_mib,
            tf32=False,
            fp16=mode != "fp32",
            int8=mode == "int8",
            version=trt.__version__,
        ),
        context_bytes=int(
            engine.device_memory_size_v2
            if hasattr(engine, "device_memory_size_v2")
            else engine.device_memory_size
        ),
        precision=formats,
        inspector=layers,
        expected_ops=expected,
        output_step=meta.get("output_step"),
        golden_sha256=sample_hash(samples),
        validation=dict(
            split="val",
            split_sha256=meta["validation_sha256"],
            predictions=actual.argmax(1).tolist(),
        ),
        logits=dict(reference=reference.tolist(), actual=actual.tolist()),
        parity=parity(reference, actual, atol, rtol),
        latency=latency,
    )


def sensor_snapshot(temperature, power):
    """Optional operator-selected Linux hwmon readings, outside timed invocations."""
    result = {"timestamp_ns": time.perf_counter_ns(), "system_used_bytes": _system_memory()}
    for key, path in (("temperature_millicelsius", temperature), ("power_microwatts", power)):
        if path is not None:
            value = int(path.read_text().strip())
            if key == "power_microwatts" and value < 0:
                raise ValueError("Invalid power sensor reading")
            result[key] = {"value": value, "path": str(path)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, help="Predeclared physical campaign context JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["fp32", "fp16", "int8", "both", "all"], default="both")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workspace-mib", type=int, default=512)
    parser.add_argument("--device-id", help="Unique device identifier for optimization records")
    parser.add_argument("--strict-precision", action="store_true")
    parser.add_argument("--temperature", type=Path, help="Temperature sensor in millidegrees C")
    parser.add_argument("--power", type=Path, help="Power sensor in microwatts")
    parser.add_argument("--evidence-kind", choices=EVIDENCE_KINDS, default="unverified")
    args = parser.parse_args()
    if args.runs < 1 or args.workspace_mib < 1:
        parser.error("Positive run count and workspace required")
    root = Path(__file__).resolve().parent
    meta = verify(root)
    args.output.mkdir(parents=True, exist_ok=False)
    success = True
    modes = {"both": ["fp16", "int8"], "all": ["fp32", "fp16", "int8"]}
    for mode in modes.get(args.mode, [args.mode]):
        report = build_and_run(
            root,
            meta,
            mode,
            args.output,
            args.runs,
            args.workspace_mib,
            (args.temperature, args.power),
        )
        report.update(
            evidence_kind=args.evidence_kind,
            device_id=args.device_id,
            runtime="tensorrt",
            target="gpu_sbc",
        )
        if args.context:
            report["context"] = strict_json(args.context.read_text(encoding="utf-8"))
        payload = json.dumps(seal(report), indent=2, allow_nan=False)
        (args.output / f"{mode}.json").write_text(payload, encoding="utf-8")
        print(payload)
        if not report["precision"]["verified_formats"]:
            print(f"WARNING: {mode} has fallback or unresolved compute formats")
            success &= not args.strict_precision
        success &= report["parity"]["passed"]
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
