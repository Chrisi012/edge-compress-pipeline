"""Build on the deployment GPU. Verify batch-one TensorRT against matching ORT graphs."""

import argparse
import json
import re
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

if __package__:
    from .inference import predict, sha, verify
else:
    from inference import predict, sha, verify


def precision_report(layers, requested):
    """Report observable input/weight formats. Never infer precision from builder flags."""
    compute = []
    for layer in layers:
        kind = str(layer.get("LayerType", "")) + " " + str(layer.get("ParameterType", ""))
        # TensorRT can emit the classifier as a kgen kernel with only ONNX metadata.
        # Leave explicit Q/DQ and reformat boundaries out of compute coverage.
        metadata = str(layer.get("Metadata", ""))
        identified = re.search(
            "convolution|gemm|matmul|matrixmultiply|fullyconnected|pool|foreignnode",
            kind + " " + metadata,
            re.I,
        )
        opaque = (
            not identified and "kgen" in kind.lower() and "quantizelinear" not in metadata.lower()
        )
        if not identified and not opaque:
            continue
        inputs = layer.get("Inputs") or []
        fmt = inputs[0].get("Format/Datatype", "") if inputs and isinstance(inputs[0], dict) else ""
        weights = layer.get("Weights", {})
        weight_type = weights.get("Type", "") if isinstance(weights, dict) else ""

        def dtype(name):
            match = re.search(r"\b(int8|fp16|half|float16|fp32|float32|float|bf16)\b", name, re.I)
            if not match:
                return None
            value = match[1].lower()
            return {"half": "fp16", "float16": "fp16", "float": "fp32", "float32": "fp32"}.get(
                value, value
            )

        types = [dtype(fmt), dtype(weight_type)]
        observed = {x for x in types if x}
        status = (
            "fallback"
            if observed - {requested}
            else "unknown"
            if not types[0] or opaque or "foreignnode" in kind.lower()
            else "matched"
        )
        compute.append(
            dict(
                name=layer.get("Name"),
                operation=kind.strip(),
                metadata=metadata,
                input_format=fmt,
                weight_type=weight_type,
                status=status,
            )
        )
    return dict(
        layers=compute,
        fallback=[x["name"] for x in compute if x["status"] == "fallback"],
        verified_formats=bool(compute) and all(x["status"] == "matched" for x in compute),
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


def execute(engine, trt, runtime, samples, runs):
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
        times = []
        start = time.perf_counter_ns()
        for _ in range(runs):
            t = time.perf_counter_ns()
            invoke()
            times.append((time.perf_counter_ns() - t) / 1e6)
        elapsed = (time.perf_counter_ns() - start) / 1e9
        return np.stack(outputs), dict(
            runs=runs,
            warmup=10,
            throughput_hz=runs / elapsed,
            **{
                f"p{q}_ms": float(np.percentile(times, q, method="inverted_cdf"))
                for q in (50, 95, 99)
            },
        )


def build_and_run(root, meta, mode, output, runs, workspace_mib):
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
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024**2)
    config.clear_flag(trt.BuilderFlag.TF32)
    if mode != "fp32":
        config.set_flag(trt.BuilderFlag.FP16)
    if mode == "int8":
        if not any(
            network.get_layer(i).type == trt.LayerType.QUANTIZE for i in range(network.num_layers)
        ):
            raise ValueError("INT8 requires explicit QDQ")
        config.set_flag(trt.BuilderFlag.INT8)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine construction failed")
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
    formats = precision_report(layers["Layers"] if isinstance(layers, dict) else layers, mode)
    actual, latency = execute(engine, trt, runtime, samples, runs)
    atol, rtol = (2 * meta["output_step"] + 1e-5, 0.0) if mode == "int8" else (0.025, 0.02)
    if mode == "fp32":
        atol, rtol = 1e-4, 1e-5
    return dict(
        input_shape=meta["input_shape"],
        mode=mode,
        device=bytes(props.name).split(b"\0")[0].decode(),
        tensorrt=trt.__version__,
        batch_size=1,
        model_sha256=sha(model),
        plan_sha256=sha(plan),
        plan_bytes=plan.stat().st_size,
        workspace_limit_mib=workspace_mib,
        context_bytes=int(
            engine.device_memory_size_v2
            if hasattr(engine, "device_memory_size_v2")
            else engine.device_memory_size
        ),
        precision=formats,
        parity=parity(reference, actual, atol, rtol),
        latency=latency,
    )


def sensor_snapshot(temperature, power):
    """Optional operator-selected Linux hwmon readings, outside timed invocations."""
    result = {"timestamp_ns": time.time_ns()}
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
    args = parser.parse_args()
    if args.runs < 1 or args.workspace_mib < 1:
        parser.error("Positive run count and workspace required")
    root = Path(__file__).resolve().parent
    meta = verify(root)
    args.output.mkdir(parents=True, exist_ok=False)
    success = True
    modes = {"both": ["fp16", "int8"], "all": ["fp32", "fp16", "int8"]}
    for mode in modes.get(args.mode, [args.mode]):
        before = sensor_snapshot(args.temperature, args.power)
        report = build_and_run(root, meta, mode, args.output, args.runs, args.workspace_mib)
        if args.temperature or args.power:
            report["build_and_run_snapshots"] = [
                before,
                sensor_snapshot(args.temperature, args.power),
            ]
        report.update(device_id=args.device_id, runtime="tensorrt", target="gpu_sbc")
        if args.context:
            report["context"] = json.loads(args.context.read_text(encoding="utf-8"))
        payload = json.dumps(report, indent=2, allow_nan=False)
        (args.output / f"{mode}.json").write_text(payload, encoding="utf-8")
        print(payload)
        if not report["precision"]["verified_formats"]:
            print(f"WARNING: {mode} has fallback or unresolved compute formats")
            success &= not args.strict_precision
        success &= report["parity"]["passed"]
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
