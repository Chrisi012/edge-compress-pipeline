"""Static BYOM policies for the pinned ESP-IDF component builds."""

import math
from pathlib import Path

from deployment.inference import sha

_LOCKS = {
    "esp32": "48fca50633cf7ccb4962d67f92f05592cc2e7cbeca8a188e76e486c3a97a41ec",
    "esp32c3": "239caaecc8982ea0ca1201cef3cc9f03de3e6d214f4d4af70c917d5c85008505",
}
TARGETS = tuple(_LOCKS)
_RESOLVER = ("AVERAGE_POOL_2D", "CONV_2D", "FULLY_CONNECTED", "PAD", "RESHAPE")


def target_profile(target):
    """Policies are repository budgets, not chip capacities or measurements."""
    if target not in TARGETS:
        raise ValueError("Unknown TFLM target")
    root = Path(__file__).resolve().parents[1]
    lock = root / "examples/esp32_imu/locks" / f"{target}.lock"
    if sha(lock) != _LOCKS[target]:
        raise ValueError("Target component lock differs from the reviewed profile")
    return dict(
        target=target,
        profile_version="1.0",
        architecture="xtensa" if target == "esp32" else "riscv32",
        esp_idf="5.3.2",
        esp_tflite_micro="1.4.4",
        esp_nn="1.6.0",
        esp_nn_dispatch="mac16" if target == "esp32" else "generic_opt",
        component_lock_sha256=_LOCKS[target],
        model_flash_limit_bytes=256 * 1024,
        application_flash_limit_bytes=256 * 1024,
        sram_limit_bytes=256 * 1024,
        arena_limit_bytes=64 * 1024,
        reserved_arena_bytes=16384,
        alignment_bytes=16,
        batch_size=1,
        io_dtype="INT8",
        bias_scale_rtol=1e-5,
        mac16_numerical_parity="unresolved" if target == "esp32" else "not_applicable",
        resolver=list(_RESOLVER),
        # TFLM resolves by builtin code. These are reviewed signatures, not
        # version ranges enforced by MicroMutableOpResolver.
        operator_versions={
            "CONV_2D": [3],
            "FULLY_CONNECTED": [4],
            "AVERAGE_POOL_2D": [2],
            "PAD": [2],
            "RESHAPE": [1],
            "ADD": [2],
            "MAX_POOL_2D": [2],
        },
        # Only transient arena requests. ESP-NN generic_opt reports no INT8
        # convolution workspace. MAC16 dispatch also needs stride and padding.
        scratch_bytes={
            "CONV_2D": None if target == "esp32" else 0,
            "FULLY_CONNECTED": 0,
            "AVERAGE_POOL_2D": 0,
            "PAD": 0,
            "RESHAPE": 0,
            "ADD": 0,
            "MAX_POOL_2D": 0,
        },
    )


def _activation(t):
    q = t["quantization"]
    return t["dtype"] == "INT8" and q and len(q["scales"]) == 1


def _weighted(name, args, output, profile):
    if len(args) not in (2, 3) or args[1] is None:
        return "missing weights"
    x, w = args[:2]
    qw = w["quantization"]
    if w["dtype"] != "INT8" or not w["buffer_bytes"] or not qw or any(qw["zero_points"]):
        return "expected constant symmetric INT8 weights"
    shape = w["shape"]
    if name == "CONV_2D":
        if (
            len(x["shape"]) != 4
            or len(shape) != 4
            or len(output) != 4
            or shape[3] != x["shape"][3]
            or output[3] != shape[0]
        ):
            return "expected NHWC activations and ungrouped OHWI convolution"
    elif len(shape) != 2 or math.prod(x["shape"]) != shape[1] or output != [1, shape[0]]:
        return "expected batch-one dense input and output widths matching weights"
    if len(qw["scales"]) > 1 and qw["quantized_dimension"] != 0:
        return "unsupported weight axis"
    if len(args) == 3 and args[2] is not None:
        bias = args[2]
        q = bias["quantization"]
        if (
            bias["dtype"] != "INT32"
            or not bias["buffer_bytes"]
            or bias["shape"] != [shape[0]]
            or not q
            or any(q["zero_points"])
            or len(q["scales"]) != len(qw["scales"])
        ):
            return "expected constant symmetric INT32 bias per output channel"
        scale = x["quantization"]["scales"][0]
        if not all(
            math.isclose(sb, scale * sw, rel_tol=profile["bias_scale_rtol"])
            for sb, sw in zip(q["scales"], qw["scales"], strict=True)
        ):
            return "bias scale disagrees with input and weight grid"
    return None


def _signature(op, tensors, profile):
    name = op["name"]
    if op["version"] not in profile["operator_versions"].get(name, ()):
        return "operator or version outside reviewed TFLM subset"
    args = [tensors[i] if i >= 0 else None for i in op["inputs"]]
    if not args or args[0] is None or len(op["outputs"]) != 1:
        return "expected data input and a single result"
    x, y = args[0], tensors[op["outputs"][0]]
    if not _activation(x) or not _activation(y):
        return "expected per-tensor INT8 data"
    a, b = x["shape"], y["shape"]
    if not a or not b or a[0] != profile["batch_size"] or b[0] != profile["batch_size"]:
        return "expected batch one"
    if name in ("CONV_2D", "FULLY_CONNECTED"):
        return _weighted(name, args, b, profile)
    if name == "ADD":
        if (
            len(args) != 2
            or args[1] is None
            or not _activation(args[1])
            or args[1]["shape"] != a
            or a != b
        ):
            return "expected equal INT8 addition shapes"
        return None
    if any(x["quantization"][key] != y["quantization"][key] for key in ("scales", "zero_points")):
        return "operator must preserve the activation grid"
    if name in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
        if len(a) != 4 or len(b) != 4 or a[-1] != b[-1]:
            return "expected NHWC pooling with unchanged channels"
    else:
        if name == "RESHAPE" and math.prod(a) != math.prod(b):
            return "reshape changes element count"
        if name == "PAD" and (
            len(a) != len(b) or len(a) > 4 or any(i > j for i, j in zip(a, b, strict=True))
        ):
            return "invalid padding geometry"
        if len(args) > 1:
            t = args[1]
            expected = [len(a), 2] if name == "PAD" else [len(b)]
            if not t or t["dtype"] != "INT32" or not t["buffer_bytes"] or t["shape"] != expected:
                return "expected constant INT32 shape or padding"
    return None


def compatibility(inspection, profile):
    """Keep the structural verdict, pinned signature checks and resolver distinct."""
    rows = []
    for graph in inspection.get("subgraphs", []):
        types = [t["dtype"] for t in graph["tensors"]]
        for op in graph["operators"]:
            reason = _signature(op, graph["tensors"], profile)
            rows.append(
                dict(
                    subgraph=graph["index"],
                    index=op["index"],
                    name=op["name"],
                    version=op["version"],
                    input_types=[types[t] if t >= 0 else None for t in op["inputs"]],
                    output_types=[types[t] for t in op["outputs"]],
                    runtime_reason=reason,
                    resolver_registered=op["name"] in profile["resolver"],
                )
            )
    runtime = resolver = "not_assessed"
    if rows:
        resolver = "registered" if all(r["resolver_registered"] for r in rows) else "missing"
        if any(r["runtime_reason"] for r in rows):
            runtime = "outside_profile"
        elif inspection["status"] == "supported":
            runtime = "signature_match"
    return dict(
        structural=inspection["status"],
        structural_issues=inspection["issues"],
        runtime=runtime,
        resolver=resolver,
        firmware_integration="not_assessed",
        operators=rows,
    )
