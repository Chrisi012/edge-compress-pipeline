"""Generate a standalone ESP32-C3 TFLM diagnostic project without flashing a device."""

import argparse
import hashlib
import io
import json
import math
import shutil
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from deployment.evidence import strict_json
from deployment.inference import sha
from deployment.inspect_tflite import inspect_tflite
from deployment.preflight_tflite import preflight
from deployment.tflm_profiles import target_profile

LITERT = "2.4.1"
TOLERANCE = 1
TEMPLATES = Path(__file__).with_name("byom_c3")
FIRMWARE = TEMPLATES.parents[1] / "examples/esp32_imu"
REGISTRATIONS = {
    "CONV_2D": "Conv2D",
    "AVERAGE_POOL_2D": "AveragePool2D",
    "FULLY_CONNECTED": "FullyConnected",
    "PAD": "Pad",
    "RESHAPE": "Reshape",
    "ADD": "Add",
    "MAX_POOL_2D": "MaxPool2D",
}


def _read(path, limit):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Expected regular file within {limit} bytes: {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds size limit")
    return data


def _vectors(raw, shape):
    # Check the NPY header and byte count before allocating from external dimensions.
    stream = io.BytesIO(raw)
    fmt = np.lib.format
    reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}.get(
        fmt.read_magic(stream)
    )
    if reader is None:
        raise ValueError("Expected NPY v1/v2")
    dims, fortran, dtype = reader(stream)
    if (
        dtype != np.int8
        or fortran
        or not dims
        or dims[0] < 1
        or list(dims[1:]) not in (shape[1:], shape)
        or math.prod(dims) != len(raw) - stream.tell()
    ):
        raise ValueError("Expected nonempty contiguous INT8 NPY matching the model input shape")
    return np.frombuffer(raw, dtype=np.int8, offset=stream.tell()).reshape(dims[0], *shape)


def _metadata(tensor):
    q = tensor["quantization"]
    return dict(
        shape=tensor["shape"],
        dtype=tensor["dtype"],
        bytes=math.prod(tensor["shape"]),
        scale=q["scales"][0],
        zero_point=q["zero_points"][0],
    )


def _golden(model, vectors, inputs, outputs):
    if version("ai-edge-litert") != LITERT:
        raise ValueError(f"Required ai-edge-litert=={LITERT}")
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    engine = Interpreter(
        model_content=model,
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    engine.allocate_tensors()
    (source,) = engine.get_input_details()
    (dest,) = engine.get_output_details()
    for detail, spec in ((source, inputs), (dest, outputs)):
        if (
            detail["dtype"] != np.int8
            or list(detail["shape"]) != spec["shape"]
            or detail["quantization"] != (spec["scale"], spec["zero_point"])
        ):
            raise ValueError("LiteRT disagrees with inspected tensor metadata")
    result = bytearray()
    for x in vectors:
        engine.set_tensor(source["index"], x)
        engine.invoke()
        y = engine.get_tensor(dest["index"])
        if y.dtype != np.int8 or list(y.shape) != outputs["shape"]:
            raise ValueError("Unexpected LiteRT output")
        result.extend(y.tobytes())
    return bytes(result)


def _header(meta):
    names = meta["resolver"]
    methods = " &&\n         ".join(f"r.Add{REGISTRATIONS[n]}() == kTfLiteOk" for n in names)
    tensors = []
    for role in ("Input", "Output"):
        t = meta[role.lower()]
        tensors.append(f"""constexpr int k{role}Shape[] = {{{", ".join(map(str, t["shape"]))}}};
constexpr size_t k{role}Bytes = {t["bytes"]};
constexpr float k{role}Scale = {float(t["scale"]).hex()}f;
constexpr int k{role}Zero = {t["zero_point"]};""")
    digest = ", ".join(str(x) for x in bytes.fromhex(meta["payload_sha256"]))
    return f"""#pragma once
#include <cstddef>
#include <cstdint>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

{chr(10).join(tensors)}
#define BYOM_QUALIFICATION {int(meta["qualification"])}
constexpr size_t kArenaBytes = {meta["arena_bytes"]};
constexpr size_t kVectors = {meta["vectors"]};
constexpr size_t kModelBytes = {meta["model_bytes"]};
constexpr size_t kPayloadBytes = kModelBytes + kVectors * (kInputBytes + kOutputBytes);
constexpr int kTolerance = {TOLERANCE};
constexpr bool kCheckWinner = {str(len(meta["output"]["shape"]) == 2).lower()};
constexpr char kModelSha[] = "{meta["model_sha256"]}";
constexpr uint8_t kPayloadDigest[] = {{{digest}}};
extern const uint8_t kPayload[kPayloadBytes];
using Resolver = tflite::MicroMutableOpResolver<{len(names)}>;
inline bool Register(Resolver& r) {{
  return {methods};
}}
"""


def _json(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _project(root, meta, model, inputs, outputs, report):
    main = root / "main"
    main.mkdir()
    for src, dst in {
        TEMPLATES / "build.sh": root / "build.sh",
        TEMPLATES / "verify.py": root / "verify.py",
        TEMPLATES / "main.cpp": main / "main.cpp",
        TEMPLATES / "compare.h": main / "compare.h",
        FIRMWARE / "main/idf_component.yml": main / "idf_component.yml",
        FIRMWARE / "sdkconfig.defaults": root / "sdkconfig.defaults",
        FIRMWARE / "locks/esp32c3.lock": root / "dependencies.lock",
    }.items():
        shutil.copyfile(src, dst)
    if meta["qualification"]:
        shutil.copyfile(TEMPLATES / "replay.py", root / "replay.py")
        shutil.copyfile(TEMPLATES / "qualification.h", main / "qualification.h")
        with (root / "sdkconfig.defaults").open("a") as out:
            out.write(
                "\nCONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\nCONFIG_ESP_CONSOLE_SECONDARY_NONE=y\n"
            )
    (root / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\nproject(byom)\n"
    )
    (main / "CMakeLists.txt").write_text(
        'idf_component_register(SRCS "main.cpp" "model_data.cc" INCLUDE_DIRS "." REQUIRES esp-tflite-micro mbedtls esp_timer app_update bootloader_support esp_partition)\n'
        "target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)\n"
    )
    (root / "model.tflite").write_bytes(model)
    (root / "inputs.bin").write_bytes(inputs)
    (root / "outputs.bin").write_bytes(outputs)
    (root / "preflight.json").write_bytes(_json(report))
    (main / "model_data.h").write_text(_header(meta))
    payload = model + inputs + outputs
    with (main / "model_data.cc").open("w") as out:
        out.write(
            '#include "model_data.h"\n\nalignas(16) const uint8_t kPayload[kPayloadBytes] = {\n'
        )
        for i in range(0, len(payload), 24):
            out.write("  " + ",".join(map(str, payload[i : i + 24])) + ",\n")
        out.write("};\n")
    meta["files"] = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()}
    (root / "manifest.json").write_bytes(_json(meta))


def generate(
    model_path: Path, inputs_path: Path, output: Path, *, estimates=None, qualification=False
):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new project directory")
    profile = target_profile("esp32c3")
    cap = profile["application_flash_limit_bytes"]
    model = _read(model_path, cap)
    inspection = inspect_tflite(model)
    if inspection["status"] != "supported":
        raise ValueError(f"Rejected inspection: {inspection['issues'][:3]}")
    graph = inspection["subgraphs"][0]
    names = sorted({op["name"] for op in graph["operators"]})
    if not set(names) <= REGISTRATIONS.keys():
        raise ValueError("No reviewed generator registration")
    # Keep the fixed IMU preflight identity for graphs that already fit its resolver.
    resolver = names if set(names) - set(profile["resolver"]) else None
    report = preflight(model, "esp32c3", estimates=estimates, diagnostic_resolver=resolver)
    if (
        report["status"] not in ("estimated_fit", "unverified")
        or report["resources"]["liveness_error"]
    ):
        raise ValueError(f"Rejected preflight: {report['status']}")
    inputs, outputs = [_metadata(graph["tensors"][graph[key][0]]) for key in ("inputs", "outputs")]
    raw = _read(inputs_path, cap + 10016)
    vectors = _vectors(raw, inputs["shape"])
    if len(model) + len(vectors) * (inputs["bytes"] + outputs["bytes"]) > cap:
        raise ValueError("Model and golden data alone exceed 256 KiB Flash")
    codes = vectors.tobytes()
    golden = _golden(model, vectors, inputs, outputs)
    meta = dict(
        schema_version="1.0",
        target="esp32c3",
        kind="standalone_diagnostic",
        qualification=qualification,
        hardware_qualification="not_assessed",
        device_parity="not_run",
        model_sha256=report["model_sha256"],
        model_bytes=len(model),
        inspection_sha256=report["inspection_sha256"],
        profile_sha256=report["profile_sha256"],
        preflight_status=report["status"],
        preflight_sha256=report["report_sha256"],
        arena_bytes=profile["reserved_arena_bytes"],
        resolver=names,
        input=inputs,
        output=outputs,
        vectors=len(vectors),
        litert=LITERT,
        delegates=False,
        logit_tolerance=TOLERANCE,
        input_npy_sha256=hashlib.sha256(raw).hexdigest(),
        payload_sha256=hashlib.sha256(model + codes + golden).hexdigest(),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "project"
        root.mkdir()
        _project(root, meta, model, codes, golden, report)
        root.rename(output)
    return sha(output / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="Representative raw INT8 NPY")
    parser.add_argument("--output", required=True, type=Path, help="New project directory")
    parser.add_argument("--estimates", type=Path, help="Optional preflight allowances")
    parser.add_argument(
        "--qualification",
        action="store_true",
        help="Require a native USB challenge and emit replay evidence",
    )
    args = parser.parse_args()
    try:
        estimates = None
        if args.estimates:
            estimates = strict_json(_read(args.estimates, 1024**2))
            if not isinstance(estimates, dict):
                raise ValueError("Expected an estimates object")
        pin = generate(
            args.model,
            args.inputs,
            args.output,
            estimates=estimates,
            qualification=args.qualification,
        )
    except (OSError, ValueError, RuntimeError, ImportError, PackageNotFoundError, EOFError) as exc:
        parser.error(str(exc))
    print(pin)


if __name__ == "__main__":
    main()
