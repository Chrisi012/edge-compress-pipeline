"""Convert verified deployment reports into one device's optimization campaign."""

import argparse
import json
from pathlib import Path

from deployment.telemetry import parse_log
from utils.hardware import validate_campaign, validate_context


def campaign(reports: list[dict]) -> dict:
    """Project batch-one p95 and storage, leaving unknown total SRAM absent."""
    if not reports:
        raise ValueError("No reports")
    first = reports[0]
    device = first.get("device_id")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Specify --device-id when collecting reports")
    target, runtime = first["target"], first["runtime"]
    context = first.get("context")
    if (
        not isinstance(context, dict)
        or context.get("protocol") != "edge-p95-v1"
        or context.get("precision") != "int8"
    ):
        raise ValueError("Missing or incompatible physical benchmark context")
    fields = context.copy()
    shape = fields.pop("input_shape", None)
    validate_context(fields, shape, target == "esp32")
    records = []
    hardware = set()
    for report in reports:
        if (
            report["device_id"] != device
            or report.get("context") != context
            or report["target"] != target
            or report["runtime"] != runtime
            or type(report["batch_size"]) is not int
            or report["batch_size"] != 1
        ):
            raise ValueError("Mixed campaign identity")
        if (target, runtime) == ("esp32", "tflm"):
            raw = report["benchmark"]
            if type(raw["vectors"]) is not int or raw["vectors"] < 2:
                raise ValueError("Multiple golden vectors required")
            row = parse_log("EDGE_BENCH " + json.dumps(raw), raw["artifact_sha256"], raw["vectors"])
            if (
                context["hardware"] != row["chip"]
                or context["input_shape"] != report["input_shape"]
            ):
                raise ValueError("Incompatible firmware context")
            hardware.add(row["chip"])
            records.append(
                {
                    k: row[k]
                    for k in (
                        "artifact_sha256",
                        "latency_ms",
                        "arena_bytes",
                        "flash_bytes",
                        "energy_mj",
                    )
                    if k in row
                }
            )
        elif (target, runtime) == ("gpu_sbc", "tensorrt"):
            parity = report["parity"]
            precision = report["precision"]
            if (
                report["mode"] != "int8"
                or parity["passed"] is not True
                or type(parity.get("samples")) is not int
                or parity["samples"] < 2
                or parity.get("top1_matches") != parity["samples"]
                or parity.get("mismatches") != []
                or parity.get("out_of_tolerance") != 0
                or precision["verified_formats"] is not True
                or precision.get("fallback") != []
                or not precision.get("layers")
                or any(row.get("status") != "matched" for row in precision["layers"])
            ):
                raise ValueError("Verified INT8 precision and numerical parity required")
            if (
                context["hardware"] != report["device"]
                or context["runtime_version"] != report["tensorrt"]
                or context["input_shape"] != report["input_shape"]
                or not any(
                    name in report["device"].lower() for name in ("jetson", "orin", "xavier")
                )
            ):
                raise ValueError("Only matching Jetson measurements qualify")
            latency = report["latency"]
            if not (
                latency["runs"] >= 10
                and 0 < latency["p50_ms"] <= latency["p95_ms"] <= latency["p99_ms"]
                and latency["warmup"] >= 10
                and latency["throughput_hz"] > 0
            ):
                raise ValueError("Incomplete TensorRT protocol")
            hardware.add((report["device"], report["tensorrt"]))
            records.append(
                dict(
                    artifact_sha256=report["model_sha256"],
                    flash_bytes=report["plan_bytes"],
                    latency_ms=report["latency"]["p95_ms"],
                )
            )
        else:
            raise ValueError("Unknown deployment runtime")
    if len(hardware) != 1:
        raise ValueError("Mixed device or runtime versions")
    doc = dict(
        target=target,
        runtime=runtime,
        device_id=device,
        batch_size=1,
        context=context,
        records=records,
    )
    validate_campaign(doc, {"name": target, "runtime": runtime}, device, context)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = campaign([json.loads(path.read_text(encoding="utf-8")) for path in args.reports])
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
