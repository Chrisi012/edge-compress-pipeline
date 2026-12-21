"""Replay captured physical evidence before admitting any resource to strict selection."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from deployment.evidence import digest, strict_json
from deployment.telemetry import capture_evidence, integrate, parse_log
from deployment.tensorrt_runner import parity, precision_report
from utils.hardware import validate_campaign, validate_context


def require(condition, reason):
    if not condition:
        raise ValueError(f"Unqualified measurement: {reason}")


def sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def positive(*values):
    return all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values)


def _mcu(report, context):
    row = report["benchmark"]
    build = report["build"]
    raw = capture_evidence(report["capture"], build, context)
    if "usb_protocol" in build:
        panel = build["usb_contract"]
        require(
            report["validation"]["split_sha256"] == panel["split_sha256"]
            and row["golden_sha256"] == panel["golden_sha256"]
            and build["flash_pass"] is True
            and build["flash_bytes"] <= 256 * 1024,
            "USB panel or live image",
        )
    indices, expected, predicted, errors = zip(*raw["golden"], strict=True)
    require(
        digest(parse_log(report["capture"], row["artifact_sha256"], len(indices)))
        == digest({k: v for k, v in row.items() if k != "energy_mj"})
        and digest(report["stream"]) == digest(raw["stream"])
        and raw["predictions"] == report["validation"]["predictions"],
        "serial replay",
    )
    require(
        build["mode"] == "live"
        and build["idf"] == "5.3.2"
        and context["runtime_version"] == "1.4.4"
        and context["hardware"] == build["chip"] == row["chip"]
        and context["build_sha256"] == sha(build["sdkconfig_sha256"])
        and build["window"] == context["input_shape"][2]
        and 0 < build["hop"] < build["window"]
        and build["period_us"] > 0
        and sha(build["linker_map_sha256"])
        and sha(build["lock_sha256"]),
        "live build identity",
    )
    require(
        all(
            row[k] == build[k]
            for k in (
                "application_sha256",
                "golden_sha256",
                "flash_bytes",
                "logit_tolerance",
                "arena_capacity",
            )
        )
        and row["warmup"] >= 10
        and len(set(indices)) == len(indices) >= 2
        and expected == predicted
        and all(raw["predictions"][i] == v for i, v in zip(indices, expected, strict=True))
        and type(row["logit_tolerance"]) is int
        and max(errors) <= row["logit_tolerance"] <= 1,
        "firmware or golden parity",
    )
    sections = build["sections"]
    require(
        {"dram0.data", "dram0.bss", "iram0.text"} <= sections.keys()
        and all(type(n) is int and n >= 0 for n in sections.values())
        and build["static_ram_bytes"] == sum(sections.values())
        and sections["dram0.bss"] >= row["arena_capacity"],
        "linked static memory",
    )
    # Stacks/queue are heap allocations. Arena is already in .bss. Sum neither twice.
    peak = build["static_ram_bytes"] + max(
        row["internal_heap_high_water_bytes"], raw["stream"]["heap_high_water_bytes"]
    )
    metrics = dict(
        flash_bytes=row["flash_bytes"],
        arena_bytes=row["arena_capacity"],
        arena_used_bytes=row["arena_bytes"],
        sram_bytes=peak,
        latency_ms=row["latency_ms"],
    )
    if "energy_mj" in row:
        sync = report["power_sync"]
        require(
            sync["clock"] == "esp_timer_us"
            and sync["application_sha256"] == build["application_sha256"]
            and sync["start_us"] == row["start_us"]
            and sync["end_us"] == row["start_us"] + row["elapsed_us"]
            and sha(sync["trace_sha256"])
            and sync["method"].strip(),
            "power clock alignment",
        )
        trace = np.asarray(report["power_trace"], dtype=float)
        value = integrate(trace, row["start_us"], row["elapsed_us"], row["runs"])
        require(positive(value) and math.isclose(value, row["energy_mj"]), "synchronized power")
        metrics["energy_mj"] = value
    contract = dict(
        golden_sha256=sha(row["golden_sha256"]),
        indices=list(indices),
        expected=list(expected),
        input_sha256=raw["input_sha256"],
    )
    return (
        row["artifact_sha256"],
        row["model_bytes"],
        sha(row["application_sha256"]),
        metrics,
        contract,
    )


def _jetson(report, context):
    require(
        report["machine"] == "aarch64"
        and "jetson" in report["board"].lower()
        and context["hardware"] == report["device"]
        and context["runtime_version"] == report["tensorrt"]
        and not re.search("rtx|geforce", report["device"], re.I)
        and report["mode"] == "int8",
        "native Jetson INT8 required",
    )
    require(
        context["build_sha256"] == digest(report["builder"])
        and report["builder"]
        == dict(
            workspace_limit_mib=report["workspace_limit_mib"],
            tf32=False,
            fp16=True,
            int8=True,
            version=report["tensorrt"],
        ),
        "TensorRT build settings",
    )
    ops = report["expected_ops"]
    precision = precision_report(report["inspector"], "int8", ops)
    require(
        precision == report["precision"] and precision["verified_formats"],
        "unknown or mixed precision",
    )
    step = report["output_step"]
    require(positive(step), "invalid quantization step")
    logits = report["logits"]
    actual = np.asarray(logits["actual"], dtype=np.float32)
    checks = parity(np.asarray(logits["reference"], dtype=np.float32), actual, 2 * step + 1e-5, 0.0)
    require(
        checks["passed"]
        and checks == report["parity"]
        and checks["samples"] >= 2
        and actual.argmax(1).tolist() == report["validation"]["predictions"],
        "numerical parity",
    )
    timing = report["latency"]
    times = timing["durations_ms"]
    elapsed = timing["elapsed_seconds"]
    require(
        type(timing["runs"]) is int
        and timing["runs"] == len(times) >= 10
        and timing["warmup"] >= 10
        and positive(elapsed, *times)
        and sum(times) <= 1000 * elapsed + 1e-6
        and math.isclose(timing["throughput_hz"], len(times) / elapsed)
        and all(
            np.percentile(times, q, method="inverted_cdf") == timing[f"p{q}_ms"]
            for q in (50, 95, 99)
        ),
        "latency or throughput",
    )
    before, middle, after = timing["snapshots"]
    require(
        before["timestamp_ns"]
        <= timing["start_ns"]
        < middle["timestamp_ns"]
        < timing["end_ns"]
        <= after["timestamp_ns"]
        and math.isclose((timing["end_ns"] - timing["start_ns"]) / 1e9, elapsed),
        "sensor coverage",
    )
    for key in ("temperature_millicelsius", "power_microwatts"):
        require(
            before[key]["path"] == middle[key]["path"] == after[key]["path"]
            and before[key]["path"]
            and positive(*(s[key]["value"] for s in timing["snapshots"])),
            "thermal/power samples",
        )
    peak = max(s["system_used_bytes"] for s in timing["snapshots"])
    require(
        all(
            type(v) is int and v > 0
            for v in (
                report["plan_bytes"],
                report["context_bytes"],
                report["workspace_limit_mib"],
                middle["system_used_bytes"],
                before["system_used_bytes"],
                after["system_used_bytes"],
            )
        )
        and peak >= report["context_bytes"],
        "Jetson memory",
    )
    # Shared RAM snapshots include CPU and GPU. Builder workspace is a limit, not usage.
    metrics = dict(
        flash_bytes=report["plan_bytes"],
        sram_bytes=peak,
        workspace_limit_bytes=report["workspace_limit_mib"] * 1024**2,
        context_bytes=report["context_bytes"],
        latency_ms=timing["p95_ms"],
    )
    contract = dict(expected_ops=ops, output_step=step, input_sha256=sha(report["golden_sha256"]))
    return (
        report["model_sha256"],
        report["model_bytes"],
        sha(report["plan_sha256"]),
        metrics,
        contract,
    )


def _check_origin(value):
    """Do not promote a nested diagnostic or simulator payload via an outer label."""
    if isinstance(value, dict):
        require(
            not {"simulated", "emulated", "estimated", "evidence_kind"}.intersection(value),
            "contradictory evidence origin",
        )
        for item in value.values():
            _check_origin(item)
    elif isinstance(value, list):
        for item in value:
            _check_origin(item)


def replay(report, identity, *, legacy_evidence_sha256=None):
    try:
        require(
            digest({k: v for k, v in report.items() if k != "evidence_sha256"})
            == report["evidence_sha256"],
            "changed evidence",
        )
        require(
            digest({k: report[k] for k in identity}) == digest(identity)
            and digest(report["input_shape"]) == digest(identity["context"]["input_shape"]),
            "campaign identity",
        )
        usb = "usb_protocol" in report.get("build", {})
        fields = {*identity, "input_shape", "validation", "evidence_sha256"}
        if legacy_evidence_sha256 is not None:
            # Only the independently inventoried, pre-kind USB archive can use this path.
            require(
                usb and report["evidence_sha256"] == sha(legacy_evidence_sha256),
                "wrong legacy receipt",
            )
        else:
            require(report.get("evidence_kind") == "physical", "physical evidence required")
            fields.add("evidence_kind")
        if report["runtime"] == "tflm":
            fields.update(("benchmark", "stream", "build", "capture"))
            if "energy_mj" in report["benchmark"]:
                fields.update(("power_sync", "power_trace"))
        else:
            fields.update(
                (
                    "machine",
                    "board",
                    "device",
                    "tensorrt",
                    "mode",
                    "model_sha256",
                    "model_bytes",
                    "plan_sha256",
                    "plan_bytes",
                    "workspace_limit_mib",
                    "builder",
                    "context_bytes",
                    "output_step",
                    "golden_sha256",
                    "expected_ops",
                    "inspector",
                    "precision",
                    "logits",
                    "parity",
                    "latency",
                )
            )
        require(
            set(report) == fields
            and set(report["validation"]) == {"split", "split_sha256", "predictions"},
            "unexpected evidence fields",
        )
        for value in report.values():
            _check_origin(value)
        fn = {("esp32", "tflm"): _mcu, ("gpu_sbc", "tensorrt"): _jetson}[
            report["target"], report["runtime"]
        ]
        graph, size, binary, metrics, contract = fn(report, identity["context"])
        val = report["validation"]
        preds = val["predictions"]
        require(
            type(size) is int
            and size > 0
            and val["split"] == "val"
            and isinstance(preds, list)
            and len(preds) >= 2
            and all(type(v) is int and v >= 0 for v in preds),
            "validation panel",
        )
        contract.update(samples=len(preds), split_sha256=sha(val["split_sha256"]))
        record = dict(
            **metrics,
            proof=dict(
                evidence_kind="physical",
                usb=usb,
                identity=identity,
                binary_sha256=binary,
                graph_sha256=graph,
                model_bytes=size,
                contract=contract,
                predictions=preds,
                **(
                    {"output_classes": len(report["logits"]["actual"][0])}
                    if report["runtime"] == "tensorrt"
                    else {}
                ),
                evidence_sha256=report["evidence_sha256"],
            ),
        )
        record["proof"]["record_sha256"] = digest(record)
        return sha(graph), record
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed physical evidence") from exc


def campaign(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("No reports")
    first = reports[0]
    device = first.get("device_id")
    require(isinstance(device, str) and device.strip(), "device_id")
    fields = dict(first.get("context") or {})
    shape = fields.pop("input_shape", None)
    context = validate_context(fields, shape, first["target"] == "esp32")
    require(context["protocol"] == "edge-p95-v2", "live v2 evidence required")
    identity = dict(
        target=first["target"],
        runtime=first["runtime"],
        batch_size=1,
        context=context,
        device_id=device,
    )
    doc = dict(**identity, records=[dict(report=r) for r in reports])
    validate_campaign(doc, {"name": first["target"], "runtime": first["runtime"]}, device, context)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = campaign([strict_json(path.read_bytes()) for path in args.reports])
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
