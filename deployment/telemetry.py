"""Validate a physical serial benchmark and optionally integrate a synchronized power trace."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

if __package__:
    from .evidence import EVIDENCE_KINDS, digest, seal, strict_json
    from .inference import sha, verify
    from .usb_session import PROTOCOL, panel, replay_session, verify_build
else:
    from evidence import EVIDENCE_KINDS, digest, seal, strict_json
    from inference import sha, verify
    from usb_session import PROTOCOL, panel, replay_session, verify_build


def energy_per_inference(path, start, elapsed, runs):
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["timestamp_us", "power_mw"]:
            raise ValueError("Expected timestamp_us,power_mw")
        samples = np.array([[float(r["timestamp_us"]), float(r["power_mw"])] for r in reader])
    return integrate(samples, start, elapsed, runs)


def integrate(samples, start, elapsed, runs):
    if (
        samples.ndim != 2
        or samples.shape[1] != 2
        or len(samples) < 2
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Invalid power trace")
    times, power = samples.T
    end = start + elapsed
    if (
        np.any(np.diff(times) <= 0)
        or np.any(power < 0)
        or times[0] > start
        or times[-1] < end
        or elapsed <= 0
        or runs <= 0
    ):
        raise ValueError("Power trace must cover the measured interval in increasing order")
    t = np.r_[start, times[(times > start) & (times < end)], end]
    p = np.interp(t, times, power)
    return float(np.sum((p[:-1] + p[1:]) * 0.5 * np.diff(t)) / 1e6 / runs)


def _benchmark_row(text):
    rows = [
        strict_json(line.split("EDGE_BENCH ", 1)[1].removesuffix("\x1b[0m"))
        for line in text.splitlines()
        if "EDGE_BENCH " in line
    ]
    if len(rows) != 1:
        raise ValueError("Expected exactly one complete benchmark")
    return rows[0]


def _possible_elapsed(row):
    # The firmware sorts nonnegative, sequential Invoke durations and reports
    # one-based nearest ranks. Each rank fixes a floor up to the next rank.
    n = row["runs"]
    ranks = [(q * n + 99) // 100 for q in (50, 95, 99)]
    values = [row[f"p{q}_us"] for q in (50, 95, 99)]
    minimum = 0
    for i, rank in enumerate(ranks):
        if i and rank == ranks[i - 1] and values[i] != values[i - 1]:
            return False
        end = ranks[i + 1] if i + 1 < len(ranks) else n + 1
        minimum += (end - rank) * values[i]
    # Time before p50 can round to zero. Tail outliers and loop overhead
    # prevent an upper bound on the elapsed interval from these percentiles.
    return row["elapsed_us"] >= minimum


def parse_log(text, digest, vectors):
    row = _benchmark_row(text)
    if (
        type(vectors) is not int
        or vectors < 2
        or type(row["vectors"]) is not int
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or row["artifact_sha256"] != digest
        or row["numerical_parity"] is not True
        or row["vectors"] != vectors
        or row["chip"] not in ("esp32", "esp32c3")
    ):
        raise ValueError("Unverified board identity, model or parity")
    for field in (
        "runs",
        "start_us",
        "elapsed_us",
        "p50_us",
        "p95_us",
        "p99_us",
        "model_bytes",
        "flash_bytes",
        "arena_bytes",
        "arena_capacity",
        "internal_heap_total",
        "internal_heap_min_free",
    ):
        if type(row[field]) is not int or row[field] < 0:
            raise ValueError(f"Invalid {field}")
    if not (
        0 < row["p50_us"] <= row["p95_us"] <= row["p99_us"] <= row["elapsed_us"]
        and 0 < row["arena_bytes"] <= row["arena_capacity"]
        and 0 < row["model_bytes"] <= row["flash_bytes"]
        and row["runs"] >= 10
        and _possible_elapsed(row)
        and 0 < row["internal_heap_min_free"] <= row["internal_heap_total"]
        and math.isclose(row["throughput_hz"], 1e6 * row["runs"] / row["elapsed_us"], abs_tol=0.001)
    ):
        raise ValueError("Inconsistent benchmark")
    row["internal_heap_high_water_bytes"] = (
        row["internal_heap_total"] - row["internal_heap_min_free"]
    )
    row["latency_ms"] = row["p95_us"] / 1000
    return row


def stream_summary(text, build=None):
    """Summarize live windows separately from inference-only EDGE_BENCH."""
    rows = []
    memory = []
    benchmark_memory = []
    for line in text.splitlines():
        if build and ("EDGE_MEMORY phase=stream " in line or "jitter_abs_mean_us=" in line):
            if ("EDGE_MEMORY phase=stream " in line) != (
                len(rows) == len(memory) + 1
            ) or "=-" in line:
                raise ValueError("Unpaired live telemetry")
        if "EDGE_MEMORY phase=stream " in line or (
            build and "EDGE_MEMORY phase=benchmark " in line
        ):
            pairs = re.findall(r"(\w+)=(\d+)", line)
            if len(dict(pairs)) != len(pairs) or "=-" in line:
                raise ValueError("Invalid heap telemetry")
            records = memory if "EDGE_MEMORY phase=stream " in line else benchmark_memory
            records.append({k: int(v) for k, v in pairs})
        if "jitter_abs_mean_us=" in line:
            row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
            required = {
                "seq",
                "dropped",
                "errors",
                "gaps",
                "jitter_abs_mean_us",
                "jitter_max_us",
                "window_to_result_us",
                "last_sample_to_result_us",
            }
            if (
                not required <= row.keys()
                or row["window_to_result_us"] < row["last_sample_to_result_us"]
                or row["jitter_abs_mean_us"] > row["jitter_max_us"]
                or rows
                and row["seq"] <= rows[-1]["seq"]
            ):
                raise ValueError("Invalid live telemetry")
            rows.append(row)
    if not rows:
        return None
    if len(memory) != len(rows) or any(
        not {"stack_watermark", "min_free_internal"} <= r.keys() for r in memory
    ):
        raise ValueError("Incomplete live memory telemetry")
    extra = {}
    if build:
        if len(rows) < 10 or any(
            row["seq"] != build["window"] + i * build["hop"]
            or row["dropped"]
            or row["errors"]
            or row["gaps"]
            or row["queue"] >= build["queue_depth"]
            or not 0 < row["last_sample_to_result_us"] < row["window_to_result_us"]
            or row["jitter_max_us"] > build["period_us"] // 2
            or abs(
                row["window_to_result_us"]
                - row["last_sample_to_result_us"]
                - (build["window"] - 1) * build["period_us"]
            )
            > (build["window"] - 1) * build["period_us"] // 2
            for i, row in enumerate(rows)
        ):
            raise ValueError("Insufficient or discontinuous live stream")
        # The same two tasks and internal heap survive the timed and live phases.
        # Minimum free bytes and stack high-water marks cannot recover in one boot.
        bench = _benchmark_row(text)
        if len(benchmark_memory) > 1:
            raise ValueError("Duplicate benchmark heap telemetry")
        previous = {
            "min_free_internal": bench["internal_heap_min_free"],
            "acquisition_stack": 4096,
            "stack_watermark": 8192,
        }
        for m in benchmark_memory + memory:
            if not (
                m["heap_total"] == bench["internal_heap_total"]
                and 0 < m["acquisition_stack"] <= previous["acquisition_stack"]
                and 0 < m["stack_watermark"] <= previous["stack_watermark"]
                and m["min_free_internal"] <= previous["min_free_internal"]
                and 0 < m["min_free_internal"] <= m["free_internal"] <= m["heap_total"]
                and 0 < m["largest_block"] <= m["free_internal"]
            ):
                raise ValueError("Invalid task or heap telemetry")
            previous = m
        extra = dict(
            min_acquisition_stack=min(m["acquisition_stack"] for m in memory),
            peak_sampled_heap_bytes=max(m["heap_total"] - m["free_internal"] for m in memory),
            heap_high_water_bytes=max(m["heap_total"] - m["min_free_internal"] for m in memory),
        )
    return dict(
        **extra,
        windows=len(rows),
        min_stack_watermark=min(r["stack_watermark"] for r in memory),
        min_free_internal=min(r["min_free_internal"] for r in memory),
        **{
            key: max(r[key] for r in rows) for key in ("dropped", "errors", "gaps", "jitter_max_us")
        },
        **{
            key: {
                f"p{q}": int(np.percentile([r[key] for r in rows], q, method="inverted_cdf"))
                for q in (50, 95, 99)
            }
            for key in ("window_to_result_us", "last_sample_to_result_us")
        },
    )


def capture_evidence(text, build, context=None):
    """Retain the full tagged USB transcript. Legacy UART reports omit sensor readings."""
    context = context or {}
    usb = (
        "usb_protocol" in build
        or "usb_contract" in build
        or str(context.get("campaign_id", "")).startswith("c3usb-")
        or "EDGE_BEGIN" in text
        or "EDGE_END" in text
        or text.startswith("@")
    )
    if usb:
        if (
            build.get("usb_protocol") != PROTOCOL
            or build.get("chip") != "esp32c3"
            or (build.get("sda"), build.get("scl")) != (6, 7)
            or build.get("sdkconfig_sha256") != context.get("build_sha256")
            or "usb_contract" not in build
        ):
            raise ValueError("Missing or stale USB build evidence")
        replay_session(text, context, build["usb_contract"])
    lines = [
        line
        for line in text.splitlines()
        if any(
            tag in line
            for tag in (
                "Golden index=",
                "EDGE_PRED ",
                "EDGE_BENCH ",
                "EDGE_MEMORY phase=benchmark ",
                "EDGE_MEMORY phase=stream ",
                "jitter_abs_mean_us=",
            )
        )
    ]
    golden = [
        list(map(int, values))
        for values in re.findall(
            r"Golden index=(\d+) expected=(\d+) predicted=(\d+) max_int8_diff=(\d+)", text
        )
    ]
    predictions = re.findall(r"EDGE_PRED (\d+) (\d+) ([0-9a-f]{64})\b", text)
    if not predictions or any(int(v[0]) != i for i, v in enumerate(predictions)):
        raise ValueError("Missing or unordered validation predictions")
    stream = stream_summary(text, build)
    if not stream:
        raise ValueError("Missing live stream")
    return dict(
        capture=text if usb else "\n".join(lines),
        stream=stream,
        golden=golden,
        input_sha256=digest([v[2] for v in predictions]),
        predictions=[int(v[1]) for v in predictions],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument(
        "--power-sync", type=Path, help="Synchronization record in the ESP timer domain"
    )
    parser.add_argument("--build", type=Path, help="Live build acceptance.json")
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--context", type=Path, help="Predeclared physical campaign context JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-kind", choices=EVIDENCE_KINDS, default="unverified")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    model = root / meta["models"]["tflite"]
    text = args.log.read_bytes().decode("utf-8")
    row = parse_log(
        text,
        sha(model),
        len(meta["quantization"]["golden_indices"]),
    )
    if row["model_bytes"] != model.stat().st_size:
        raise ValueError("Model payload size mismatch")
    report = dict(
        evidence_kind=args.evidence_kind,
        device_id=args.device_id,
        runtime="tflm",
        target="esp32",
        batch_size=1,
        benchmark=row,
    )
    report["stream"] = stream_summary(text)
    report["input_shape"] = [1, 1, meta["input_shape"][2], meta["input_shape"][1]]
    if args.context:
        report["context"] = strict_json(args.context.read_text(encoding="utf-8"))
    if args.build:
        build = strict_json(args.build.read_text(encoding="utf-8"))
        image = args.build.parent / "esp32_imu_classifier.bin"
        if (
            sha(image) != build["application_sha256"]
            or image.stat().st_size != build["flash_bytes"]
        ):
            raise ValueError("Wrong linked image")
        for name, path in {
            "linker_map_sha256": image.with_suffix(".map"),
            "sdkconfig_sha256": image.parent.parent / "sdkconfig",
            "lock_sha256": image.parent.parent / "dependencies.lock",
            "golden_sha256": root / "firmware/main/test_sample.h",
        }.items():
            if sha(path) != build[name]:
                raise ValueError(f"Stale build evidence: {name}")
        build.update(
            window=meta["input_shape"][2], period_us=int(1e6 / meta["sensor"]["sample_rate_hz"])
        )
        if "usb_protocol" in build:
            verify_build(args.build, report.get("context", {}), meta)
            panel(root, meta)
            build["usb_contract"] = meta["hardware"]["resources"]["acceptance"]
        raw = capture_evidence(text, build, report.get("context"))
        report.update(
            build=build,
            capture=raw["capture"],
            stream=raw["stream"],
            validation=dict(
                split="val", split_sha256=meta["validation_sha256"], predictions=raw["predictions"]
            ),
        )
    if bool(args.power) != bool(args.power_sync):
        parser.error("Provide both a power trace and its synchronization record")
    if args.power:
        report["power_sync"] = strict_json(args.power_sync.read_text(encoding="utf-8"))
        if report["power_sync"]["trace_sha256"] != sha(args.power):
            raise ValueError("Wrong synchronized trace")
        row["energy_mj"] = energy_per_inference(
            args.power, row["start_us"], row["elapsed_us"], row["runs"]
        )
        with args.power.open(encoding="utf-8") as f:
            report["power_trace"] = [
                [float(r["timestamp_us"]), float(r["power_mw"])] for r in csv.DictReader(f)
            ]
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(seal(report), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
