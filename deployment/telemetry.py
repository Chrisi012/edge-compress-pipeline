"""Validate a physical serial benchmark and optionally integrate a synchronized power trace."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

if __package__:
    from .inference import sha, verify
else:
    from inference import sha, verify


def energy_per_inference(path, start, elapsed, runs):
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["timestamp_us", "power_mw"]:
            raise ValueError("Expected timestamp_us,power_mw")
        samples = np.array([[float(r["timestamp_us"]), float(r["power_mw"])] for r in reader])
    if len(samples) < 2 or not np.isfinite(samples).all():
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


def parse_log(text, digest, vectors):
    rows = [
        json.JSONDecoder().raw_decode(line.split("EDGE_BENCH ", 1)[1])[0]
        for line in text.splitlines()
        if "EDGE_BENCH " in line
    ]
    if len(rows) != 1:
        raise ValueError("Expected exactly one complete benchmark")
    row = rows[0]
    if (
        row["artifact_sha256"] != digest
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
        and row["internal_heap_min_free"] <= row["internal_heap_total"]
        and math.isclose(row["throughput_hz"], 1e6 * row["runs"] / row["elapsed_us"], abs_tol=0.001)
    ):
        raise ValueError("Inconsistent benchmark")
    row["internal_heap_high_water_bytes"] = (
        row["internal_heap_total"] - row["internal_heap_min_free"]
    )
    row["latency_ms"] = row["p95_us"] / 1000
    return row


def stream_summary(text):
    """Summarize live windows separately from inference-only EDGE_BENCH."""
    rows = []
    memory = []
    for line in text.splitlines():
        if "EDGE_MEMORY phase=stream " in line:
            memory.append({k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)})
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
    return dict(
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--context", type=Path, help="Predeclared physical campaign context JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    model = root / meta["models"]["tflite"]
    row = parse_log(
        args.log.read_text(encoding="utf-8"),
        sha(model),
        len(meta["quantization"]["golden_indices"]),
    )
    if row["model_bytes"] != model.stat().st_size:
        raise ValueError("Model payload size mismatch")
    if args.power:
        row["energy_mj"] = energy_per_inference(
            args.power, row["start_us"], row["elapsed_us"], row["runs"]
        )
    report = dict(
        device_id=args.device_id, runtime="tflm", target="esp32", batch_size=1, benchmark=row
    )
    report["stream"] = stream_summary(args.log.read_text(encoding="utf-8"))
    report["input_shape"] = [1, 1, meta["input_shape"][2], meta["input_shape"][1]]
    if args.context:
        report["context"] = json.loads(args.context.read_text(encoding="utf-8"))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
