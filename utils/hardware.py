"""Deployment constraints and target-bound measurement records. All sizes in bytes."""

from __future__ import annotations

import math
import re
from pathlib import Path

from deployment.evidence import digest, strict_json

BUDGETS = {
    "flash_bytes": ("flash_budget_kb", 1024),
    "model_bytes": ("model_budget_kb", 1024),
    "firmware_flash_bytes": ("firmware_flash_budget_kb", 1024),
    "sram_bytes": ("sram_budget_kb", 1024),
    "arena_bytes": ("arena_budget_kb", 1024),
    "macs": ("mac_budget", 1),
    "latency_ms": ("latency_budget_ms", 1),
    "energy_mj": ("energy_budget_mj", 1),
}
RUNTIME = {"sram_bytes", "arena_bytes", "latency_ms", "energy_mj", "flash_bytes"}
LIVE_FLASH_LIMIT = 256 * 1024
DEFAULT_OBJECTIVES = ["macs", "model_bytes", "sram_bytes"]


def _positive(value, key):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive")


def validate_hardware(cfg: dict) -> None:
    target, opt = cfg["target"], cfg.get("optimization", {})
    for key, _ in BUDGETS.values():
        if key in target:
            _positive(target[key], key)
    unknown = {k for k in target if "budget" in k} - {k for k, _ in BUDGETS.values()}
    if unknown:
        raise ValueError(f"Unknown budget keys {sorted(unknown)}")
    allowed = {
        "objectives",
        "metric",
        "require_measured",
        "measurements",
        "measurement_context",
        "runtime_validation",
        "device_id",
        "macs_per_ms",
        "energy_nj_per_mac",
        "reserved_sram_bytes",
        "workspace_bytes",
        "deployment",
        "diagnostics",
    }
    if not isinstance(opt, dict) or set(opt) - allowed:
        raise ValueError(f"Invalid optimization settings. Supported keys {sorted(allowed)}")
    for key in ("require_measured", "diagnostics"):
        if key in opt and type(opt[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("macs_per_ms", "energy_nj_per_mac"):
        if key in opt:
            _positive(opt[key], key)
    work = opt.get("workspace_bytes", {})
    if not isinstance(work, dict) or any(
        type(v) is not int or v < 0 for v in [*work.values(), opt.get("reserved_sram_bytes", 0)]
    ):
        raise ValueError("workspace_bytes and reserved_sram_bytes require nonnegative byte counts")
    objs = opt.get("objectives", DEFAULT_OBJECTIVES)
    if (
        not isinstance(objs, list)
        or not objs
        or any(k not in BUDGETS for k in objs)
        or len(set(objs)) != len(objs)
    ):
        raise ValueError("Invalid resource objectives")
    if opt.get("metric", "accuracy") not in ("accuracy", "macro_f1"):
        raise ValueError("Invalid validation metric")
    for key in ("measurements", "runtime_validation", "device_id"):
        if key in opt and (not isinstance(opt[key], str) or not opt[key].strip()):
            raise ValueError(f"Invalid {key}")
    if ("measurements" in opt or "runtime_validation" in opt) and "device_id" not in opt:
        raise ValueError("Hardware measurements require device_id")
    if any(key in opt for key in ("measurements", "runtime_validation", "measurement_context")):
        measurement_context(cfg)
    if target["name"] != "esp32" and (
        "firmware_flash_budget_kb" in target or "firmware_flash_bytes" in objs
    ):
        raise ValueError("Firmware Flash applies only to ESP32")
    export = cfg["stages"]["export_edge"]
    if "trt_qdq" in deployment_name(cfg) and not export.get("export_tensorrt_qdq"):
        raise ValueError("Signed deployment requires export_tensorrt_qdq")


def deployment_name(cfg: dict) -> str:
    gpu = cfg["target"]["name"] == "gpu_sbc"
    export = cfg["stages"]["export_edge"]
    default = "trt_qdq" if export.get("export_tensorrt_qdq") else "qdq"
    mode = cfg.get("optimization", {}).get("deployment", default if gpu else "tflite")
    allowed = {"trt_qdq", "qdq", "compact_qdq", "compact_trt_qdq"} if gpu else {"tflite"}
    if mode not in allowed:
        raise ValueError(f"Invalid deployment {mode}")
    return f"model_int8_{mode}.onnx" if gpu else "model_int8.tflite"


def measurement_context(cfg):
    """Match the requested physical experiment, including the runtime input layout."""
    context = cfg.get("optimization", {}).get("measurement_context")
    ds = cfg["dataset"]
    esp = cfg["target"]["name"] == "esp32"
    shape = (
        [1, 1, ds["window_length"], ds["num_channels"]]
        if esp
        else [1, ds["num_channels"], ds["image_size"], ds["image_size"]]
    )
    return validate_context(context, shape, esp)


def validate_context(context, shape, esp):
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or shape[0] != 1
        or any(type(dim) is not int or dim < 1 for dim in shape)
        or (esp and shape[1] != 1)
        or (not esp and shape[2] != shape[3])
    ):
        raise ValueError("Invalid physical input_shape")
    fields = {
        "hardware",
        "runtime_version",
        "precision",
        "power_mode",
        "clocks",
        "protocol",
        "campaign_id",
    }
    if isinstance(context, dict) and context.get("protocol") == "edge-p95-v2":
        fields.add("build_sha256")
        if not re.fullmatch("[a-f0-9]{64}", str(context.get("build_sha256", ""))):
            raise ValueError("Invalid build SHA-256")
    if (
        not isinstance(context, dict)
        or set(context) != fields
        or any(not isinstance(value, str) or not value.strip() for value in context.values())
        or context["precision"] != "int8"
        or context["protocol"] not in {"edge-p95-v1", "edge-p95-v2"}
        or (esp and context["hardware"] not in {"esp32", "esp32c3"})
        or (not esp and not re.search(r"jetson|orin|xavier", context["hardware"], re.I))
    ):
        raise ValueError("Invalid or missing physical measurement_context")
    return dict(context, input_shape=shape)


def read_measurements(cfg: dict) -> dict:
    """One hardware campaign per JSON file. Never transfer evidence across binaries."""
    opt = cfg.get("optimization", {})
    if "measurements" not in opt:
        return {}
    doc = strict_json(Path(opt["measurements"]).read_bytes())
    return validate_campaign(doc, cfg["target"], opt["device_id"], measurement_context(cfg))


def validate_campaign(
    doc: dict, target: dict, device_id: str, context: dict, *, legacy_evidence_sha256=None
) -> dict:
    """Validate both imported files and campaigns produced by deployment tools."""
    if not isinstance(context, dict) or not isinstance(device_id, str) or not device_id.strip():
        raise ValueError("Invalid hardware measurement identity")
    fields = dict(context)
    shape = fields.pop("input_shape", None)
    validate_context(fields, shape, target["name"] == "esp32")
    identity = dict(
        target=target["name"],
        runtime=target["runtime"],
        device_id=device_id,
        context=context,
        batch_size=1,
    )
    if (
        not isinstance(doc, dict)
        or set(doc) != {*identity, "records"}
        or digest({k: doc[k] for k in identity}) != digest(identity)
        or not isinstance(doc["records"], list)
        or not doc["records"]
    ):
        raise ValueError("Invalid hardware measurement identity or format")
    result = {}
    for row in doc["records"]:
        if context["protocol"] == "edge-p95-v2":
            from deployment.measurements import replay

            if not isinstance(row, dict) or set(row) != {"report"}:
                raise ValueError("Expected complete physical report")
            key, metrics = replay(
                row["report"], identity, legacy_evidence_sha256=legacy_evidence_sha256
            )
            if key in result:
                raise ValueError("Invalid or duplicate artifact_sha256")
            result[key] = metrics
            continue
        if not isinstance(row, dict) or not isinstance(row.get("artifact_sha256"), str):
            raise ValueError("Invalid hardware measurement record")
        key = row["artifact_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", key) or key in result:
            raise ValueError("Invalid or duplicate artifact_sha256")
        fields = set(row) - {"artifact_sha256"}
        if not fields or not fields <= RUNTIME:
            raise ValueError(f"Invalid measurement fields {fields}")
        for field in fields:
            _positive(row[field], field)
            if field.endswith("_bytes") and type(row[field]) is not int:
                raise ValueError(f"{field} must be an integer")
        if "sram_bytes" in row and row["sram_bytes"] < row.get("arena_bytes", 0):
            raise ValueError("Measured arena exceeds total SRAM")
        result[key] = {field: row[field] for field in sorted(fields)}
    return result


def assess(cfg: dict, resource: dict, measurements: dict, *, reviewed_usb_sha256=None) -> dict:
    """Apply inclusive limits, with missing evidence blocking selection."""
    opt, target = cfg.get("optimization", {}), cfg["target"]
    measured = dict(measurements.get(resource["sha256"], {}))
    proof = measured.pop("proof", None)
    esp = target["name"] == "esp32"
    strict = opt.get("require_measured", False)
    contract = resource.get("acceptance")
    if proof is not None:
        proof = dict(proof)
        pin = proof.pop("record_sha256", None)
        if (
            proof.get("evidence_kind") != "physical"
            or pin != digest(dict(measured, proof=proof))
            or proof["identity"]["target"] != target["name"]
            or proof["identity"]["runtime"] != target["runtime"]
            or proof["identity"]["device_id"] != opt.get("device_id")
            or proof["identity"]["context"] != measurement_context(cfg)
            or (proof["usb"] and proof["evidence_sha256"] != reviewed_usb_sha256)
            or not contract
            or proof["graph_sha256"] != resource["sha256"]
            or proof["model_bytes"] != resource["artifact_bytes"]
            or proof["contract"] != {k: v for k, v in contract.items() if k != "classes"}
            or proof.get("output_classes", contract["classes"]) != contract["classes"]
            or any(p >= contract["classes"] for p in proof["predictions"])
        ):
            raise ValueError("Stale deployment or validation evidence")
    elif not measured.keys() <= RUNTIME:
        raise ValueError("Unknown or unverified hardware evidence")
    if esp and "flash_bytes" in measured:
        # Legacy TFLM telemetry names the entire application image flash_bytes.
        measured["firmware_flash_bytes"] = measured["flash_bytes"]
    macs = resource["macs"]
    arena = resource["memory"]["peak_with_workspace_bytes"]
    resident = 0
    if not esp:
        resident = resource.get("weight_bytes_fp32") or resource["weight_bytes_int8_est"]
    reserved = opt.get("reserved_sram_bytes", 0)
    estimates = dict(
        macs=macs,
        flash_bytes=resource["artifact_bytes"],
        model_bytes=resource["artifact_bytes"],
        arena_bytes=arena,
        sram_bytes=arena + resident + reserved,
    )
    if "macs_per_ms" in opt:
        estimates["latency_ms"] = macs / opt["macs_per_ms"]
    if "energy_nj_per_mac" in opt:
        estimates["energy_mj"] = macs * opt["energy_nj_per_mac"] / 1e6

    values = {**estimates, **measured}
    # A configured TensorRT workspace ceiling can bound the build. It is
    # neither a TFLM arena nor an allocation to add to observed shared RAM.
    if esp:
        values["flash_bytes"] = resource["artifact_bytes"]
    if not esp and proof:
        values["arena_bytes"] = measured["workspace_limit_bytes"]
    # On a GPU, measured workspace alone does not include live activations.
    if "arena_bytes" in measured and "sram_bytes" not in measured:
        live = resource["memory"]["peak_activation_bytes"] if target["name"] == "gpu_sbc" else 0
        values["sram_bytes"] = measured["arena_bytes"] + live + resident + reserved
    # A deployment needs at least the model payload and its measured arena.
    if (
        measured.get("flash_bytes", resource["artifact_bytes"]) < resource["artifact_bytes"]
        and target["name"] == "esp32"
    ):
        raise ValueError("Measured flash cannot be smaller than the embedded FlatBuffer")
    required = {name for name, (key, _) in BUDGETS.items() if key in target}
    required.update(opt.get("objectives", DEFAULT_OBJECTIVES))
    if esp and (strict or "firmware_flash_bytes" in measured):
        required.add("firmware_flash_bytes")
    checks = {}
    for name, (key, unit) in BUDGETS.items():
        limit = target[key] * unit if key in target else None
        if name == "model_bytes" and "flash_budget_kb" in target:
            # A measured plan must never exempt an oversized model file.
            limit = min(limit or math.inf, target["flash_budget_kb"] * 1024)
            required.add(name)
        if name == "firmware_flash_bytes" and esp:
            limit = min(limit or math.inf, LIVE_FLASH_LIMIT)
        value = values.get(name)
        source = (
            "measured"
            if name in measured
            else "structural"
            if name == "macs"
            else "file_size"
            if name in ("model_bytes", "flash_bytes")
            else "estimated"
            if value is not None
            else "missing"
        )
        if name == "flash_bytes" and esp:
            source = "file_size"
        if name == "arena_bytes" and proof:
            source = "reserved_arena" if esp else "builder_workspace_limit"
        if name not in required:
            verdict = "unconstrained"
        elif value is None:
            verdict = "unknown"
        elif limit is not None and value > limit:
            verdict = "fail"
        elif (
            strict
            and name in RUNTIME
            and (not proof or (name not in measured and name != "arena_bytes"))
        ):
            verdict = "unknown"
        else:
            verdict = "pass"
        checks[name] = dict(value=value, limit=limit, source=source, verdict=verdict)
    outcomes = {v["verdict"] for v in checks.values()}
    status = (
        "infeasible"
        if "fail" in outcomes
        else "unverified"
        if "unknown" in outcomes
        else "measured_feasible"
        if proof and required.intersection(RUNTIME) <= (measured.keys() | {"arena_bytes"})
        else "estimated_feasible"
    )
    return dict(
        model_bytes=resource["artifact_bytes"],
        firmware_flash_bytes=measured.get("firmware_flash_bytes"),
        engine_plan_bytes=measured.get("flash_bytes") if target["name"] == "gpu_sbc" else None,
        live_tensor_bytes=resource["memory"].get("peak_activation_bytes"),
        unknown_scratch_ops=resource["memory"].get("unknown_workspace_ops", []),
        scratch_complete=not resource["memory"].get("unknown_workspace_ops", ["unspecified"]),
        reserved_arena_bytes=measured.get("arena_bytes") if esp and proof else None,
        measured_arena_bytes=measured.get("arena_used_bytes", measured.get("arena_bytes"))
        if esp
        else None,
        builder_workspace_limit_bytes=measured.get("workspace_limit_bytes"),
        engine_context_bytes=measured.get("context_bytes"),
        binary_sha256=proof["binary_sha256"] if proof else None,
        evidence_sha256=proof["evidence_sha256"] if proof else None,
        ram_scope=("linked_plus_internal_heap_high_water" if esp else "system_ram_snapshot_max")
        if proof
        else None,
        measured_sram_bytes=measured.get("sram_bytes"),
        status=status,
        feasible=status in ("estimated_feasible", "measured_feasible"),
        checks=checks,
        measurement_context=measurement_context(cfg)
        if measured and "measurements" in opt
        else None,
        measured_minus_estimate={
            k: v - estimates[k]
            for k, v in measured.items()
            if k in estimates and k not in ("flash_bytes", "arena_bytes")
        },
        estimates=estimates,
        measured=measured,
    )


def matching_validation(cfg, compliance, val):
    """Physical resource and prediction records must come from the very same binary."""
    if compliance.get("status") != "measured_feasible":
        return not cfg.get("optimization", {}).get("require_measured")
    return (
        val.get("provisional") is False
        and val.get("runtime") == cfg["target"]["runtime"]
        and val.get("split") == "val"
        and bool(val.get("binary_sha256"))
        and val.get("binary_sha256") == compliance.get("binary_sha256")
        and val.get("evidence_sha256") == compliance.get("evidence_sha256")
        and val.get("context") == compliance.get("measurement_context")
        and val.get("device_id") == cfg.get("optimization", {}).get("device_id")
    )


def rank_candidates(points: list[dict], cfg: dict, measurements: dict) -> dict:
    """Exact non-dominated sorting with validation maximized and costs minimized."""
    opt = cfg.get("optimization", {})
    metric = opt.get("metric", "accuracy")
    objectives = opt.get("objectives", DEFAULT_OBJECTIVES)
    # Rank file sizes against file sizes. A whole plan or firmware image is
    # a distinct cost, and must not replace a missing file measurement.
    objectives = list(dict.fromkeys("model_bytes" if k == "flash_bytes" else k for k in objectives))
    remaining = {}
    for p in points:
        p["compliance"] = assess(cfg, p["resources"], measurements)
        val = p["validation"]
        if (
            not matching_validation(cfg, p["compliance"], val)
            or val.get("missing_target_evidence")
            or val.get("host", val).get("runtime") == "eager_int8_proxy"
        ):
            p["compliance"].update(feasible=False, reason="missing_runtime_validation")
            if p["compliance"]["status"] != "infeasible":
                p["compliance"]["status"] = "unverified"
        p["rank"] = None
        if not p["compliance"]["feasible"]:
            continue
        score = p["validation"][metric]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid validation score")
        remaining[p["id"]] = (-score, *(p["compliance"]["checks"][k]["value"] for k in objectives))

    def dominates(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))

    by_id = {p["id"]: p for p in points}
    if len(by_id) != len(points):
        raise ValueError("Duplicate candidate ID")
    fronts = []
    while remaining:
        front = [
            i
            for i, vector in remaining.items()
            if not any(dominates(other, vector) for other in remaining.values())
        ]
        fronts.append(sorted(front, key=lambda i: (remaining[i], i)))
        for i in front:
            by_id[i]["rank"] = len(fronts)
            del remaining[i]
    return dict(
        metric=metric,
        minimize=objectives,
        fronts=fronts,
        outcome="selected" if fronts else "no_feasible_solution",
        selected_id=fronts[0][0] if fronts else None,
    )
