"""Estimate static INT8 TFLite resource requirements for ESP32 or ESP32-C3."""

import argparse
import json
import math
import sys
from pathlib import Path

from deployment.evidence import digest, strict_json
from deployment.inspect_tflite import MAX_BYTES, inspect_tflite
from deployment.tflm_profiles import TARGETS, compatibility, target_profile

_OVERHEAD = {"firmware_flash_overhead_bytes", "non_arena_sram_bytes", "persistent_arena_bytes"}


def _estimates(doc, identity, unknown):
    """Only accept explicit allowances for missing terms on this exact graph/profile."""
    if doc is None:
        return {}
    if (
        not isinstance(doc, dict)
        or not set(doc) <= identity.keys() | _OVERHEAD | {"scratch_bytes"}
        or any(doc.get(k) != v for k, v in identity.items())
    ):
        raise ValueError("Unexpected estimate fields or mismatched model, inspection or profile")
    scratch = doc.get("scratch_bytes", {})
    if not isinstance(scratch, dict) or not scratch.keys() <= unknown:
        raise ValueError("Expected scratch estimates keyed by unknown operator index")
    for value in [*(doc[k] for k in _OVERHEAD if k in doc), *scratch.values()]:
        if type(value) is not int or not 0 < value <= 2**32 - 1:
            raise ValueError("Allowances must be positive integer byte counts")
    return doc


def _align(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def _memory(graph, alignment, scratch_by_index, estimates):
    """Only consume checked metadata. Never pass an external path to a graph parser."""
    from models.liveness import Op, live_memory

    tensors = graph["tensors"]
    # Bound even the worst case trace (all tensors simultaneously live).
    if len(tensors) * len(graph["operators"]) > 1_000_000:
        raise ValueError("Liveness trace limit exceeded")
    sizes = {str(t["index"]): math.prod(t["shape"]) for t in tensors if not t["buffer_bytes"]}
    if any(t["dtype"] != "INT8" for t in tensors if not t["buffer_bytes"]):
        raise ValueError("Only INT8 activations can be sized")

    def dynamic(indices):
        return tuple(str(i) for i in indices if str(i) in sizes)

    ops = [
        Op(op["name"], dynamic(op["inputs"]), dynamic(op["outputs"])) for op in graph["operators"]
    ]
    inputs = set(dynamic(graph["inputs"]))
    outputs = set(dynamic(graph["outputs"]))
    if not outputs or not inputs:
        raise ValueError("Expected live graph input and output")
    reachable = inputs.copy()
    for op in ops:
        if reachable.intersection(op.inputs):
            reachable.update(op.outputs)
    if not outputs <= reachable or outputs.intersection(inputs):
        raise ValueError("No computation path from graph input to output")
    memory = live_memory(ops, sizes, inputs, outputs)
    aligned = {name: _align(size, alignment) for name, size in sizes.items()}
    trace = []
    for row in memory["trace"]:
        i = row["index"]
        scratch = scratch_by_index[i]
        source = "profile"
        if scratch is None:
            scratch = estimates.get("scratch_bytes", {}).get(str(i))
            source = "unknown" if scratch is None else "allowance"
        live = sum(aligned[t] for t in row["live_tensors"])
        padded = _align(scratch, alignment) if scratch is not None else None
        trace.append(
            dict(
                index=i,
                operator=row["operator"],
                live_tensors=row["live_tensors"],
                activation_bytes=row["live_bytes"],
                aligned_activation_bytes=live,
                alignment_padding_bytes=live - row["live_bytes"],
                scratch_bytes=scratch,
                aligned_scratch_bytes=padded,
                scratch_source=source,
                transient_bytes=None if padded is None else live + padded,
            )
        )
    missing = [r["index"] for r in trace if r["scratch_bytes"] is None]
    known_peak = max(
        r["transient_bytes"] if r["transient_bytes"] is not None else r["aligned_activation_bytes"]
        for r in trace
    )
    return dict(
        peak_activation_bytes=memory["peak_activation_bytes"],
        peak_aligned_activation_bytes=max(r["aligned_activation_bytes"] for r in trace),
        unknown_scratch_indices=missing,
        known_transient_peak_bytes=known_peak,
        peak_transient_bytes=None if missing else known_peak,
        trace=trace,
    )


def _resources(inspection, profile, support, identity, allowances):
    graph = inspection["subgraphs"][0] if inspection["status"] == "supported" else None
    # A name alone cannot establish workspace for another version or dtype.
    scratch = {
        op["index"]: profile["scratch_bytes"].get(op["name"]) if not op["runtime_reason"] else None
        for op in support["operators"]
        if graph
    }
    unknown_indices = {str(i) for i, size in scratch.items() if size is None}
    estimates = _estimates(allowances, identity, unknown_indices)
    model = inspection["model_bytes"]
    flash = estimates.get("firmware_flash_overhead_bytes")
    ram = estimates.get("non_arena_sram_bytes")
    persistent = estimates.get("persistent_arena_bytes")
    aligned = None if persistent is None else _align(persistent, profile["alignment_bytes"])
    reserved = profile["reserved_arena_bytes"]
    memory = None
    error = None
    if graph:
        try:
            memory = _memory(graph, profile["alignment_bytes"], scratch, estimates)
        except ValueError as exc:
            error = str(exc)
    arena = None
    unknown = [key for key in sorted(_OVERHEAD) if key not in estimates]
    if memory is None:
        unknown.append("activation_and_scratch")
    elif memory["unknown_scratch_indices"]:
        unknown.append("scratch_bytes")
    elif aligned is not None:
        arena = memory["peak_transient_bytes"] + aligned
    # The arena is reserved once in static RAM. Persistent and transient
    # allocations live inside it. Model bytes are part of application Flash.
    resources = dict(
        model_bytes=model,
        firmware_flash_overhead_bytes=flash,
        application_flash_bytes=model + flash if flash is not None else None,
        non_arena_sram_bytes=ram,
        reserved_arena_bytes=reserved,
        total_sram_bytes=reserved + ram if ram is not None else None,
        persistent_arena_bytes=persistent,
        aligned_persistent_bytes=aligned,
        required_arena_bytes=arena,
        liveness=memory,
        liveness_error=error,
        unknown=unknown,
    )
    checks = {}

    def check(key, limit, known):
        value = resources[key]
        lower = value if value is not None else known
        verdict = (
            "excess"
            if lower is not None and lower > limit
            else "unknown"
            if value is None
            else "within_estimate"
        )
        checks[key] = dict(limit_bytes=limit, known_bytes=lower, verdict=verdict)

    check("model_bytes", profile["model_flash_limit_bytes"], model)
    check("application_flash_bytes", profile["application_flash_limit_bytes"], model)
    check("total_sram_bytes", profile["sram_limit_bytes"], reserved)
    known_arena = memory["known_transient_peak_bytes"] if memory else None
    if aligned is not None:
        known_arena = aligned if known_arena is None else known_arena + aligned
    check("required_arena_bytes", min(reserved, profile["arena_limit_bytes"]), known_arena)
    return resources, checks


def preflight(data: bytes, target: str, *, estimates=None, diagnostic_resolver=None):
    """Bind the inspection and all estimates to a single immutable model snapshot."""
    profile = target_profile(target)
    inspection = inspect_tflite(data)
    if diagnostic_resolver is not None:
        # A standalone diagnostic has its own registrations. Never broaden
        # the reviewed signatures or change the existing IMU resolver policy.
        used = {op["name"] for g in inspection.get("subgraphs", []) for op in g["operators"]}
        if (
            target != "esp32c3"
            or not used
            or sorted(used) != diagnostic_resolver
            or not used <= profile["operator_versions"].keys()
        ):
            raise ValueError("Invalid diagnostic resolver")
        profile.update(resolver=diagnostic_resolver, resolver_scope="standalone_diagnostic")
    identity = dict(
        model_sha256=inspection["sha256"],
        inspection_sha256=inspection["report_sha256"],
        profile_sha256=digest(profile),
    )
    support = compatibility(inspection, profile)
    resources, checks = _resources(inspection, profile, support, identity, estimates)
    if (
        support["structural"] != "supported"
        or support["runtime"] != "signature_match"
        or support["resolver"] != "registered"
    ):
        status = "unsupported"
    elif any(c["verdict"] == "excess" for c in checks.values()):
        status = "estimated_budget_excess"
    elif resources["unknown"]:
        status = "unverified"
    else:
        status = "estimated_fit"
    report = dict(
        schema_version="1.0",
        **identity,
        profile=profile,
        compatibility=support,
        resources=resources,
        checks=checks,
        status=status,
        evidence_kind="estimated",
        hardware_qualification="not_assessed",
        estimates_sha256=digest(estimates) if estimates is not None else None,
    )
    report["report_sha256"] = digest(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument(
        "--estimates", type=Path, help="Optional bound overhead and scratch allowances"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="Create a new JSON file instead of stdout"
    )
    args = parser.parse_args(argv)
    try:
        if not args.model.is_file() or args.model.stat().st_size > MAX_BYTES:
            raise ValueError("Expected a regular TFLite file of at most 64 MiB")
        estimates = None
        if args.estimates:
            if not args.estimates.is_file() or args.estimates.stat().st_size > 1024**2:
                raise ValueError("Expected an estimates file of at most 1 MiB")
            estimates = strict_json(args.estimates.read_bytes())
            if not isinstance(estimates, dict):
                raise ValueError("Expected an estimates object")
        with args.model.open("rb") as f:
            report = preflight(f.read(MAX_BYTES + 1), args.target, estimates=estimates)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as out:
                out.write(text)
        else:
            sys.stdout.buffer.write(text.encode())
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    if report["compatibility"]["structural"] == "invalid":
        return 1
    return {"estimated_fit": 0, "unsupported": 2, "estimated_budget_excess": 3, "unverified": 4}[
        report["status"]
    ]


if __name__ == "__main__":
    raise SystemExit(main())
