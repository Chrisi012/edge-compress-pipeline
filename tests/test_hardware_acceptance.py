"""Synthetic contract fixtures only. These records are never device evidence."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deployment.evidence import digest, seal
from deployment.measurements import campaign
from deployment.telemetry import parse_log, stream_summary
from deployment.tensorrt_runner import parity, precision_report
from eval.runtime import runtime_score
from eval.study import qualified
from utils.artifacts import split_digest
from utils.config import load_config
from utils.hardware import assess, measurement_context, rank_candidates, read_measurements

GRAPH = "a" * 64
BINARY = "b" * 64
GOLDEN = "c" * 64


def mcu():
    row = dict(
        chip="esp32",
        runs=100,
        warmup=10,
        artifact_sha256=GRAPH,
        application_sha256=BINARY,
        golden_sha256=GOLDEN,
        logit_tolerance=1,
        numerical_parity=True,
        vectors=2,
        p50_us=120,
        p95_us=160,
        p99_us=200,
        start_us=50,
        elapsed_us=20000,
        throughput_hz=5000,
        model_bytes=500,
        flash_bytes=262144,
        arena_bytes=1000,
        arena_capacity=2000,
        internal_heap_total=10000,
        internal_heap_min_free=9000,
    )
    build = {
        k: row[k]
        for k in (
            "application_sha256",
            "golden_sha256",
            "flash_bytes",
            "arena_capacity",
            "logit_tolerance",
            "chip",
        )
    }
    build.update(
        mode="live",
        idf="5.3.2",
        sdkconfig_sha256="d" * 64,
        lock_sha256="e" * 64,
        linker_map_sha256="f" * 64,
        sections={"dram0.data": 200, "dram0.bss": 3000, "iram0.text": 1000},
        static_ram_bytes=4200,
        window=128,
        hop=64,
        period_us=10000,
        queue_depth=64,
    )
    log = "".join(
        f"Golden index={i} expected={i} predicted={i} max_int8_diff=1\n" for i in range(2)
    )
    log += "".join(f"EDGE_PRED {i} {i} {GOLDEN}\n" for i in range(2))
    log += "EDGE_BENCH " + json.dumps(row) + "\n"
    for i in range(10):
        log += f"class=walk seq={128 + i * 64} dropped=0 errors=0 gaps=0 queue=0 jitter_abs_mean_us=5 jitter_max_us=90 last_sample_to_result_us=1350 window_to_result_us=1271350\n"
        log += "EDGE_MEMORY phase=stream free_internal=8000 min_free_internal=7000 heap_total=10000 largest_block=5000 stack_watermark=2048 acquisition_stack=1024\n"
    return dict(
        build=build,
        capture=log,
        benchmark=parse_log(log, GRAPH, 2),
        stream=stream_summary(log, build),
    ), dict(
        golden_sha256=GOLDEN, indices=[0, 1], expected=[0, 1], input_sha256=digest([GOLDEN, GOLDEN])
    )


def layer(name="conv", kind="Convolution", fmt="Int8"):
    return dict(
        Name=name,
        LayerType=kind,
        Inputs=[{"Format/Datatype": fmt}],
        Outputs=[{"Format/Datatype": fmt}],
    )


def jetson(classes):
    layers = [
        dict(layer(), Weights=dict(Type="Int8"), Metadata="[ONNX Layer: conv][ONNX Layer: act]"),
        layer("pool", "Pooling"),
        dict(layer("fc", "Gemm"), Weights=dict(Type="Int8")),
    ]
    ops = {"conv": "Conv", "act": "Clip", "pool": "GlobalAveragePool", "fc": "Gemm"}
    scores = np.eye(classes, dtype=np.float32)[:2]
    snap = dict(
        system_used_bytes=50000,
        temperature_millicelsius=dict(path="sensor", value=51000),
        power_microwatts=dict(path="rail", value=5000000),
    )
    builder = dict(workspace_limit_mib=512, tf32=False, fp16=True, int8=True, version="10")
    r = dict(
        machine="aarch64",
        board="NVIDIA Jetson Orin fixture",
        device="Orin",
        tensorrt="10",
        mode="int8",
        model_sha256=GRAPH,
        model_bytes=500,
        plan_sha256=BINARY,
        plan_bytes=1000,
        workspace_limit_mib=512,
        builder=builder,
        context_bytes=4000,
        output_step=0.01,
        golden_sha256=GOLDEN,
        expected_ops=ops,
        inspector=layers,
        precision=precision_report(layers, "int8", ops),
        logits=dict(reference=scores.tolist(), actual=scores.tolist()),
        parity=parity(scores, scores, 0.02001, 0.0),
        latency=dict(
            p50_ms=1.0,
            p95_ms=1.0,
            p99_ms=1.0,
            runs=10,
            warmup=10,
            throughput_hz=500.0,
            elapsed_seconds=0.02,
            start_ns=100,
            end_ns=20000100,
            durations_ms=[1.0] * 10,
            snapshots=[dict(snap, timestamp_ns=t) for t in (1, 10000000, 21000001)],
        ),
    )
    return r, dict(expected_ops=ops, input_sha256=GOLDEN, output_step=0.01)


def evidence(esp, tmp_path):
    profile = "imu_esp32" if esp else "gpu_sbc"
    cfg = load_config(f"configs/ci/{profile}_ci.yaml")
    n = cfg["dataset"]["num_classes"]
    report, contract = mcu() if esp else jetson(n)
    ds = torch.utils.data.TensorDataset(torch.zeros(2, 1), torch.arange(2))
    ds.x, ds.y = ds.tensors
    bundle = SimpleNamespace(datasets={"val": ds}, class_names=[str(i) for i in range(n)])
    ctx = dict(
        hardware="esp32" if esp else "Orin",
        runtime_version="1.4.4" if esp else "10",
        precision="int8",
        power_mode="fixture",
        clocks="fixed",
        protocol="edge-p95-v2",
        build_sha256="d" * 64 if esp else digest(report["builder"]),
        campaign_id="fixtures",
    )
    cfg.setdefault("optimization", {}).update(
        measurement_context=ctx,
        device_id="fixture",
        require_measured=True,
        measurements=str(tmp_path / "records.json"),
    )
    bound = measurement_context(cfg)
    report.update(
        evidence_kind="physical",
        context=bound,
        device_id="fixture",
        runtime=cfg["target"]["runtime"],
        batch_size=1,
        input_shape=bound["input_shape"],
        target=cfg["target"]["name"],
        validation=dict(split="val", split_sha256=split_digest(ds), predictions=[0, 1]),
    )
    contract.update(classes=n, samples=2, split_sha256=split_digest(ds))
    res = dict(
        sha256=GRAPH,
        artifact_bytes=500,
        macs=100,
        weight_bytes_int8_est=12,
        acceptance=contract,
        memory=dict(
            peak_activation_bytes=600, peak_with_workspace_bytes=700, unknown_workspace_ops=["Conv"]
        ),
    )
    return cfg, bundle, res, report


@pytest.mark.parametrize("esp", [True, False])
def test_complete_campaign_qualifies_only_matching_target(tmp_path, esp):
    cfg, bundle, res, report = evidence(esp, tmp_path)
    doc = campaign([seal(report)])
    path = tmp_path / "records.json"
    path.write_text(json.dumps(doc))
    values = read_measurements(cfg)
    c = assess(cfg, res, values)
    assert c["status"] == "measured_feasible"
    assert c["live_tensor_bytes"] == 600 and c["unknown_scratch_ops"] == ["Conv"]
    if esp:
        assert c["reserved_arena_bytes"] == 2000 and c["measured_arena_bytes"] == 1000
        assert c["measured_sram_bytes"] == 7200 and c["firmware_flash_bytes"] == 262144
    else:
        assert c["engine_plan_bytes"] == 1000 and c["measured_arena_bytes"] is None
        assert c["measured_sram_bytes"] == 50000 and c["engine_context_bytes"] == 4000
    host = dict(
        accuracy=0.0,
        macro_f1=0.0,
        split="val",
        provisional=True,
        samples=2,
        runtime="litert_cpu" if esp else "onnxruntime_cpu",
    )
    val = runtime_score(cfg, bundle, GRAPH, host)
    assert val["accuracy"] == 1.0 and qualified(cfg, dict(compliance=c), val, 2)
    for v in [host, dict(val, binary_sha256=GRAPH), dict(val, evidence_sha256=GRAPH), val]:
        point = dict(id="p", resources=res, validation=v)
        assert bool(rank_candidates([point], cfg, values)["selected_id"]) == (v is val)
    with pytest.raises(ValueError, match="Stale"):
        assess(cfg, dict(res, acceptance=dict(res["acceptance"], input_sha256="0" * 64)), values)
    doc["records"][0]["report"]["validation"]["predictions"].reverse()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="changed evidence"):
        read_measurements(cfg)


def assert_campaign_rejected(tmp_path, cfg, bundle, res, report, reason):
    # Re-seal the synthetic capture. Rejection must come from replay, not a stale hash.
    sealed = seal(report)
    with pytest.raises(ValueError, match=reason):
        campaign([sealed])
    # Even a preassembled file must fail at consumption, before ranking.
    doc = {k: report[k] for k in ("target", "runtime", "device_id", "context", "batch_size")}
    doc["records"] = [dict(report=sealed)]
    (tmp_path / "records.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=reason):
        read_measurements(cfg)
    host = dict(
        accuracy=1.0,
        macro_f1=1.0,
        samples=2,
        split="val",
        provisional=True,
        runtime="litert_cpu" if report["runtime"] == "tflm" else "onnxruntime_cpu",
    )
    with pytest.raises(ValueError, match=reason):
        runtime_score(cfg, bundle, GRAPH, host)

    # Discarding rejected evidence must not permit promotion via a host fallback.
    del cfg["optimization"]["measurements"]
    values = read_measurements(cfg)
    val = runtime_score(cfg, bundle, GRAPH, host)
    point = dict(id="invalid", resources=res, validation=val)
    assert not qualified(cfg, dict(compliance=assess(cfg, res, values)), val, 2)
    result = rank_candidates([point], cfg, values)
    assert result["outcome"] == "no_feasible_solution" and result["fronts"] == []
    assert point["rank"] is None and point["compliance"]["status"] == "unverified"


def change_benchmark(report, **changes):
    raw = report["capture"].split("EDGE_BENCH ")[1].splitlines()[0]
    row = {**json.loads(raw), **changes}
    row["throughput_hz"] = round(1e6 * row["runs"] / row["elapsed_us"], 3)
    report["capture"] = report["capture"].replace(raw, json.dumps(row))
    report["benchmark"] = dict(
        row,
        latency_ms=row["p95_us"] / 1000,
        internal_heap_high_water_bytes=row["internal_heap_total"] - row["internal_heap_min_free"],
    )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(dict(elapsed_us=200), id="impossible-timing"),
        pytest.param(dict(internal_heap_min_free=0), id="zero-min-heap"),
        pytest.param(dict(internal_heap_total=11000), id="changed-capacity"),
        pytest.param(dict(internal_heap_min_free=6000), id="rising-minimum"),
    ],
)
def test_reject_inconsistent_benchmark(tmp_path, changes):
    cfg, bundle, res, report = evidence(True, tmp_path)
    change_benchmark(report, **changes)
    if "elapsed_us" in changes or changes.get("internal_heap_min_free") == 0:
        with pytest.raises(ValueError, match="benchmark"):
            parse_log(report["capture"], GRAPH, 2)
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "benchmark|heap")


@pytest.mark.parametrize("runs, p99, minimum", [(100, 200, 6440), (11, 160, 760)])
def test_nearest_rank_elapsed_boundary(runs, p99, minimum):
    # 100 runs: ranks 50, 95, 99. 11 runs: ranks 6, 11, 11.
    report, _ = mcu()
    for elapsed in (minimum, 50000):
        change_benchmark(report, runs=runs, p99_us=p99, elapsed_us=elapsed)
        assert parse_log(report["capture"], GRAPH, 2) == report["benchmark"]
    change_benchmark(report, elapsed_us=minimum - 1)
    with pytest.raises(ValueError, match="benchmark"):
        parse_log(report["capture"], GRAPH, 2)


def test_coincident_ranks_and_memory_history(tmp_path):
    cfg, bundle, res, report = evidence(True, tmp_path)
    change_benchmark(report, runs=11)
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "benchmark")


@pytest.mark.parametrize(
    "field", ["min_free_internal=7000", "stack_watermark=2048", "acquisition_stack=1024"]
)
def test_memory_watermarks_cannot_recover(field):
    report, _ = mcu()
    capture = report["capture"].replace(field, field.split("=")[0] + "=1", 1)
    with pytest.raises(ValueError, match="heap"):
        stream_summary(capture, report["build"])


def test_live_memory_consistent_with_benchmark_snapshot(tmp_path):
    cfg, bundle, res, report = evidence(True, tmp_path)
    marker = "class=walk seq=128"
    snapshot = (
        "EDGE_MEMORY phase=benchmark free_internal=9000 min_free_internal=8500 "
        "heap_total=10000 largest_block=6000 stack_watermark=2100 acquisition_stack=1100\n"
    )
    report["capture"] = report["capture"].replace(marker, snapshot + marker)
    campaign([seal(report)])
    report["capture"] = report["capture"].replace(
        "min_free_internal=8500", "min_free_internal=6000"
    )
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "heap")


def test_live_cap_independent_of_model_and_no_energy_estimate_in_strict_mode(tmp_path):
    cfg, _, res, _ = evidence(True, tmp_path)
    cfg["target"].update(flash_budget_kb=1024, firmware_flash_budget_kb=512)
    c = assess(cfg, res, {GRAPH: dict(flash_bytes=262145)})
    assert c["checks"]["firmware_flash_bytes"]["verdict"] == "fail"
    assert c["checks"]["model_bytes"]["verdict"] == "pass"
    assert c["status"] == "infeasible"


@pytest.mark.parametrize(
    "field,bad",
    [
        ("dropped=0", "dropped=1"),
        ("gaps=0", "gaps=1"),
        ("errors=0", "errors=1"),
        ("acquisition_stack=1024", "acquisition_stack=0"),
        ("jitter_max_us=90", "jitter_max_us=9000"),
        ("max_int8_diff=1", "max_int8_diff=2"),
        ("seq=128", "seq=129"),
        ("window_to_result_us=1271350", "window_to_result_us=1400"),
    ],
)
def test_reject_bad_stream_or_golden(tmp_path, field, bad):
    *_, report = evidence(True, tmp_path)
    report["capture"] = report["capture"].replace(field, bad, 1)
    with pytest.raises(ValueError):
        campaign([seal(report)])


def test_reject_incomplete_or_host_only_evidence(tmp_path):
    *_, gpu = evidence(False, tmp_path)
    *_, esp = evidence(True, tmp_path)
    for report in [
        dict(gpu, machine="x86_64"),
        dict(gpu, device="RTX 3050"),
        dict(gpu, plan_sha256=""),
        dict(gpu, precision={"verified_formats": True}),
        dict(gpu, parity=dict(gpu["parity"], atol=5)),
        dict(gpu, latency=dict(gpu["latency"], throughput_hz=20)),
        dict(gpu, inspector=gpu["inspector"][:-1]),
        dict(esp, build=dict(esp["build"], mode="selftest")),
        dict(esp, build=dict(esp["build"], application_sha256=GRAPH)),
        dict(esp, benchmark=dict(esp["benchmark"], energy_mj=1)),
    ]:
        with pytest.raises(ValueError):
            campaign([seal(report)])
    with pytest.raises(ValueError, match="duplicate"):
        campaign([seal(gpu), seal(gpu)])


@pytest.mark.parametrize(
    "case",
    [
        "disguised-pooling",
        "ambiguous-weights",
        "unexpected-fusion",
        "wrong-pooling-type",
        "contradictory-parameter",
        "unresolved-kernel",
        "extra-operand",
        "duplicate-fusion",
        "opaque-boundary",
        "unresolved-weight-type",
        "conflicting-weight-role",
        "unparsed-fusion",
        "false-transport",
    ],
)
def test_reject_incomplete_inspection_through_selection(tmp_path, case):
    cfg, bundle, res, report = evidence(False, tmp_path)
    layers = report["inspector"]
    conv, pool, fc = layers
    if case == "disguised-pooling":
        pool["LayerType"] = "Activation"
    elif case == "ambiguous-weights":
        del fc["Weights"]
        fc["Inputs"].append({"Name": "residual", "Format/Datatype": "Int8"})
    elif case == "unexpected-fusion":
        conv["Metadata"] += "[ONNX Layer: unexpected_gemm]"
    elif case == "wrong-pooling-type":
        pool["PoolingType"] = "MAX"
    elif case == "contradictory-parameter":
        conv["ParameterType"] = "Pooling"
    elif case == "unresolved-kernel":
        fc["LayerType"] = "kgen"
    elif case == "extra-operand":
        conv["Inputs"].append({"Format/Datatype": "Int8"})
    elif case == "duplicate-fusion":
        conv["Metadata"] += "[ONNX Layer: act]"
    elif case == "opaque-boundary":
        layers.append(dict(layer("boundary", "Reformat"), Metadata="[ONNX Layer: HiddenAdd]"))
    elif case == "unresolved-weight-type":
        fc["Weights"] = {"Type": "Int8 or Half"}
    elif case == "conflicting-weight-role":
        fc["Weights"]["Role"] = "activation"
    elif case == "unparsed-fusion":
        conv["Metadata"] += "[ONNX Layer: unexpected_gemm"
    elif case == "false-transport":
        layers.append(dict(layer("boundary", "Reformat"), ParameterType="Gemm"))

    # Replay with a freshly computed summary, then try the original positive assertion.
    original = report["precision"]
    report["precision"] = precision_report(layers, "int8", report["expected_ops"])
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "unknown or mixed precision")
    assert not report["precision"]["verified_formats"]
    report["precision"] = original
    with pytest.raises(ValueError, match="unknown or mixed precision"):
        campaign([seal(report)])


def test_confirmed_fusion_and_named_weights_qualify(tmp_path):
    cfg, bundle, res, report = evidence(False, tmp_path)
    conv, pool, fc = report["inspector"]
    conv.update(LayerType="CaskConvolution", ParameterType="Convolution", Activation="CLIPPED_RELU")
    conv["Metadata"] += "\x1e[ONNX Layer: /in_fq/DequantizeLinear]"
    pool.update(LayerType="CaskPooling", ParameterType="Pooling", PoolingType="AVERAGE")
    fc["Inputs"] = [
        {"Role": "activation", "Format/Datatype": "Int8"},
        {"Role": "weight", "Format/Datatype": "Int8"},
    ]
    del fc["Weights"]
    report["precision"] = precision_report(report["inspector"], "int8", report["expected_ops"])
    doc = campaign([seal(report)])
    (tmp_path / "records.json").write_text(json.dumps(doc))
    values = read_measurements(cfg)
    host = dict(accuracy=0.0, macro_f1=0.0, split="val", samples=2, runtime="onnxruntime_cpu")
    val = runtime_score(cfg, bundle, GRAPH, host)
    point = dict(id="confirmed", resources=res, validation=val)
    assert rank_candidates([point], cfg, values)["selected_id"] == "confirmed"
    assert qualified(cfg, point, val, 2)


def test_inspector_requires_complete_coverage_and_operands():
    r, contract = jetson(4)
    layers = r["inspector"]
    ops = contract["expected_ops"]
    assert precision_report(layers, "int8", ops)["verified_formats"]
    for change in (layers[:-1], layers + layers[:1], layers + [layer("mystery", "Plugin")]):
        assert not precision_report(change, "int8", ops)["verified_formats"]
    for key, value in [
        ("Inputs", layers[0]["Inputs"] + [{"Format/Datatype": "Half"}]),
        ("Weights", {}),
        ("Bias", {"Type": "Float"}),
        ("Outputs", [{"Format/Datatype": "Float"}]),
        ("ComputePrecision", "Float"),
    ]:
        changed = copy.deepcopy(layers)
        changed[0][key] = value
        assert not precision_report(changed, "int8", ops)["verified_formats"]


def test_only_synchronized_energy_can_satisfy_physical_limit(tmp_path):
    cfg, _, res, r = evidence(True, tmp_path)
    cfg["optimization"]["energy_nj_per_mac"] = 1
    cfg["target"]["energy_budget_mj"] = 1

    def check():
        (tmp_path / "records.json").write_text(json.dumps(campaign([seal(r)])))
        return assess(cfg, res, read_measurements(cfg))

    assert check()["status"] == "unverified"
    r["benchmark"]["energy_mj"] = 0.2
    r["power_trace"] = [[50, 1000], [20050, 1000]]
    r["power_sync"] = dict(
        clock="esp_timer_us",
        start_us=50,
        end_us=20050,
        trace_sha256=GOLDEN,
        method="fixture",
        application_sha256=BINARY,
    )
    assert check()["status"] == "measured_feasible"
    r["power_sync"]["start_us"] += 1
    with pytest.raises(ValueError, match="clock alignment"):
        check()


def test_runtime_context_and_thermal_coverage_are_bound(tmp_path):
    cfg, bundle, res, r = evidence(False, tmp_path)
    path = tmp_path / "records.json"
    path.write_text(json.dumps(campaign([seal(r)])))
    bundle.datasets["val"].x[0, 0] = 1
    with pytest.raises(ValueError, match="split"):
        runtime_score(cfg, bundle, GRAPH, {})
    cfg["optimization"]["measurement_context"]["clocks"] = "different"
    with pytest.raises(ValueError, match="identity"):
        read_measurements(cfg)
    r["latency"]["snapshots"][1].pop("power_microwatts")
    with pytest.raises(ValueError):
        campaign([seal(r)])


@pytest.mark.parametrize("esp", [True, False])
@pytest.mark.parametrize("kind", [None, "simulated", "estimated", "unverified"])
def test_nonphysical_reports_never_enter_selection(tmp_path, esp, kind):
    cfg, bundle, res, report = evidence(esp, tmp_path)
    if kind is None:
        del report["evidence_kind"]
    else:
        report["evidence_kind"] = kind
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "physical evidence required")


def test_conflicting_physical_origin_and_duplicate_keys(tmp_path):
    cfg, bundle, res, report = evidence(True, tmp_path)
    report["build"]["simulated"] = True
    assert_campaign_rejected(tmp_path, cfg, bundle, res, report, "contradictory evidence")
    cfg["optimization"]["measurements"] = str(tmp_path / "records.json")
    (tmp_path / "records.json").write_text('{"context":{"hardware":"sim","hardware":"esp32"}}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_measurements(cfg)


@pytest.mark.parametrize(
    "change", ["device", "campaign", "predictions", "firmware", "metrics", "usb"]
)
def test_replayed_proof_is_bound_at_assessment(tmp_path, change):
    cfg, _, res, report = evidence(True, tmp_path)
    (tmp_path / "records.json").write_text(json.dumps(campaign([seal(report)])))
    values = read_measurements(cfg)
    proof = values[GRAPH]["proof"]
    if change == "device":
        cfg["optimization"]["device_id"] = "other"
    elif change == "campaign":
        cfg["optimization"]["measurement_context"]["campaign_id"] = "other"
    elif change == "predictions":
        proof["predictions"].reverse()
    elif change == "firmware":
        proof["binary_sha256"] = "0" * 64
    elif change == "metrics":
        values[GRAPH]["latency_ms"] /= 2
    else:
        # Even a complete USB import needs an independent offline review.
        proof["usb"] = True
        del proof["record_sha256"]
        proof["record_sha256"] = digest(values[GRAPH])
    with pytest.raises(ValueError, match="Stale"):
        assess(cfg, res, values)
