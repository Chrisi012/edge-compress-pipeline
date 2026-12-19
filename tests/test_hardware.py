"""Boundary, evidence, Pareto, liveness and immutable search regression tests."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from eval import pareto_sweep as sweep
from models.liveness import Op, live_memory
from utils.config import load_config, validate_config
from utils.hardware import assess, rank_candidates, read_measurements

CONTEXT = dict(hardware="esp32", runtime_version="test", precision="int8",
               power_mode="test", clocks="fixed", protocol="edge-p95-v1", campaign_id="one")
BOUND = dict(CONTEXT, input_shape=[1, 1, 128, 6])


def profile():
    cfg = load_config("configs/imu_esp32.yaml")
    cfg["target"].update(
        flash_budget_kb=1,
        sram_budget_kb=1,
        arena_budget_kb=1,
        mac_budget=100,
        latency_budget_ms=2,
        energy_budget_mj=1,
    )
    cfg["optimization"].update(macs_per_ms=50, energy_nj_per_mac=10000)
    return cfg


def candidate(key="a", accuracy=0.9, cost=100):
    return dict(
        id=key,
        validation=dict(accuracy=accuracy, macro_f1=1 - accuracy),
        resources=dict(
            sha256=key * 64,
            artifact_bytes=1024,
            macs=cost,
            weight_bytes_int8_est=12,
            memory={"peak_with_workspace_bytes": 1024},
        ),
    )


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("flash_budget_kb", "flash_bytes"),
        ("sram_budget_kb", "sram_bytes"),
        ("arena_budget_kb", "arena_bytes"),
        ("mac_budget", "macs"),
        ("latency_budget_ms", "latency_ms"),
        ("energy_budget_mj", "energy_mj"),
    ],
)
def test_constraints_are_inclusive_without_rounding(key, field):
    cfg = profile()
    res = candidate()["resources"]
    assert assess(cfg, res, {})["status"] == "estimated_feasible"
    cfg["target"][key] -= 1e-6
    report = assess(cfg, res, {})
    assert report["status"] == "infeasible"
    assert report["checks"][field]["verdict"] == "fail"
    assert not report["measured"]


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf"), "100"])
def test_invalid_limits(bad):
    cfg = profile()
    cfg["target"]["energy_budget_mj"] = bad
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_liveness_skip_connection_dtype_transition_and_transient_workspace():
    ops = [
        Op("QuantizeLinear", ("x",), ("q",)),
        Op("Conv", ("q",), ("y",)),
        Op("Add", ("x", "y"), ("z",)),
    ]
    report = live_memory(ops, dict(x=40, q=10, y=12, z=20), {"x"}, {"z"}, {"Conv": 30})
    assert report["peak_activation_bytes"] == 72
    assert report["peak_with_workspace_bytes"] == 92
    assert report["peak_op"] == 1
    assert set(report["trace"][1]["live_tensors"]) == {"x", "q", "y"}
    assert report["unknown_workspace_ops"] == ["Add", "QuantizeLinear"]


def test_nondomination_multiple_fronts_and_tie_breaks():
    cfg = profile()
    points = [
        candidate("a", 0.9, 70),
        candidate("b", 0.8, 50),
        candidate("c", 0.9, 70),
        candidate("d", 0.8, 90),
        candidate("e", 0.7, 100),
        candidate("f", 1, 101),
    ]
    for p in points:
        p["test_accuracy"] = 1 - p["validation"]["accuracy"]
    result = rank_candidates(points, cfg, {})
    assert result["fronts"] == [["a", "c", "b"], ["d"], ["e"]]
    assert result["selected_id"] == "a"
    assert rank_candidates(points[::-1], cfg, {}) == result
    assert points[-1]["rank"] is None
    cfg["optimization"]["metric"] = "macro_f1"
    assert rank_candidates(points, cfg, {})["selected_id"] == "e"


def test_latency_energy_objectives_and_missing_evidence():
    cfg = profile()
    cfg["optimization"] = {"objectives": ["latency_ms", "energy_mj"]}
    a, b = candidate(), candidate("b", 0.85)
    assert rank_candidates([a, b], cfg, {})["selected_id"] is None
    assert a["compliance"]["status"] == "unverified"
    data = {
        "a" * 64: dict(latency_ms=1.1, energy_mj=0.8),
        "b" * 64: dict(latency_ms=1, energy_mj=0.5),
    }
    assert rank_candidates([a, b], cfg, data)["fronts"] == [["a", "b"]]
    data["a" * 64]["energy_mj"] = 2
    assert rank_candidates([a, b], cfg, data)["selected_id"] == "b"
    cfg["optimization"]["require_measured"] = True
    assert rank_candidates([a, b], cfg, data)["selected_id"] is None
    data["b" * 64].update(flash_bytes=1024, sram_bytes=800, arena_bytes=700)
    # Bare numbers and host scores lack binary-bound target validation.
    assert rank_candidates([a, b], cfg, data)["selected_id"] is None
    assert b["compliance"]["status"] == "unverified"
    assert b["compliance"]["checks"]["macs"]["source"] == "structural"


def test_read_measurements_rejects_ambiguous_evidence(tmp_path):
    cfg = profile()
    path = tmp_path / "measurements.json"
    cfg["optimization"].update(device_id="fixture", measurements=str(path), measurement_context=CONTEXT)
    row = dict(artifact_sha256="b" * 64, latency_ms=3)
    doc = dict(target="esp32", runtime="tflm", device_id="fixture", batch_size=1, context=BOUND, records=[row])
    path.write_text(json.dumps(doc))
    values = read_measurements(cfg)
    assert assess(cfg, candidate()["resources"], values)["feasible"]
    assert not assess(cfg, candidate("b")["resources"], values)["feasible"]
    for change in (
        dict(runtime="ort"),
        dict(target="gpu_sbc"),
        dict(device_id="other"),
        dict(batch_size=2),
        *(dict(context=dict(BOUND, **{k:"changed"})) for k in BOUND),
        dict(context=None),
        dict(records=[row, row]),
        dict(records=[dict(row, energy_mj=float("nan"))]),
        dict(records=[dict(row, artifact_sha256="x")]),
        dict(records=[dict(row, sram_bytes=20, arena_bytes=30)]),
    ):
        path.write_text(json.dumps({**doc, **change}))
        with pytest.raises(ValueError):
            read_measurements(cfg)


def test_cold_sweep_never_iterates_test_and_can_rescore(tmp_path, monkeypatch):
    cfg = load_config("configs/imu_esp32.yaml")
    cfg["experiment"].update(name="cold", artifacts_dir=str(tmp_path))
    cfg["dataset"]["splits"] = dict(train=64, val=24, calibration=16, test=19)
    for name in ("train_base", "retrain"):
        # Train beyond the near-tied one-epoch logits so the real export gate applies.
        cfg["stages"][name]["epochs"] = 5
    cfg["stages"]["quantize_qat"]["qat"].update(
        epochs=1, freeze_bn_after_epoch=1, freeze_observer_after_epoch=1
    )
    bundle = sweep.build_dataloaders(cfg)
    monkeypatch.setattr(sweep, "build_dataloaders", lambda _: bundle)

    def forbidden(*args):
        pytest.fail("Test loader or test example accessed during search")

    monkeypatch.setattr(type(bundle), "test_loader", property(forbidden))
    dataset_class = type(bundle.datasets["test"])
    original = dataset_class.__getitem__

    def guarded(self, index):
        if self is bundle.datasets["test"]:
            forbidden()
        return original(self, index)

    monkeypatch.setattr(dataset_class, "__getitem__", guarded)
    cfg["target"]["latency_budget_ms"] = 3
    report = sweep.run_pareto_sweep(cfg, (0.501, 0.504))
    assert report["selection"]["selected_id"] is None
    root = Path(report["candidate_root"])
    assert len(list(root.glob("ratio_*/candidate.json"))) == 2
    p = report["points"][0]
    assert p["validation"]["samples"] == 24
    assert "test_accuracy" not in json.dumps(report)
    diag = p["diagnostics"]
    assert diag["per_channel_ptq"]["status"] in {"supported", "unsupported"}
    for layer in diag["final_vs_retrained"].values():
        assert 0 <= layer["saturation_rate"] <= 1
        assert layer["mae"] >= 0
    measurements = tmp_path / "device.json"
    measurements.write_text(
        json.dumps(
            dict(
                target="esp32",
                runtime="tflm",
                batch_size=1,
                device_id="fixture", context=BOUND,
                records=[dict(artifact_sha256=p["resources"]["sha256"], latency_ms=2)],
            )
        )
    )
    cfg["optimization"].update(measurements=str(measurements), device_id="fixture", measurement_context=CONTEXT)
    source = root / "pareto_sweep.json"
    snapshot = source.read_bytes()
    replay = sweep.run_pareto_sweep(cfg, rescore=source)
    if importlib.util.find_spec("ai_edge_litert") is None:
        assert replay["selection"]["selected_id"] is None
    else:
        assert replay["selection"]["selected_id"]
    assert replay["report_dir"] != str(root)
    assert snapshot == source.read_bytes()
    assert replay["points"][0]["compliance"]["checks"]["latency_ms"]["source"] == "measured"
    stale = copy.deepcopy(cfg)
    stale["stages"]["export_edge"]["parity"]["min_top1_agreement_pct"] = 100
    with pytest.raises(ValueError, match="parity gates changed"):
        sweep.run_pareto_sweep(stale, rescore=source)
    stale = copy.deepcopy(cfg)
    stale["target"]["runtime"] = "other"
    stale["optimization"].pop("measurements")
    with pytest.raises(ValueError, match="runtime|identity"):
        sweep.run_pareto_sweep(stale, rescore=source)
    (root / p["run_dir"] / p["resources"]["filename"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="binary"):
        sweep.run_pareto_sweep(cfg, rescore=source)


def test_measured_arena_updates_runtime_projection_but_preserves_theory():
    cfg = profile()
    cfg["optimization"]["reserved_sram_bytes"] = 20
    res = candidate()["resources"]
    report = assess(cfg, res, {"a" * 64: dict(arena_bytes=700)})
    assert report["estimates"]["sram_bytes"] == 1044
    assert report["checks"]["sram_bytes"]["value"] == 720
    assert report["checks"]["sram_bytes"]["source"] == "estimated"
    assert report["status"] == "estimated_feasible"
    cfg["target"]["name"] = "gpu_sbc"
    res["memory"]["peak_activation_bytes"] = 512
    report = assess(cfg, res, {"a" * 64: dict(arena_bytes=700)})
    assert report["checks"]["sram_bytes"]["value"] == 1244
    assert report["status"] == "infeasible"


def test_storage_and_workspace_are_independent_constraints():
    cfg = profile()
    res = candidate()["resources"]
    res["artifact_bytes"] = 1025
    assert assess(cfg, res, {})["checks"]["flash_bytes"]["verdict"] == "fail"
    res["artifact_bytes"] = 512
    res["memory"] = live_memory(
        [Op("Conv", ("x",), ("y",))], {"x": 400, "y": 400}, {"x"}, {"y"}, {"Conv": 225}
    )
    report = assess(cfg, res, {})
    assert report["checks"]["flash_bytes"]["verdict"] == "pass"
    assert report["checks"]["arena_bytes"]["verdict"] == "fail"
    assert report["checks"]["arena_bytes"]["value"] == 1025


@pytest.mark.parametrize(
    "change",
    [
        {"objectives": ["test_accuracy"]},
        {"metric": "test_accuracy"},
        {"workspace_bytes": {"Conv": -1}},
        {"require_measured": 1},
        {"deployment": "compact_qdq"},
        {"macs_per_ms": 0},
        {"measurements": "unknown.json"},
    ],
)
def test_configuration_rejects_bad_optimization_contract(change):
    cfg = profile()
    cfg["optimization"].update(change)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_model_limit_and_firmware_limit_are_independent():
    cfg = profile()
    res = candidate()["resources"]
    cfg["target"].update(firmware_flash_budget_kb=2, flash_budget_kb=4)
    absent = assess(cfg, res, {})
    assert absent["model_bytes"] == 1024
    assert absent["firmware_flash_bytes"] is None
    assert absent["status"] == "unverified"
    data = {"a" * 64: dict(flash_bytes=2049, sram_bytes=800, arena_bytes=700)}
    report = assess(cfg, res, data)
    assert report["status"] == "infeasible"
    assert report["checks"]["firmware_flash_bytes"]["verdict"] == "fail"
    assert report["checks"]["model_bytes"]["value"] == 1024
    assert report["measured_arena_bytes"] == 700 and report["measured_sram_bytes"] == 800
    data["a" * 64]["flash_bytes"] = 2048
    assert assess(cfg, res, data)["feasible"]
    cfg["target"]["flash_budget_kb"] = 1
    assert assess(cfg, res, data)["feasible"]  # Exact model and application limits.
    cfg["target"]["flash_budget_kb"] = 0.99
    assert not assess(cfg, res, data)["feasible"]
    cfg["target"].update(flash_budget_kb=4, model_budget_kb=0.5)
    assert not assess(cfg, res, data)["feasible"]


def test_runtime_campaign_recomputes_scores_and_excludes_missing_device_records(tmp_path):
    from eval.runtime import runtime_score
    from utils.artifacts import split_digest

    cfg = profile()
    bundle = sweep.build_dataloaders(cfg)
    ds = bundle.datasets["val"]
    path = tmp_path / "validation.json"
    cfg["optimization"].update(runtime_validation=str(path), device_id="device-a", measurement_context=CONTEXT)
    records = [
        dict(artifact_sha256="b" * 64, predictions=ds.y.tolist()),
        dict(artifact_sha256="a" * 64, predictions=((ds.y + 1) % 5).tolist()),
    ]
    doc = dict(records=records, context=BOUND,batch_size=1, split="val", split_sha256=split_digest(ds),
               target="esp32", runtime="tflm", device_id="device-a")
    path.write_text(json.dumps(doc))
    points = [candidate("a", 0.9), candidate("b", 0.8), candidate("c", 1.0)]
    for point in points:
        point["validation"] = runtime_score(cfg, bundle, point["resources"]["sha256"], point["validation"])
    assert rank_candidates(points, cfg, {})["selected_id"] == "b"
    assert points[1]["validation"]["runtime"] == "tflm"
    assert points[1]["validation"]["provisional"] is False
    assert points[2]["compliance"]["status"] == "unverified"
    for change in (dict(split="test"), dict(split_sha256="0" * 64), dict(device_id="other"),
                   dict(records=[records[0], records[0]])):
        path.write_text(json.dumps({**doc, **change}))
        with pytest.raises(ValueError, match="runtime validation"):
            runtime_score(cfg, bundle, "a" * 64, {})
