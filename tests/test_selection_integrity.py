"""End-to-end guards on validation, final evaluation and resumable evidence."""

import json
import shutil

import numpy as np
import pytest
import torch
from torch.ao.quantization import FakeQuantize

from data import build_dataloaders
from eval import run_ablation as ablation
from run_pipeline import run_pipeline
from tests.test_ablation import _shrink_cfg_for_smoke, _write_mock_uci_har_tree
from utils.config import load_config


def small_config(tmp_path):
    cfg = _shrink_cfg_for_smoke(
        load_config("configs/imu_esp32.yaml"), exp_name="isolated", qat_epochs=1
    )
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    for name in ("train_base", "retrain"):
        cfg["stages"][name]["epochs"] = 1
    return cfg


def guard_test_data(bundle, monkeypatch):
    state = {"frozen": False, "reads": 0}
    original = type(bundle).test_loader.fget
    dataset = bundle.datasets["test"]
    get_item = type(dataset).__getitem__

    def allow():
        assert state["frozen"], "premature test access"
        state["reads"] += 1

    def loader(self):
        allow()
        return original(self)

    def indexed(self, i):
        if self is dataset:
            allow()
        return get_item(self, i)

    monkeypatch.setattr(type(bundle), "test_loader", property(loader))
    monkeypatch.setattr(type(dataset), "__getitem__", indexed)
    return state


@pytest.mark.parametrize("blocked", [False, True])
def test_ablation_freezes_winner_before_test(tmp_path, monkeypatch, blocked):
    cfg = small_config(tmp_path)
    if blocked:
        cfg["target"]["latency_budget_ms"] = 1
    bundle = build_dataloaders(cfg)
    guard = guard_test_data(bundle, monkeypatch)
    monkeypatch.setattr(ablation, "build_dataloaders", lambda _: bundle)
    select = ablation.select_best_candidate_on_validation

    def freeze(*args, **kwargs):
        result = select(*args, **kwargs)
        assert not guard["reads"]
        guard["frozen"] = result["outcome"] == "selected"
        return result

    monkeypatch.setattr(ablation, "select_best_candidate_on_validation", freeze)
    report = ablation.run_ablation(cfg, config_path="smoke", output_dir=tmp_path)
    decision = report["per_seed"]["42"]["validation_selection"]
    if blocked:
        assert report["outcome"] == "no_feasible_solution"
        evidence = json.loads((tmp_path / "research_summary.json").read_text())
        assert evidence["paired_comparisons"] is None
        assert evidence["splits"]["test"]["class_counts"] is None
        assert not guard["reads"] and not decision["selected_configuration"]
        assert {rec["status"] for rec in decision["rejected"]} == {"unverified"}
    else:
        assert guard["reads"] and decision["provisional"]
        assert decision["runtime"] in ("litert_cpu", "eager_int8_proxy")
        assert all(
            r["configuration"].startswith(("+ PTQ", "+ QAT"))
            for r in decision["validation_ranking"]
        )


def test_pipeline_export_never_reads_test_without_final_benchmark(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    cfg["benchmark"]["enabled"] = False
    bundle = build_dataloaders(cfg)
    guard = guard_test_data(bundle, monkeypatch)
    monkeypatch.setattr("run_pipeline.build_dataloaders", lambda _: bundle)
    observed = []
    forward = FakeQuantize.forward
    calibrate = ablation.STAGE3_MOD.calibrate_ptq

    def track_fake_quant(self, x):
        if not torch.jit.is_tracing() and self.observer_enabled.item():
            assert not self.training, "QAT updated an observer on a training batch"
            observed.append(x.shape)
        return forward(self, x)

    def track_ptq(fp32_model, calibration_loader, *args, **kwargs):
        assert calibration_loader.dataset is bundle.datasets["calibration"]
        return calibrate(fp32_model, calibration_loader, *args, **kwargs)

    monkeypatch.setattr(ablation.STAGE3_MOD, "calibrate_ptq", track_ptq)
    monkeypatch.setattr(FakeQuantize, "forward", track_fake_quant)
    result = run_pipeline(cfg)
    assert observed
    assert result["stages"]["export_edge"]["result"]["test_sample"]["split"] == "val"
    assert not guard["reads"]


def test_resume_verifies_ordered_data_and_artifacts_across_moves(tmp_path, monkeypatch):
    cfg = _shrink_cfg_for_smoke(
        load_config("configs/imu_esp32_uci_har.yaml"), "cache", qat_epochs=1
    )
    cfg["stages"]["train_base"]["epochs"] = cfg["stages"]["retrain"]["epochs"] = 1
    source = _write_mock_uci_har_tree(tmp_path, window_length=128)
    cfg["data"]["dataset_path"] = str(source)
    root = tmp_path / "output"

    def run(resume=True):
        return ablation.run_ablation(
            cfg, config_path="mock", seeds=[42], output_dir=root, resume=resume
        )

    initial = run(False)
    summary = root / "research_summary.json"
    evidence = json.loads(summary.read_text())
    json.dumps(evidence, allow_nan=False)
    assert evidence["schema"] == "research-summary-v1"
    assert evidence["paired_comparisons"] == initial["paired_comparisons"]
    assert evidence["subject_bootstrap"] == initial["subject_bootstrap"]
    assert evidence["environment"]["os"]
    assert evidence["environment"]["versions"]["torch"]
    assert evidence["environment"]["quantization_backend"]
    assert len(evidence["analysis_plan"]["families"]["exploratory"]) == 6
    assert str(tmp_path) not in summary.read_text() and "subject_confusions" not in summary.read_text()
    for split in evidence["splits"].values():
        assert sum(split["class_counts"]) == split["samples"]
        assert len(split["sha256"]) == 64
    seed = evidence["per_seed"]["42"]
    from utils.artifacts import file_sha256

    for name, digest in seed["artifact_sha256"].items():
        assert file_sha256(root / "ablation_runs/seed_42" / name) == digest
    assert seed["arms"]["Baseline FP32"]["cumulative_train_gflops"] > 0
    assert seed["selection"]["held_out_runtime"]
    monkeypatch.setattr(
        ablation, "_run_single_seed_ablation", lambda **kw: pytest.fail("re-trained")
    )
    moved = tmp_path / "portable"
    shutil.copytree(source, moved)
    cfg["data"]["dataset_path"] = str(moved)
    cfg["experiment"]["artifacts_dir"] = str(tmp_path / "new")
    assert run()["summary"] == initial["summary"]
    assert json.loads(summary.read_text()) == evidence
    folder = root / "ablation_runs/seed_42"
    for path in (
        folder / "00_base_fp32/base_fp32.pth",
        folder / "06_qat_int8/model_int8.tflite",
        folder / "seed_result.json",
    ):
        original = path.read_bytes()
        path.write_bytes(original[:10])
        with pytest.raises(ValueError, match="Invalid ablation cache"):
            run()
        path.write_bytes(original)
    cache = folder / "seed_result.json"
    payload = json.loads(cache.read_text())
    payload["result"]["rows"][0]["accuracy_pct"] = -1
    cache.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Invalid ablation cache"):
        run()
    cache.write_bytes(original)
    signal = next((moved / "train" / "Inertial Signals").glob("body_acc_x*.txt"))
    arr = np.loadtxt(signal)
    arr[0, 0] += 0.125
    np.savetxt(signal, arr)
    with pytest.raises(ValueError, match="Invalid ablation cache"):
        run()


def test_identity_covers_geo_backend_versions_and_preprocessing(tmp_path, monkeypatch):
    from eval import ablation_cache as cache

    cfg = small_config(tmp_path)
    bundle = build_dataloaders(cfg)
    geo = tmp_path / "locations.csv"
    cfg.setdefault("data", {})["geo_metadata_path"] = str(geo)
    geo.write_text("tile-a")

    def identity():
        return cache.cache_identity(cfg, bundle, 0.5, True)

    baseline = identity()
    geo.write_text("tile-b")
    assert identity() != baseline
    geo.write_text("tile-a")
    with monkeypatch.context() as patch:
        patch.setattr(ablation.STAGE3_MOD, "resolve_quantization_backend", lambda *a, **k: "other")
        assert identity() != baseline
    with monkeypatch.context() as patch:
        patch.setattr(cache, "_versions", lambda: {"torch": "different"})
        assert identity() != baseline
    cfg["dataset"]["normalize"] = not cfg["dataset"]["normalize"]
    assert identity() != baseline


@pytest.mark.parametrize("profile", ["gpu_sbc", "imu_esp32"])
def test_order_and_manifest_match_all_entrypoints(profile):
    from utils.artifacts import _run_manifest

    cfg = load_config(f"configs/ci/{profile}_ci.yaml")
    cfg["experiment"]["order_seed"] = 91
    bundle = build_dataloaders(cfg)
    replay = ablation._reseed_train_loader(bundle, cfg, 91)
    assert replay.train_loader.generator.initial_seed() == bundle.train_loader.generator.initial_seed() == 91
    for a,b in zip(bundle.train_loader, replay.train_loader,strict=True):
        assert torch.equal(a[0], b[0])
    identity = _run_manifest(cfg, bundle)
    assert identity["implementation"]["source_sha256"]
    assert identity["samplers"]["train"]["generator_seed"] == 91
    bundle.datasets["val"].source_indices = bundle.datasets["val"].source_indices[::-1]
    assert identity["ordered_indices_sha256"] != _run_manifest(cfg, bundle)["ordered_indices_sha256"]
