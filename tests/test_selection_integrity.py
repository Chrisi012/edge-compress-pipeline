"""End-to-end guards on validation, final evaluation and resumable evidence."""

import pytest

from data import build_dataloaders
from eval import run_ablation as ablation
from run_pipeline import run_pipeline
from tests.test_ablation import _shrink_cfg_for_smoke
from utils.config import load_config


def small_config(tmp_path):
    cfg = _shrink_cfg_for_smoke(load_config("configs/imu_esp32.yaml"), exp_name="isolated", qat_epochs=1)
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
        assert not guard["reads"] and not decision["selected_configuration"]
        assert {rec["status"] for rec in decision["rejected"]} == {"unverified"}
    else:
        assert guard["reads"] and decision["provisional"]
        assert decision["runtime"] in ("litert_cpu", "eager_int8_proxy")
        assert all(r["configuration"].startswith(("+ PTQ", "+ QAT")) for r in decision["validation_ranking"])


def test_pipeline_export_never_reads_test_without_final_benchmark(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    cfg["benchmark"]["enabled"] = False
    bundle = build_dataloaders(cfg)
    guard = guard_test_data(bundle, monkeypatch)
    monkeypatch.setattr("run_pipeline.build_dataloaders", lambda _: bundle)
    result = run_pipeline(cfg)
    assert result["stages"]["export_edge"]["result"]["test_sample"]["split"] == "val"
    assert not guard["reads"]
