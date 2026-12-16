"""Exercise the actual resume paths, including same-name data replacements."""

import copy
import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

from data import build_dataloaders
from eval import benchmark
from run_pipeline import run_pipeline
from utils import StageArtifactManager, load_config
from utils.artifacts import validate_checkpoint_contract

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")


def test_eurosat_resume_requires_identical_partition_and_contents(tmp_path: Path) -> None:
    cfg = load_config("configs/gpu_sbc_eurosat.yaml")
    cfg["experiment"].update(name="resume", artifacts_dir=str(tmp_path))
    path = tmp_path / "rgb.npz"
    cfg["data"]["dataset_path"] = str(path)
    cfg["dataset"]["splits"] = dict(train=20, val=10, calibration=10, test=10)
    cfg["stages"]["train_base"]["epochs"] = 1
    x = np.random.default_rng(42).integers(256, size=(50, 3, 64, 64), dtype=np.uint8)
    labels = np.arange(len(x)) % 10
    np.savez(path, X=x, y=labels)
    mgr = StageArtifactManager("resume", tmp_path)
    stage0.run(cfg, mgr)
    ckpt = mgr.load_checkpoint("base_fp32.pth")
    manifest = ckpt["provenance"]["run"]
    assert manifest["splits"]["test"]["samples"] == 10
    assert manifest["standardizer"] == ckpt["extra"]["standardizer"]
    for settings in cfg["stages"].values():
        settings["enabled"] = False
    cfg["benchmark"]["enabled"] = False
    run_pipeline(cfg)
    for field in ("seed", "class_names", "normalize", "split_seed"):
        changed = copy.deepcopy(cfg)
        if field == "seed":
            changed["experiment"]["seed"] = 123
        elif field == "class_names":
            changed["dataset"]["class_names"].reverse()
        elif field == "split_seed":
            changed["dataset"]["split_seed"] = 123
        else:
            changed["dataset"]["normalize"] = False
        with pytest.raises(ValueError, match="provenance mismatch"):
            run_pipeline(changed)
    x[0, 0, 0, 0] ^= 1
    np.savez(path, X=x, y=labels)
    cfg["benchmark"]["enabled"] = True
    with pytest.raises(ValueError, match="provenance mismatch"):
        benchmark.run(cfg, mgr)


def test_parent_and_schema_required_on_resume(tmp_path: Path) -> None:
    cfg = load_config("configs/imu_esp32.yaml")
    cfg["stages"]["train_base"]["epochs"] = 1
    cfg["dataset"]["splits"] = dict(train=32, val=10, test=10, calibration=10)
    mgr = StageArtifactManager("parents", tmp_path)
    bundle = build_dataloaders(cfg)
    stage0.run(cfg, mgr, bundle)
    stage1.run(cfg, mgr, bundle)
    base = mgr.load_checkpoint("base_fp32.pth")
    for field in ("schema_version", "arch_config"):
        with pytest.raises((KeyError, ValueError), match=field):
            validate_checkpoint_contract({k: v for k, v in base.items() if k != field})
    base["metrics"]["test_accuracy"] = -1
    torch.save(base, mgr.checkpoint_path("base_fp32.pth"))
    with pytest.raises(ValueError, match="Upstream checkpoint changed"):
        mgr.load_checkpoint("pruned_model.pth")
    del base["provenance"]
    torch.save(base, mgr.checkpoint_path("base_fp32.pth"))
    with pytest.raises(ValueError, match="provenance mismatch"):
        stage1.run(cfg, mgr, bundle)


def test_training_order_independent_of_split_and_initialization() -> None:
    cfg = load_config("configs/gpu_sbc.yaml")
    cfg["dataset"].update(split_seed=17, splits=dict(train=50, val=10, calibration=10, test=10))
    cfg["experiment"]["order_seed"] = 12
    a = build_dataloaders(cfg)
    cfg["experiment"]["seed"] += 1
    b = build_dataloaders(cfg)
    cfg["experiment"]["order_seed"] += 1
    c = build_dataloaders(cfg)
    assert torch.equal(a.datasets["train"].x, b.datasets["train"].x)
    assert torch.equal(a.datasets["test"].x, c.datasets["test"].x)
    order = list(a.train_loader.sampler)
    assert order == list(b.train_loader.sampler)
    assert order != list(c.train_loader.sampler)
