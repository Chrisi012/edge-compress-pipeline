"""Unit and integration tests for IMU sensor-noise and vision radiometric robustness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from eval.robustness import (
    _random_so3_rotation,
    apply_imu_perturbation,
    apply_vision_perturbation,
    run_robustness_suite,
    stratified_indices,
)
from run_pipeline import run_pipeline
from utils import load_config


def test_imu_perturbations_determinism_so3_and_types() -> None:
    """Verify IMU perturbations are deterministic, preserve SO(3) norm, and reject unknown kinds."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 6, 64)).astype(np.float32)
    ch_std = np.ones(6, dtype=np.float32)

    rot = _random_so3_rotation(15.0, np.random.default_rng(11))
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-5)
    assert np.isclose(float(np.linalg.det(rot)), 1.0, atol=1e-5)

    for kind, sev in (
        ("clean", 0.0),
        ("gaussian_noise", 0.25),
        ("bias_drift", 0.30),
        ("axis_scale", 0.20),
        ("mounting_rotation", 15.0),
        ("transient_spikes", 2.0),
        ("sample_dropout", 0.15),
    ):
        a = apply_imu_perturbation(x, kind, sev, channel_std=ch_std, seed=123)
        b = apply_imu_perturbation(x, kind, sev, channel_std=ch_std, seed=123)
        np.testing.assert_array_equal(a, b)
        assert a.shape == x.shape and a.dtype == np.float32
        assert np.all(np.isfinite(a))
        if kind == "mounting_rotation":
            # 3D Euclidean vector norm of accel and gyro triads is invariant under SO(3) rotation.
            np.testing.assert_allclose(
                np.linalg.norm(a[:, :3, :], axis=1),
                np.linalg.norm(x[:, :3, :], axis=1),
                atol=1e-4,
            )
            np.testing.assert_allclose(
                np.linalg.norm(a[:, 3:, :], axis=1),
                np.linalg.norm(x[:, 3:, :], axis=1),
                atol=1e-4,
            )

    with pytest.raises(ValueError, match="Unsupported IMU perturbation"):
        apply_imu_perturbation(x, "bogus", 0.1, channel_std=ch_std)


def test_vision_radiometric_perturbations_bounds_and_determinism() -> None:
    """Verify radiometric shifts stay strictly within [0, 1] and replay deterministically."""
    rng = np.random.default_rng(13)
    x = rng.uniform(0.0, 1.0, size=(8, 3, 32, 32)).astype(np.float32)

    for kind, sev in (
        ("clean", 0.0),
        ("brightness_shift", 0.15),
        ("contrast_haze", 0.35),
        ("gamma_shift", 1.5),
        ("radiometric_noise", 0.08),
        ("channel_gain", 0.20),
        ("hot_pixels", 0.02),
    ):
        a = apply_vision_perturbation(x, kind, sev, seed=77)
        b = apply_vision_perturbation(x, kind, sev, seed=77)
        np.testing.assert_array_equal(a, b)
        assert a.shape == x.shape and a.dtype == np.float32
        assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0

    with pytest.raises(ValueError, match="Unsupported vision perturbation"):
        apply_vision_perturbation(x, "bogus", 0.1)


def test_robustness_suite_end_to_end_esp32_and_gpu_sbc(tmp_path: Path) -> None:
    """Smoke test full robustness suite JSON, Markdown, and plot generation for both targets."""
    # 1. ESP32 target
    # Exercise robustness on the same gated model as the CI deployment.
    # A one-batch fit with only ten calibration windows can fail ONNX parity.
    cfg_esp = load_config("configs/ci/imu_esp32_ci.yaml")
    cfg_esp["experiment"].update(name="rob_esp", artifacts_dir=str(tmp_path))
    cfg_esp["benchmark"]["enabled"] = False
    run_pipeline(cfg_esp)

    esp_plot = tmp_path / "rob_esp.png"
    esp_rep = run_robustness_suite(
        cfg_esp,
        experiment_dirs=[tmp_path / "rob_esp"],
        output_dir=tmp_path / "rob_esp_out",
        perturbations={"gaussian_noise": [0.2], "mounting_rotation": [15.0]},
        plot_path=esp_plot,
        eager_only=importlib.util.find_spec("ai_edge_litert") is None,
    )
    assert esp_plot.is_file() and esp_plot.stat().st_size > 5_000
    assert (tmp_path / "rob_esp_out" / "robustness_table.md").is_file()
    loaded_esp = json.loads((tmp_path / "rob_esp_out" / "robustness_report.json").read_text())
    assert "FP32 Base" in loaded_esp["models"] and "INT8 QAT (PyTorch)" in loaded_esp["models"]
    assert len(loaded_esp["results"]) == 3  # clean + 2 perturbations
    assert "overall_summary" in esp_rep

    # 2. GPU/SBC target
    cfg_gpu = load_config("configs/gpu_sbc.yaml")
    cfg_gpu["experiment"].update(name="rob_gpu", artifacts_dir=str(tmp_path))
    cfg_gpu["dataset"]["splits"] = {"train": 40, "val": 10, "calibration": 10, "test": 16}
    cfg_gpu["stages"]["train_base"]["epochs"] = 1
    cfg_gpu["stages"]["retrain"]["epochs"] = 1
    cfg_gpu["stages"]["quantize_qat"]["qat"]["epochs"] = 1
    cfg_gpu["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 0
    cfg_gpu["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1
    cfg_gpu["benchmark"]["enabled"] = False
    run_pipeline(cfg_gpu)

    gpu_plot = tmp_path / "rob_gpu.png"
    gpu_rep = run_robustness_suite(
        cfg_gpu,
        experiment_dirs=[tmp_path / "rob_gpu"],
        output_dir=tmp_path / "rob_gpu_out",
        perturbations={"brightness_shift": [0.1], "contrast_haze": [0.3]},
        plot_path=gpu_plot,
        max_samples=12,
        perturbation_seeds=[4, 9],
        confirmation_seeds=[17, 26],
    )
    assert gpu_plot.is_file() and gpu_plot.stat().st_size > 5_000
    assert {"FP32 Base", "ONNX FP16 (ORT)", "ONNX INT8 QDQ (ORT)"} <= set(gpu_rep["models"])

    panel = gpu_rep["confirmation"]
    assert panel["perturbation_seeds"] == [17, 26]
    for name in gpu_rep["models"]:
        for run in (panel, gpu_rep):
            summary = run["overall_summary"][name]
            assert summary["worst_macro_f1_pct"] == min(
                row["models"][name]["macro_f1_pct"]["mean"] for row in run["results"][1:])
            assert set(summary["families"]) == {"brightness_shift", "contrast_haze"}
    assert gpu_rep["split"] == "val" and gpu_rep["num_test_samples"] is None
    assert gpu_rep["samples"] == 10 and len(set(gpu_rep["sample_indices"])) == 10
    assert min(gpu_rep["class_counts"]) >= 1
    stats = gpu_rep["results"][1]["models"]["FP32 Base"]
    runtime = gpu_rep["results"][1]["models"]["ONNX INT8 QDQ (ORT)"]["observations"][0]
    assert len(runtime) == 2 and 0 <= runtime[0]["agreement_pct"] <= 100
    assert stats["paired_vs_clean_pp"]["n"] == 1
    assert stats["paired_vs_clean_pp"]["t_pvalue_adjusted"] is None
    assert len(stats["observations"][0]) == 2
    assert sum(map(sum, stats["observations"][0][0]["confusion_matrix"])) == 10
    assert len(stats["observations"][0][0]["per_class"]) == 10
    kwargs = dict(experiment_dirs=[tmp_path / "rob_gpu"], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="Repeated"):
        run_robustness_suite(
            cfg_gpu, **{**kwargs, "experiment_dirs": kwargs["experiment_dirs"] * 2}
        )
    (tmp_path / "rob_gpu/model_fp16.onnx").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        run_robustness_suite(cfg_gpu, **kwargs)


def test_sampling_is_stratified_and_spreads_windows_over_subjects():
    y = np.repeat([0, 1], [60, 20])
    subjects = np.tile([11, 12, 13, 14], 20)
    ids = stratified_indices(y, 16, 185, subjects)
    np.testing.assert_array_equal(ids, stratified_indices(y, 16, 185, subjects))
    assert len(set(ids)) == 16 and np.bincount(y[ids]).tolist() == [12, 4]
    assert len(set(subjects[ids[y[ids] == 1]])) == 4
    assert not np.array_equal(ids, stratified_indices(y, 16, 186, subjects))
    with pytest.raises(ValueError):
        stratified_indices(y, 1, 0)


def imu(kind, severity, seed=2):
    return apply_imu_perturbation(np.ones((8, 6, 32), np.float32), kind, severity,
                                  channel_std=np.ones(6), seed=seed)


def test_missing_prefix_never_propagates_unobserved_first_value():
    assert np.all(imu("sample_dropout", 0.5)[0, :, :2] == 0)
    assert np.all(imu("sample_dropout", 1) == 0)


def test_spikes_nested_for_every_window():
    low, high = (imu("transient_spikes", n) - 1 for n in (1, 6))
    np.testing.assert_array_equal(low[low != 0], high[low != 0])


@pytest.mark.parametrize("kind,value", [
    ("unknown", 0), ("sample_dropout", 1.01), ("axis_scale", -0.02),
    ("transient_spikes", 1.4), ("bias_drift", float("nan")), ("clean", 1),
])
def test_bad_imu_severity(kind, value):
    with pytest.raises(ValueError):
        imu(kind, value)


def test_bad_vision_severity():
    for kind, value in [("translation", 1.9), ("hot_pixels", 2), ("radiometric_noise", -1)]:
        with pytest.raises(ValueError):
            apply_vision_perturbation(np.ones((1,3,4,4)),kind,value)
