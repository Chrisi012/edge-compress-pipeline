"""Unit and integration tests for IMU sensor-noise and vision radiometric robustness."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.robustness import (
    _random_so3_rotation,
    apply_imu_perturbation,
    apply_vision_perturbation,
    run_robustness_suite,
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
    cfg_esp = load_config("configs/imu_esp32.yaml")
    cfg_esp["experiment"].update(name="rob_esp", artifacts_dir=str(tmp_path))
    cfg_esp["dataset"]["splits"] = {"train": 32, "val": 10, "calibration": 10, "test": 16}
    cfg_esp["stages"]["train_base"]["epochs"] = 1
    cfg_esp["stages"]["retrain"]["epochs"] = 1
    cfg_esp["stages"]["quantize_qat"]["qat"]["epochs"] = 1
    cfg_esp["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 0
    cfg_esp["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1
    cfg_esp["benchmark"]["enabled"] = False
    run_pipeline(cfg_esp)

    esp_plot = tmp_path / "rob_esp.png"
    esp_rep = run_robustness_suite(
        cfg_esp,
        experiment_dirs=[tmp_path / "rob_esp"],
        output_dir=tmp_path / "rob_esp_out",
        perturbations={"gaussian_noise": [0.2], "mounting_rotation": [15.0]},
        plot_path=esp_plot,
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
    )
    assert gpu_plot.is_file() and gpu_plot.stat().st_size > 5_000
    assert {"FP32 Base", "ONNX FP16 (ORT)", "ONNX INT8 QDQ (ORT)"} <= set(gpu_rep["models"])
