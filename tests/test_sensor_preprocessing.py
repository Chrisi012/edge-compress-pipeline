"""Run the actual firmware preprocessing code against independent raw IMU vectors."""

import importlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from utils.config import load_config

export = importlib.import_module("stages.4_export_edge")


@pytest.mark.parametrize("body", [True, False])
def test_mpu6050_stream(tmp_path: Path, body: bool) -> None:
    cfg = load_config("configs/imu_esp32_uci_har.yaml" if body else "configs/imu_esp32.yaml")
    mean = np.array([0, 0, 0, 0.03, -0.02, 0.0], dtype=np.float32)
    std = np.array([0.2, 0.1, 0.1, 0.4, 0.35, 0.25], dtype=np.float32)
    info = export.generate_sensor_params_header(
        tmp_path / "sensor_params.h", cfg["model"], {"mean": mean.tolist(), "std": std.tolist()},
        dataset_type=cfg["dataset"]["type"], sample_rate_hz=cfg["dataset"]["sample_rate_hz"],
        sensor_axes=[2, -1, 3],
    )
    assert info["gyroscope"] == ("rad/s" if body else "deg/s")
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    source = tmp_path / "probe.cpp"
    source.write_text("""
#include <iostream>
#include "imu_preprocessing.h"
int main() {
  esp32_imu::ImuPreprocessor filter;
  float raw[6];
  int8_t output[6];
  while (std::cin >> raw[0] >> raw[1] >> raw[2] >> raw[3] >> raw[4] >> raw[5]) {
    filter.Convert(raw, output, 0.0625f, -3);
    for (auto v : output) std::cout << int(v) << ' ';
  }
  return QuantizeNormalizedToInt8(0.5f, 1.f, 0) != 0 ||
         QuantizeNormalizedToInt8(-2.5f, 1.f, 0) != -2;
}
""", encoding="utf-8")
    exe = tmp_path / "probe"
    subprocess.run([compiler, "-std=c++17", "-Iexamples/esp32_imu/main", f"-I{tmp_path}",
                    str(source), "-o", str(exe)], check=True)
    raw = np.tile([0., 0., 1., 0., 0., 0.], (260, 1))
    raw[12:] = [0.2, -0.17, 0.91, 30, -15, 20]
    raw[-1, 3:] = [-230, 240, 250]
    result = subprocess.run([str(exe)], input=" ".join(map(str, raw.flatten())),
                            text=True, capture_output=True, check=True)
    actual = np.fromstring(result.stdout, sep=" ").reshape(-1, 6)
    expected = raw[:, [1, 0, 2, 4, 3, 5]] * [1, -1, 1, 1, -1, 1]
    if body:
        expected[:, 3:] = np.deg2rad(expected[:, 3:])
        gravity = expected[0, :3].copy()
        for row in expected:
            gravity += (1 - np.exp(-2 * np.pi * 0.3 / 50)) * (row[:3] - gravity)
            row[:3] -= gravity
    codes = np.clip(np.round((expected - mean) / std / 0.0625) - 3, -128, 127)
    np.testing.assert_array_equal(actual, codes)


def test_invalid_sensor_geometry(tmp_path: Path) -> None:
    cfg = load_config("configs/imu_esp32_uci_har.yaml")
    with pytest.raises(ValueError, match="right-handed"):
        export.generate_sensor_params_header(tmp_path / "sensor_params.h", cfg["model"],
                                             sensor_axes=[1, 3, 2])
