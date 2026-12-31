"""Host-only firmware initialization tests. No ESP-IDF or board required."""

import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
MAIN = TESTS.parent / "examples/esp32_imu/main"
C3 = "CONFIG_IDF_TARGET_ESP32C3"
SUPERMINI = "CONFIG_EDGE_C3_SUPERMINI"
USB = "CONFIG_EDGE_USB_QUALIFICATION"


@pytest.mark.parametrize(
    "flags,sda,scl",
    [
        ([], 21, 22),
        ([C3], 8, 9),
        ([C3, SUPERMINI], 6, 7),
        ([C3, USB], 6, 7),
        ([C3, "MPU6050_I2C_SDA_PIN=4", "MPU6050_I2C_SCL_PIN=5"], 4, 5),
        ([SUPERMINI], None, None),
        ([C3, USB, "MPU6050_I2C_SCL_PIN=9"], None, None),
        ([C3, SUPERMINI, "MPU6050_I2C_SDA_PIN=8"], None, None),
    ],
)
def test_sensor_startup(tmp_path, flags, sda, scl):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Needs C++17")
    for name in (
        "driver/i2c.h",
        "freertos/FreeRTOS.h",
        "freertos/task.h",
        "esp_err.h",
        "sdkconfig.h",
        "sensor_params.h",
    ):
        header = tmp_path / name
        header.parent.mkdir(exist_ok=True)
        header.touch()
    exe = tmp_path / "sensor.exe"
    build = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            tmp_path,
            "-I",
            MAIN,
            "-DMPU6050_I2C_ADDR=0x69",
            f"-DSDA={sda or 0}",
            f"-DSCL={scl or 0}",
            *(f"-D{flag}" for flag in flags),
            TESTS / "mpu6050_init.cpp",
            "-o",
            exe,
        ],
        capture_output=True,
        text=True,
    )
    if sda is None:
        assert build.returncode and "SuperMini wiring" in build.stderr
        return
    assert build.returncode == 0, build.stderr
    lines = subprocess.check_output([exe], text=True, timeout=10).splitlines()
    operations = (
        "who_am_i",
        "bus_config",
        "driver_install",
        "who_am_i_read",
        "wake",
        "dlpf",
        "sample_rate",
        "accel_range",
        "gyro_range",
    )
    for index, (line, op) in enumerate(zip(lines, operations, strict=True)):
        prefix = f"@test EDGE_FAIL stage=imu_init op={op} sda={sda} scl={scl} addr=0x69 err="
        assert line == prefix + ("0x107" if index else "0x108 expected=0x68 observed=0x69")
