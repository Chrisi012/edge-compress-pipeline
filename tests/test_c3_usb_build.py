"""Cross-build fixtures only. No device or physical campaign required."""

import json

import pytest

from scripts import check_c3_usb_build as usb


@pytest.fixture
def build(tmp_path, monkeypatch):
    folder = tmp_path / "build"
    folder.mkdir()
    main = tmp_path / "main"
    main.mkdir()
    image = folder / "esp32_imu_classifier.bin"
    model = tmp_path / "model_int8.tflite"
    model.write_bytes(b"fixture-model")
    image.write_bytes(model.read_bytes().ljust(256 * 1024, b"\0"))
    config = tmp_path / "sdkconfig"
    config.write_text("fixture")
    lock = tmp_path / "dependencies.lock"
    lock.write_bytes(usb.LOCK.read_bytes())
    header = main / "test_sample.h"
    header.write_text("golden")
    image.with_suffix(".map").write_text("map")
    (folder / "firmware.sha256").write_text(f"{usb.sha(image)}  build/{image.name}\n")
    resources = {"sha256": usb.sha(model), "acceptance": {"golden_sha256": usb.sha(header)}}
    (tmp_path / "metadata.json").write_text(json.dumps({"hardware": {"resources": resources}}))
    report = dict(
        chip="esp32c3",
        mode="live",
        idf="5.3.2",
        usb_protocol="c3usb-v1",
        sda=6,
        scl=7,
        flash_limit_bytes=262144,
        flash_bytes=262144,
        flash_pass=True,
        application_sha256=usb.sha(image),
        golden_sha256=usb.sha(header),
        linker_map_sha256=usb.sha(image.with_suffix(".map")),
        sdkconfig_sha256=usb.sha(config),
        lock_sha256=usb.sha(lock),
        sections={"dram0.data": 2, "dram0.bss": 4, "iram0.text": 6},
        static_ram_bytes=12,
        arena_capacity=16384,
        logit_tolerance=1,
        hop=64,
        queue_depth=64,
    )
    (folder / "acceptance.json").write_text(json.dumps(report))
    flags = dict(
        CONFIG_IDF_TARGET_ESP32C3="1",
        CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG="1",
        CONFIG_ESP_CONSOLE_SECONDARY_NONE="1",
        CONFIG_EDGE_USB_QUALIFICATION="1",
        CONFIG_EDGE_LIVE_IMU="1",
        CONFIG_EDGE_RECORD_IMU="1",
        MPU6050_I2C_SDA_PIN="6",
        MPU6050_I2C_SCL_PIN="7",
        CONFIG_EDGE_ARENA_BYTES="16384",
        CONFIG_EDGE_BENCH_RUNS="100",
        CONFIG_EDGE_LOGIT_TOLERANCE="1",
        CONFIG_EDGE_WINDOW_HOP="64",
        CONFIG_EDGE_QUEUE_DEPTH="64",
    )
    monkeypatch.setattr(usb, "compiler_defines", lambda _: flags)
    return flags


def test_usb_exact_cap_and_overrun(tmp_path, build):
    usb.verify(tmp_path, tmp_path)
    with (tmp_path / "build/esp32_imu_classifier.bin").open("ab") as image:
        image.write(b"x")
    with pytest.raises(ValueError, match="application size"):
        usb.verify(tmp_path, tmp_path)


@pytest.mark.parametrize(
    "flag",
    [
        "MPU6050_I2C_SDA_PIN",
        "MPU6050_I2C_SCL_PIN",
        "CONFIG_EDGE_USB_QUALIFICATION",
        "CONFIG_EDGE_LOGIT_TOLERANCE",
        "CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG",
    ],
)
def test_manifest_cannot_override_compiler(tmp_path, build, flag):
    build[flag] = "0"
    with pytest.raises(ValueError):
        usb.verify(tmp_path, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("application_sha256", "0" * 64),
        ("usb_protocol", None),
        ("flash_limit_bytes", 262145),
        ("flash_pass", 1),
        ("scl", 9),
        ("golden_sha256", ""),
        ("static_ram_bytes", 0),
    ],
)
def test_stale_manifest(tmp_path, build, key, value):
    path = tmp_path / "build/acceptance.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), key: value}))
    with pytest.raises(ValueError, match=key):
        usb.verify(tmp_path, tmp_path)


@pytest.mark.parametrize(
    "file",
    [
        "dependencies.lock",
        "sdkconfig",
        "build/firmware.sha256",
        "build/esp32_imu_classifier.map",
        "main/test_sample.h",
        "model_int8.tflite",
    ],
)
def test_changed_build_inputs(tmp_path, build, file):
    (tmp_path / file).write_bytes(b"changed")
    with pytest.raises(ValueError):
        usb.verify(tmp_path, tmp_path)
