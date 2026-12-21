"""Check CI cross-build evidence inside the pinned IDF container. No device I/O."""

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "examples/esp32_imu/locks/esp32c3.lock"
FLASH_CAP = 256 * 1024


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiler_defines(project):
    # Reuse the actual translation unit's flags. The manifest alone hardcodes the pins.
    commands = json.loads((project / "build/compile_commands.json").read_bytes())
    main = (project / "main/main.cpp").resolve()
    (entry,) = [row for row in commands if Path(row["file"]).resolve() == main]
    args = shlex.split(entry["command"])
    args[args.index("-o") + 1] = "-"
    args[args.index("-c")] = "-E"
    dump = subprocess.check_output([*args, "-dM"], cwd=entry["directory"], text=True)
    return dict(re.findall(r"^#define (\w+) (\d+)$", dump, re.MULTILINE))


def verify(bundle, project):
    build = project / "build"
    image = build / "esp32_imu_classifier.bin"
    report = json.loads((build / "acceptance.json").read_bytes())
    defines = compiler_defines(project)
    for name in (
        "IDF_TARGET_ESP32C3",
        "ESP_CONSOLE_USB_SERIAL_JTAG",
        "ESP_CONSOLE_SECONDARY_NONE",
        "EDGE_USB_QUALIFICATION",
        "EDGE_LIVE_IMU",
        "EDGE_RECORD_IMU",
    ):
        if defines.get(f"CONFIG_{name}") != "1":
            raise ValueError(f"Missing effective configuration: {name}")
    pins = (int(defines["MPU6050_I2C_SDA_PIN"]), int(defines["MPU6050_I2C_SCL_PIN"]))
    if pins != (6, 7):
        raise ValueError(f"Unexpected SuperMini GPIOs: {pins}")
    if (
        defines.get("CONFIG_EDGE_BENCH_RUNS") != "100"
        or defines.get("CONFIG_EDGE_LOGIT_TOLERANCE") != "1"
    ):
        raise ValueError("Unexpected USB benchmark or golden settings")

    size = image.stat().st_size
    if not 0 < size <= FLASH_CAP:
        raise ValueError(f"Invalid application size: {size}")
    if sha(project / "dependencies.lock") != sha(LOCK):
        raise ValueError("Resolved components differ from the pinned ESP32-C3 lock")
    digest = sha(image)
    if (build / "firmware.sha256").read_text().split() != [digest, f"build/{image.name}"]:
        raise ValueError("Application digest mismatch")
    meta = json.loads((bundle / "metadata.json").read_bytes())
    resources = meta["hardware"]["resources"]
    model = bundle / "model_int8.tflite"
    if sha(model) != resources["sha256"] or image.read_bytes().count(model.read_bytes()) != 1:
        raise ValueError("Embedded model mismatch")
    expected = {
        "chip": "esp32c3",
        "mode": "live",
        "idf": "5.3.2",
        "usb_protocol": "c3usb-v1",
        "sda": pins[0],
        "scl": pins[1],
        "flash_limit_bytes": FLASH_CAP,
        "flash_pass": True,
        "flash_bytes": size,
        "application_sha256": digest,
        "sdkconfig_sha256": sha(project / "sdkconfig"),
        "lock_sha256": sha(LOCK),
        "linker_map_sha256": sha(image.with_suffix(".map")),
        "golden_sha256": sha(project / "main/test_sample.h"),
        "arena_capacity": int(defines["CONFIG_EDGE_ARENA_BYTES"]),
        "logit_tolerance": int(defines["CONFIG_EDGE_LOGIT_TOLERANCE"]),
        "hop": int(defines["CONFIG_EDGE_WINDOW_HOP"]),
        "queue_depth": int(defines["CONFIG_EDGE_QUEUE_DEPTH"]),
    }
    if expected["golden_sha256"] != resources["acceptance"]["golden_sha256"]:
        raise ValueError("Golden header mismatch")
    sections = report["sections"]
    if not {"dram0.data", "dram0.bss", "iram0.text"} <= sections.keys() or any(
        type(size) is not int or size < 0 for size in sections.values()
    ):
        raise ValueError("Invalid linked RAM sections")
    expected["static_ram_bytes"] = sum(sections.values())
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise ValueError(f"Invalid USB acceptance field: {key}")
    print(f"Cross-build only, no physical qualification. {size} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
