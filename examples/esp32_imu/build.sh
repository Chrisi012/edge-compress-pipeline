#!/usr/bin/env bash
# Usage: bash firmware/build.sh esp32c3 [live|selftest|supermini-live|usb-qualification] [NEW_OUTPUT_DIRECTORY]
set -eo pipefail
chip=${1:?expected esp32 or esp32c3}
mode=${2:-selftest}
case "$chip" in esp32|esp32c3) ;; *) exit 2 ;; esac
case "$mode" in
    selftest|live) ;;
    supermini-live|usb-qualification) [[ $chip == esp32c3 ]] || exit 2 ;;
    *) exit 2 ;;
esac
src=$(cd "$(dirname "$0")" && pwd)
if [[ $(idf.py --version) != "ESP-IDF v5.3.2" ]]; then
    echo "Activate ESP-IDF v5.3.2 first" >&2
    exit 2
fi
root=${3:-"build-$chip-$mode"}
mkdir "$root"
cp -R "$src/main" "$src/CMakeLists.txt" "$src/sdkconfig.defaults" "$root/"
cp "$src/locks/$chip.lock" "$root/dependencies.lock"
if [[ $mode == supermini-live ]]; then
    printf '\nCONFIG_EDGE_C3_SUPERMINI=y\n' >> "$root/sdkconfig.defaults"
fi
if [[ $mode == usb-qualification ]]; then
    printf '\nCONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y\nCONFIG_ESP_CONSOLE_SECONDARY_NONE=y\nCONFIG_EDGE_USB_QUALIFICATION=y\n' >> "$root/sdkconfig.defaults"
fi
if [[ $mode != selftest ]]; then
    printf '\nCONFIG_EDGE_LIVE_IMU=y\nCONFIG_EDGE_RECORD_IMU=y\n' >> "$root/sdkconfig.defaults"
fi
cd "$root"
export IDF_TARGET=$chip
idf.py build
python - "$src/locks/$chip.lock" <<'PY'
import sys, yaml
def versions(path):
    with open(path) as f:
        lock = yaml.safe_load(f)
    return lock["target"], {k: (v["version"], v.get("component_hash"))
                            for k, v in lock["dependencies"].items()}
if versions(sys.argv[1]) != versions("dependencies.lock"):
    raise SystemExit("Unexpected component version or content hash")
PY
idf.py size | tee build/size.txt
sha256sum build/esp32_imu_classifier.bin > build/firmware.sha256
python - "$chip" "$mode" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

chip, mode = sys.argv[1:]
image = Path("build/esp32_imu_classifier.bin")
link = image.with_suffix(".map")
# ESP32-C3 .dram0.dummy aliases IRAM and must never be charged twice.
sections = {name: int(size, 16) for name, size in re.findall(
    r"^\.(iram0\.(?:vectors|text|data|bss)|dram0\.(?:data|bss)|noinit)\s+0x\w+\s+(0x\w+)",
    link.read_text(), re.M)}
if not {"dram0.data", "dram0.bss", "iram0.text"} <= sections.keys():
    raise SystemExit("Missing linked RAM sections")
cfg = dict(re.findall(r"^CONFIG_EDGE_(\w+)=(\d+)$", Path("sdkconfig").read_text(), re.M))
size = image.stat().st_size
report = dict(chip=chip, mode="selftest" if mode == "selftest" else "live",
              idf="5.3.2", application_sha256=sha(image),
              flash_bytes=size, flash_limit_bytes=256*1024,
              flash_pass=size <= 256*1024 if mode != "selftest" else None,
              sdkconfig_sha256=sha("sdkconfig"), lock_sha256=sha("dependencies.lock"),
              linker_map_sha256=sha(link), golden_sha256=sha("main/test_sample.h"),
              sections=sections, static_ram_bytes=sum(sections.values()),
              arena_capacity=int(cfg["ARENA_BYTES"]), logit_tolerance=int(cfg["LOGIT_TOLERANCE"]),
              hop=int(cfg["WINDOW_HOP"]), queue_depth=int(cfg["QUEUE_DEPTH"]))
if mode == "supermini-live":
    config = Path("sdkconfig").read_text().splitlines()
    if "CONFIG_EDGE_C3_SUPERMINI=y" not in config or "CONFIG_EDGE_USB_QUALIFICATION=y" in config:
        raise SystemExit("Expected standalone SuperMini live wiring")
    report.update(sda=6, scl=7)
if mode == "usb-qualification":
    config = Path("sdkconfig").read_text().splitlines()
    for key in ("ESP_CONSOLE_USB_SERIAL_JTAG", "ESP_CONSOLE_SECONDARY_NONE",
                "EDGE_LIVE_IMU", "EDGE_RECORD_IMU", "EDGE_USB_QUALIFICATION"):
        if f"CONFIG_{key}=y" not in config:
            raise SystemExit(f"Missing USB qualification option: {key}")
    report.update(usb_protocol="c3usb-v1", sda=6, scl=7)
Path("build/acceptance.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
if report["flash_pass"] is False:
    raise SystemExit("Live application exceeds 256 KiB Flash acceptance limit")
PY
