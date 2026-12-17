#!/usr/bin/env bash
# Usage: bash firmware/build.sh esp32c3 [live|selftest] [NEW_OUTPUT_DIRECTORY]
set -eo pipefail
chip=${1:?expected esp32 or esp32c3}
mode=${2:-selftest}
case "$chip" in esp32|esp32c3) ;; *) exit 2 ;; esac
case "$mode" in selftest|live) ;; *) exit 2 ;; esac
src=$(cd "$(dirname "$0")" && pwd)
if [[ $(idf.py --version) != "ESP-IDF v5.3.2" ]]; then
    echo "Activate ESP-IDF v5.3.2 first" >&2
    exit 2
fi
root=${3:-"build-$chip-$mode"}
mkdir "$root"
cp -R "$src/main" "$src/CMakeLists.txt" "$src/sdkconfig.defaults" "$root/"
cp "$src/locks/$chip.lock" "$root/dependencies.lock"
if [[ $mode == live ]]; then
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
