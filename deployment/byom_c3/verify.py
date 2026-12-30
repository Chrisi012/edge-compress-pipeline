"""Verify the independently pinned project and its local ESP-IDF cross-build."""

import argparse
import hashlib
import json
import re
from pathlib import Path

CAP = 256 * 1024
ARTIFACTS = (
    "sdkconfig",
    "build/byom.bin",
    "build/byom.elf",
    "build/byom.map",
    "build/bootloader/bootloader.bin",
    "build/partition_table/partition-table.bin",
    "build/flash_args",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_project(root, pin, built=False):
    data = (root / "manifest.json").read_bytes()
    require(sha(data) == pin, "Wrong generator manifest SHA-256")
    manifest = json.loads(data)
    expected = manifest["files"]
    allowed = set(expected) | {"manifest.json"}
    if built:
        allowed.update(("sdkconfig", "sdkconfig.old", "build", "managed_components"))
    for d in (root, root / "main"):
        for p in d.iterdir():
            key = p.relative_to(root).as_posix()
            require(
                not p.is_symlink() and (key == "main" or key in allowed),
                f"Unexpected project entry {key}",
            )
    for name, value in expected.items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and path.is_file()
            and sha(path.read_bytes()) == value,
            f"Changed source {name}",
        )
    payload = b"".join(
        (root / name).read_bytes() for name in ("model.tflite", "inputs.bin", "outputs.bin")
    )
    require(sha(payload) == manifest["payload_sha256"], "Payload mismatch")
    return payload


def build_report(root, pin):
    payload = verify_project(root, pin, built=True)
    config = (root / "sdkconfig").read_text().splitlines()
    require("CONFIG_IDF_TARGET_ESP32C3=y" in config, "Wrong chip")
    image = (root / "build/byom.bin").read_bytes()
    require(0 < len(image) <= CAP, "Application exceeds 256 KiB Flash")
    require(image.count(payload) == 1, "Missing or duplicate model and golden payload")
    hashes = {name: sha((root / name).read_bytes()) for name in ARTIFACTS}
    require(image[176:208].hex() == hashes["build/byom.elf"], "Application ELF mismatch")
    # Ignore .dram0.dummy which aliases IRAM on C3.
    sections = {
        name: int(value, 16)
        for name, value in re.findall(
            r"^\.(iram0\.(?:vectors|text|data|bss)|dram0\.(?:data|bss)|noinit)\s+0x\w+\s+(0x\w+)",
            (root / "build/byom.map").read_text(),
            re.M,
        )
    }
    require(
        {"dram0.data", "dram0.bss", "iram0.text"} <= sections.keys(), "Missing linked RAM sections"
    )
    require(sum(sections.values()) <= 256 * 1024, "Linked static RAM exceeds SRAM budget")
    return dict(
        schema_version="1.0",
        target="esp32c3",
        idf="5.3.2",
        manifest_sha256=pin,
        artifacts=hashes,
        application_flash_bytes=len(image),
        application_flash_limit_bytes=CAP,
        static_ram_bytes=sum(sections.values()),
        verification="cross_build_only",
        hardware_qualification="not_assessed",
        device_parity="not_run",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", metavar="BUILD_REPORT_SHA256")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not args.record and args.check is None:
        verify_project(root, args.manifest_sha256)
        return
    report = build_report(root, args.manifest_sha256)
    path = root / "build/build-report.json"
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if args.record:
        with path.open("xb") as f:
            f.write(data)
    else:
        require(path.read_bytes() == data and sha(data) == args.check, "Build report mismatch")
    print(
        f"Cross-build only. Flash {report['application_flash_bytes']} B. Report SHA-256 {sha(data)}"
    )


if __name__ == "__main__":
    main()
