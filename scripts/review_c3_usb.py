"""Verify a pinned synthetic C3 kit and replay one independently receipted physical session."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from deployment.evidence import digest, strict_json
from deployment.inference import predict, prepare, sha, verify
from deployment.recording import compare_cpp, read_capture, replay
from deployment.usb_session import campaign_token, panel, verify_build
from utils.config import load_config
from utils.hardware import assess, measurement_context, validate_campaign


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return strict_json(path.read_bytes())


def checksums(path):
    entries = {}
    for line in path.read_bytes().decode("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([\w.-]+(?:/[\w.-]+)*)", line)
        check(match is not None, "Malformed checksum inventory")
        value, name = match.groups()
        check(
            name not in entries and not {".", ".."}.intersection(name.split("/")),
            "Duplicate or unsafe inventory path",
        )
        entries[name] = value
    check(entries, "Empty checksum inventory")
    return entries


def inventory(root, name, pin, sidecars=None):
    """Match canonical relative names before opening anything named by a manifest."""
    check(not root.is_symlink() and not root.is_junction(), "Linked evidence root")
    files = set()
    for path in root.rglob("*"):
        check(not path.is_symlink() and not path.is_junction(), "Linked evidence")
        if not path.is_dir():
            check(path.is_file(), "Unexpected evidence type")
            files.add(path.relative_to(root).as_posix())
    check(name in files and sha(root / name) == pin, "Missing or changed inventory")
    entries = checksums(root / name)
    extras = sidecars or {}
    check(
        not set(entries).intersection(extras)
        and name not in entries
        and files == {*entries, *extras, name},
        "Incomplete or unexpected evidence inventory",
    )
    for file, value in (entries | extras).items():
        check(sha(root / file) == value, f"Changed evidence file {file}")
    return entries


def verify_attempt(run, receipt, context, context_sha):
    expected = {
        "evidence_kind",
        "device_id",
        "campaign_id",
        "context_sha256",
        "raw_sha256",
        "discovery_sha256",
        "results_sha256",
    }
    required = {"context.json", "raw.log", "discovery.log", "report.json", "campaign.json"}
    notes = {}
    if "legacy_evidence_sha256" in receipt:
        expected.update(("legacy_evidence_sha256", "notes"))
        required.add("decision.txt")
        notes = receipt["notes"]
        check(
            set(notes)
            == {"flash-verify.txt", "flash-write.txt", "lab-notes.txt", "programming-notes.txt"},
            "Wrong legacy sidecars",
        )
        check(isinstance(receipt["legacy_evidence_sha256"], str), "Missing legacy seal")
    check(
        set(receipt) == expected
        and receipt["evidence_kind"] == "physical"
        and receipt["campaign_id"] == context["campaign_id"]
        and receipt["context_sha256"] == context_sha,
        "Unverified origin or stale context",
    )
    files = inventory(run, "RESULTS.sha256", receipt["results_sha256"], notes)
    check(
        set(files) == required
        and files["context.json"] == context_sha
        and files["raw.log"] == receipt["raw_sha256"]
        and files["discovery.log"] == receipt["discovery_sha256"],
        "Wrong acquisition evidence",
    )
    raw = (run / "raw.log").read_bytes().decode("ascii")
    discovery = (run / "discovery.log").read_bytes()
    beacon = re.search(rb"(?:^|\n)EDGE_ARM ([0-9a-f]{8})\r?\n\Z", discovery)
    check(
        beacon
        and discovery.count(b"EDGE_") == 1
        and b"abort()" not in discovery
        and raw.startswith(f"@{beacon[1].decode()}.{campaign_token(context)} EDGE_BEGIN"),
        "Mixed discovery or wrong boot",
    )
    report = read(run / "report.json")
    check(report["capture"] == raw, "Changed raw capture")
    campaign = read(run / "campaign.json")
    check(digest(campaign["records"]) == digest([{"report": report}]), "Wrong campaign report")
    return report, campaign


def validation_disposition(host, predictions):
    check(len(predictions) == len(host) == 40, "Incomplete validation")
    differences = np.flatnonzero(host != predictions).tolist()
    check(not differences, f"Rejected host/target class disagreements at indices {differences}")
    return "matched"


def review(kit, kit_sha256, run=None, receipt=None):
    check((run is None) == (receipt is None), "A run and independent receipt are required together")
    files = inventory(kit, "SHA256SUMS", kit_sha256)
    root = kit / "measurement"
    bundled = {
        k.removeprefix("measurement/"): v
        for k, v in files.items()
        if k.startswith("measurement/") and k != "measurement/manifest.json"
    }
    check(
        digest(read(root / "manifest.json")) == digest({"version": 1, "files": bundled}),
        "Incomplete bundle manifest",
    )
    meta = verify(root)
    check(meta == read(root / "metadata.json"), "Ambiguous measurement metadata")
    panel(root, meta)
    resources = meta["hardware"]["resources"]
    directory = kit / "esp32c3"
    path = directory / "build/acceptance.json"
    build = read(path)
    context = read(kit / "context.json")
    campaign_token(context)
    cfg = load_config("configs/ci/imu_esp32_ci.yaml")
    cfg.setdefault("optimization", {}).update(
        require_measured=True,
        measurement_context={k: v for k, v in context.items() if k != "input_shape"},
    )
    check(
        digest(context) == digest(measurement_context(cfg))
        and context["runtime_version"] == "1.4.4",
        "Wrong predeclared context",
    )
    verify_build(path, context, meta)
    for field, file in {
        "linker_map_sha256": path.parent / "esp32_imu_classifier.map",
        "lock_sha256": directory / "dependencies.lock",
        "golden_sha256": root / "firmware/main/test_sample.h",
    }.items():
        check(sha(file) == build[field], f"Stale {field}")
    check(
        sha(root / "firmware/locks/esp32c3.lock") == build["lock_sha256"]
        and build["flash_limit_bytes"] == 256 * 1024,
        "Wrong lock or Flash cap",
    )
    app = "esp32_imu_classifier.bin"
    check(
        checksums(path.parent / "firmware.sha256") == {"build/" + app: build["application_sha256"]}
        and checksums(path.parent / "flash-inputs.sha256")
        == {
            n: sha(path.parent / n)
            for n in (app, "bootloader/bootloader.bin", "partition_table/partition-table.bin")
        },
        "Wrong flash inputs",
    )
    model = (root / "model_int8.tflite").read_bytes()
    image = (path.parent / app).read_bytes()
    # ESP-IDF app descriptor starts after the image and first segment headers.
    check(image[176:208].hex() == sha(path.parent / "esp32_imu_classifier.elf"), "Wrong ELF")
    check(
        resources["filename"] == "model_int8.tflite"
        and len(model) == resources["artifact_bytes"]
        and image.count(model) == 1,
        "Embedded FlatBuffer mismatch",
    )
    samples = np.load(root / "samples.npy", allow_pickle=False)
    logits = np.stack(list(predict(root, meta, "tflite", samples)))
    check(np.isfinite(logits).all(), "Nonfinite reference")
    host = logits.argmax(1)
    contract = resources["acceptance"]
    check(host[contract["indices"]].tolist() == contract["expected"], "Stale golden classes")
    if "origin.json" in bundled:
        origin = read(root / "origin.json")
        check(
            origin["input_sha256"] == contract["input_sha256"]
            and origin["validation_sha256"] == contract["split_sha256"]
            and origin["host_litert_predictions"] == host.tolist(),
            "Wrong panel provenance",
        )
    summary = (
        f"Verified application {build['application_sha256']}\n"
        f"Verified validation inputs {contract['input_sha256']}\n"
    )
    if run is None:
        print(summary + "Offline preflight only. No physical qualification.")
        return

    report, campaign = verify_attempt(run, receipt, context, files["context.json"])
    check(
        digest(report["build"])
        == digest(dict(build, window=128, period_us=10000, usb_contract=contract)),
        "Wrong build or panel",
    )
    cfg["optimization"]["device_id"] = receipt["device_id"]
    legacy = receipt.get("legacy_evidence_sha256")
    records = validate_campaign(
        campaign, cfg["target"], receipt["device_id"], context, legacy_evidence_sha256=legacy
    )
    disposition = validation_disposition(host, report["validation"]["predictions"])
    rows = read_capture(run / "raw.log")
    windows, codes, resets, stats = replay(rows, meta, 64)
    check(stats["windows"] == 100 and not stats["gaps"], "Invalid stream")
    labels = read(root / "labels.json")
    outputs = predict(root, meta, "tflite", (prepare(x, meta) for x in windows))
    check(
        [labels[y.argmax()] for y in outputs]
        == re.findall(r" class=(\w+) seq=", report["capture"]),
        "Live class replay mismatch",
    )
    matched = compare_cpp(root, rows, resets, codes, 64)
    check(matched == 76800, "Incomplete preprocessing replay")
    decision = assess(cfg, resources, records, reviewed_usb_sha256=report["evidence_sha256"])
    check(decision["status"] == "measured_feasible", "Unqualified resources")
    summary += (
        f"Host C++ preprocessing codes matched {matched}\nHost/target class disagreements []\n"
    )
    if legacy:
        original = (
            summary
            + json.dumps(decision, indent=2, allow_nan=False)
            + "\nReview device identity, clock and power notes and any disagreements separately.\n"
        )
        check(
            (run / "decision.txt").read_bytes() == original.encode(),
            "Contradictory archived decision",
        )
    decision.update(
        evidence_kind="physical",
        validation_disposition=disposition,
        measurement_context=context,
        device_id=receipt["device_id"],
        kit_sha256=kit_sha256,
        results_sha256=receipt["results_sha256"],
    )
    print(summary + json.dumps(decision, indent=2, allow_nan=False))
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--kit-sha256", required=True, help="Predeclared SHA256SUMS digest")
    parser.add_argument("--receipt", type=Path, help="Operator record outside both inventories")
    parser.add_argument("run", nargs="?", type=Path)
    args = parser.parse_args()
    review(args.kit, args.kit_sha256, args.run, read(args.receipt) if args.receipt else None)
