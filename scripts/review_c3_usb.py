"""Verify the synthetic C3 kit and optionally re-score one complete physical session offline."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from deployment.inference import predict, sha, verify
from deployment.recording import compare_cpp, read_capture, replay
from deployment.usb_session import campaign_token, panel, verify_build
from utils.config import load_config
from utils.hardware import assess, validate_campaign


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def review(kit, run=None):
    root = kit / "measurement"
    meta = verify(root)
    panel(root, meta)
    resources = meta["hardware"]["resources"]
    directory = kit / "esp32c3"
    path = directory / "build/acceptance.json"
    build = read(path)
    context = read((run or kit) / "context.json")
    campaign_token(context)
    verify_build(path, context, meta)
    for field, file in {
        "linker_map_sha256": path.parent / "esp32_imu_classifier.map",
        "lock_sha256": directory / "dependencies.lock",
        "golden_sha256": root / "firmware/main/test_sample.h",
    }.items():
        check(sha(file) == build[field], f"Stale {field}")
    model = (root / "model_int8.tflite").read_bytes()
    image = (path.parent / "esp32_imu_classifier.bin").read_bytes()
    check(image.count(model) == 1, "Embedded FlatBuffer mismatch")
    samples = np.load(root / "samples.npy", allow_pickle=False)
    logits = np.stack(list(predict(root, meta, "tflite", samples)))
    check(np.isfinite(logits).all(), "Nonfinite reference")
    host = logits.argmax(1)
    contract = resources["acceptance"]
    check(host[contract["indices"]].tolist() == contract["expected"], "Stale golden classes")
    print("Verified application", build["application_sha256"])
    print("Verified validation inputs", contract["input_sha256"])
    if run is None:
        print("Offline preflight only. No physical qualification.")
        return

    report = read(run / "report.json")
    raw = run / "raw.log"
    check(report["capture"] == raw.read_bytes().decode("ascii"), "Changed raw capture")
    check(
        report["build"] == dict(build, window=128, period_us=10000, usb_contract=contract),
        "Wrong build or panel",
    )
    campaign = read(run / "campaign.json")
    check(campaign["records"] == [{"report": report}], "Wrong campaign report")
    cfg = load_config("configs/ci/imu_esp32_ci.yaml")
    cfg.setdefault("optimization", {})["require_measured"] = True
    records = validate_campaign(campaign, cfg["target"], "lab-c3-01", context)
    decision = assess(cfg, resources, records)
    rows = read_capture(raw)
    _, codes, resets, stats = replay(rows, meta, 64)
    check(stats["windows"] == 100 and not stats["gaps"], "Invalid stream")
    print("Host C++ preprocessing codes matched", compare_cpp(root, rows, resets, codes, 64))
    print(
        "Host/target class disagreements",
        np.flatnonzero(host != report["validation"]["predictions"]).tolist(),
    )
    print(json.dumps(decision, indent=2, allow_nan=False))
    check(decision["status"] == "measured_feasible", "Unqualified resources")
    print("Review device identity, clock and power notes and any disagreements separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("run", nargs="?", type=Path)
    args = parser.parse_args()
    review(args.kit, args.run)
