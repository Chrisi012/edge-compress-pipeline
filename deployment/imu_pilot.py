"""Session-level acquisition pilot. No training or changes to sensor preprocessing."""

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import inference, recording, telemetry, usb_session
    from .evidence import digest, strict_json
else:  # standalone kit
    from bundle import inference, recording, telemetry, usb_session
    from bundle.evidence import digest, strict_json

# Each independent mounting gets all three classes. No session crosses a split.
ORDERS = {
    "SMOKE": ("excluded", ""),
    "D1": ("development", "XYZ"),
    "D2": ("development", "YZX"),
    "D3": ("development", "ZXY"),
    "V1": ("validation", "XZY"),
    "C1": ("confirmation", "YXZ"),
    "C2": ("confirmation", "ZYX"),
}
LABEL = {"X": "roll", "Y": "pitch", "Z": "yaw"}
KIT = Path(__file__).resolve().parent
BUNDLE = KIT / "bundle"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(path.name, inference.sha(path))


def utc():
    return datetime.now(UTC).isoformat()


def schedule(slot):
    split, order = ORDERS[slot]
    blocks = []
    for i, axis in enumerate(order, 1):
        first = 3200 * i + 513
        blocks.append(dict(label=LABEL[axis], axis=axis, first=first, last=first + 2047))
    return dict(session=slot, split=split, samples=12800 if order else 704, blocks=blocks)


def kit():
    for line in (KIT / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ", 1)
        path = (KIT / name).resolve()
        require(path.is_relative_to(KIT) and inference.sha(path) == pin, "Kit file changed")
    meta = inference.verify(BUNDLE)
    build = KIT / "usb/build"
    cfg = strict_json((build / "acceptance.json").read_bytes())
    require(
        cfg["chip"] == "esp32c3"
        and cfg["usb_protocol"] == "c3usb-v1"
        and (cfg["sda"], cfg["scl"], cfg["hop"]) == (6, 7, 64)
        and cfg["flash_pass"] is True
        and cfg["flash_bytes"] == (build / "esp32_imu_classifier.bin").stat().st_size <= 262144
        and cfg["application_sha256"] == inference.sha(build / "esp32_imu_classifier.bin")
        and cfg["golden_sha256"] == meta["hardware"]["resources"]["acceptance"]["golden_sha256"]
        and cfg["logit_tolerance"] == 1
        and cfg["arena_capacity"] == 16384
        and meta["dataset"] == "synthetic_imu"
        and meta["input_shape"] == [1, 6, 128]
        and meta["sensor"]["sample_rate_hz"] == 100
        and meta["sensor"]["sensor_axes"] == [1, 2, 3]
        and meta["sensor"]["acceleration"] == "total_g"
        and meta["sensor"]["gyroscope"] == "deg/s",
        "Unexpected pilot build or preprocessing",
    )
    return meta, cfg


def verified_files(folder):
    return {
        name: inference.sha(folder / name) for name in ("plan.json", "discovery.bin", "raw.log")
    }


def freeze_digest(root):
    # This operator decision and the accepted reports precede BOTH recordings.
    hashes = {}
    for slot in ("SMOKE", "D1", "D2", "D3", "V1"):
        hashes[slot] = inference.sha(root / slot / "review.json")
        seal = strict_json((root / slot / "seal.json").read_bytes())
        require(seal["files"] == verified_files(root / slot), "Changed pre-freeze evidence")
        report = strict_json((root / slot / "review.json").read_bytes())
        require(
            report["plan"] == schedule(slot)
            and report["quality"] == "pass"
            and report["seal_sha256"] == inference.sha(root / slot / "seal.json"),
            "Missing or stale development/validation review",
        )
    require((root / "freeze.txt").stat().st_size > 0, "Record a decision first")
    return digest(
        dict(
            reviews=hashes,
            decision=inference.sha(root / "freeze.txt"),
            kit=inference.sha(KIT / "SHA256SUMS"),
        )
    )


def receive(port, raw, discovery, plan):
    """Native USB after manual reset. Stay unarmed. Only the smoke test sends noise."""
    deadline = time.monotonic() + 230
    read = usb_session._lines(port)
    boot = ready = delay = None
    samples = 0
    cues = {1: "Rest flat. Do not touch the sensor."}
    for block in plan["blocks"]:
        cues[block["first"] - 512] = "Prepare " + block["label"]
        cues[block["first"]] = "START " + block["label"] + " around " + block["axis"]
        cues[block["last"] + 1] = "STOP. Return to rest."
    while True:
        line = read(deadline)
        if boot is None:
            discovery.write(line)
            match = re.fullmatch(rb"EDGE_ARM ([0-9a-f]{8})\r?\n", line)
            if not match:
                continue
            boot = match[1].decode()
        raw.write(line)
        if line.startswith(b"EDGE_ARM "):
            require(line.strip() == f"EDGE_ARM {boot}".encode() and ready is None, "Reboot")
        elif line.strip() == b"EDGE_VALIDATE ready":
            require(ready is None, "Duplicate ready")
            ready = time.monotonic()
            if plan["session"] == "SMOKE":
                require(port.write(b"?\r\n") == 3, "Short noise probe")
        elif line.startswith(b"EDGE_BENCH ") and ready is not None:
            delay = round(time.monotonic() - ready, 3)
        elif line.startswith(b"EDGE_IMU,"):
            samples += 1
            require(int(line.split(b",", 3)[2]) == samples, "Sequence loss")
            if samples in cues:
                print(cues[samples], flush=True)
        elif line.startswith(b"EDGE_MEMORY phase=stream ") and samples == plan["samples"]:
            require(delay is not None, "Missing benchmark")
            return boot, delay
        elif b"EDGE_FAIL" in line or b"abort()" in line:
            raise ValueError("Firmware failure. Preserve raw.log for diagnosis.")


def capture(args, cfg):
    import serial
    from serial.tools.list_ports import comports

    root, slot = args.root, args.slot
    plan = schedule(slot)
    slots = list(ORDERS)
    for prior in slots[: slots.index(slot)]:
        required = "seal.json" if prior == "C1" else "review.json"
        require((root / prior / required).is_file(), f"Complete {prior} first")
        earlier = strict_json((root / prior / "plan.json").read_bytes())
        require(
            earlier["subject"] == args.subject and earlier["usb_serial"] == args.serial,
            "Participant or device changed",
        )
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.subject), "Use a pseudonym")
    if slot in ("C1", "C2"):
        require(args.freeze == freeze_digest(root), "Freeze required before confirmation")
        if slot == "C2":
            require(
                strict_json((root / "C1/plan.json").read_bytes())["freeze_sha256"] == args.freeze,
                "Freeze changed since C1",
            )
    else:
        require(args.freeze is None, "Unexpected freeze")
    folder = root / slot
    folder.mkdir(parents=True)
    save(
        folder / "plan.json",
        dict(
            protocol="imu-pilot-v1",
            plan=plan,
            subject=args.subject,
            usb_serial=args.serial,
            kit_sha256=inference.sha(KIT / "SHA256SUMS"),
            freeze_sha256=args.freeze,
            application_sha256=cfg["application_sha256"],
            created_utc=utc(),
            fields=[
                "timestamp_us",
                "sequence",
                "ax_g",
                "ay_g",
                "az_g",
                "gx_deg_s",
                "gy_deg_s",
                "gz_deg_s",
            ],
            clock="ESP timer since boot, before I2C read",
            axes=[1, 2, 3],
            rate_hz=100,
            gyro_correction_applied=False,
        ),
    )
    input("Reset manually. Wait for native USB to return, then press Enter within 30 s. ")
    device = usb_session.usb_device(comports(), args.serial)
    port = serial.Serial(port=None, baudrate=115200, timeout=0.2, write_timeout=1)
    port.dtr = port.rts = False
    port.port = device
    with (folder / "raw.log").open("xb") as raw, (folder / "discovery.bin").open("xb") as discovery:
        with port:
            boot, delay = receive(port, raw, discovery, plan)
    save(
        folder / "seal.json",
        dict(
            boot=boot,
            ended_utc=utc(),
            ready_to_benchmark_host_s=delay,
            files=verified_files(folder),
        ),
    )


def assess(rows, plan):
    """Bias is a session diagnostic. Never subtract it from stored or replayed samples."""
    require(
        len(rows) == plan["samples"] and all(r[1] == i for i, r in enumerate(rows, 1)),
        "Incomplete session or discontinuity",
    )
    data = np.asarray([r[2] for r in rows], dtype=np.float64)
    require(
        np.max(np.abs(data[:, :3])) < 1.99 and np.max(np.abs(data[:, 3:])) < 249, "Near full scale"
    )
    if not plan["blocks"]:
        return {}
    fit, check = data[512:2560, 3:], data[2560:3200, 3:]
    bias = fit.mean(axis=0)
    residual = check.mean(axis=0) - bias
    stationary = data[512:3200]
    require(
        np.all(np.abs(stationary[:, :3].mean(axis=0) - [0, 0, 1]) <= 0.1)
        and max(stationary[:, :3].std(axis=0)) <= 0.03
        and max(stationary[:, 3:].std(axis=0)) <= 0.5
        and max(abs(bias)) <= 5
        and max(abs(residual)) <= 0.5,
        "Stationary bias, stability or mounting check failed",
    )
    trials = []
    for block in plan["blocks"]:
        start, stop = block["first"] - 1, block["last"]
        # Demeaned RMS for motion QC only. Neither labels nor model inputs are inferred.
        # Leave one full window at each cue for reaction and settling.
        rms = data[start + 128 : stop - 128, 3:].std(axis=0)
        axis = "XYZ".index(block["axis"])
        require(
            25 <= rms[axis] <= 90 and rms[axis] >= 2 * max(np.delete(rms, axis)),
            "Insufficient or off-axis movement",
        )
        trials.append(
            dict(
                **block,
                first_us=rows[start][0],
                last_us=rows[stop - 1][0],
                gyro_std_deg_s=rms.tolist(),
                window_starts=[offset + 1 for offset in range(start + 128, stop - 256 + 1, 64)],
            )
        )
    return dict(bias_deg_s=bias.tolist(), residual_deg_s=residual.tolist(), trials=trials)


def unseal(root, slot, cfg, pin):
    folder = root / slot
    require(pin == inference.sha(folder / "seal.json"), "Wrong external seal pin")
    seal = strict_json((folder / "seal.json").read_bytes())
    require(
        seal["files"] == verified_files(folder),
        "Changed evidence",
    )
    info = strict_json((folder / "plan.json").read_bytes())
    require(
        info["plan"] == schedule(slot)
        and info["application_sha256"] == cfg["application_sha256"]
        and info["kit_sha256"] == inference.sha(KIT / "SHA256SUMS"),
        "Wrong session or kit",
    )
    if slot in ("C1", "C2"):
        require(
            info["freeze_sha256"] == freeze_digest(root)
            and all((root / k / "seal.json").is_file() for k in ("C1", "C2")),
            "Seal both confirmation sessions first",
        )
    discovery = (folder / "discovery.bin").read_bytes().splitlines()
    require(
        discovery and discovery[-1] == f"EDGE_ARM {seal['boot']}".encode(),
        "Discovery mismatch",
    )
    for other in ORDERS:
        path = root / other / "seal.json"
        if other != slot and path.exists():
            previous = strict_json(path.read_bytes())
            subject = strict_json((path.parent / "plan.json").read_bytes())
            require(
                previous["boot"] != seal["boot"]
                and previous["files"]["raw.log"] != seal["files"]["raw.log"]
                and info["subject"] == subject["subject"]
                and info["usb_serial"] == subject["usb_serial"],
                "Reused boot, recording or inconsistent participant/device",
            )
    return seal


def check_stream(text, boot, cfg, meta, count):
    require(text.endswith("\n") and re.fullmatch("[0-9a-f]{8}", boot), "Incomplete capture")
    beacons = re.findall(r"^EDGE_ARM (.*)$", text, re.M)
    require(
        beacons
        and set(beacons) == {boot}
        and text.startswith("EDGE_ARM ")
        and text.count("Loaded INT8 TFLM") == 1
        and text.rfind("EDGE_ARM ") < text.index("Loaded INT8 TFLM")
        and text.count("EDGE_VALIDATE ready") == 1
        and not any(
            s in text for s in ("EDGE_FAIL", "abort(", "EDGE_NEXT", "EDGE_BEGIN", "EDGE_PRED")
        ),
        "Mixed boot or failure",
    )
    acceptance = meta["hardware"]["resources"]["acceptance"]
    golden = [line for line in text.splitlines() if line.startswith("Golden ")]
    for line, i, c in zip(golden, acceptance["indices"], acceptance["expected"], strict=True):
        require(
            re.fullmatch(f"Golden index={i} expected={c} predicted={c} max_int8_diff=[01]", line),
            "Golden parity failed",
        )
    bench = telemetry.parse_log(text, meta["hardware"]["resources"]["sha256"], 4)
    require(
        all(
            bench[key] == cfg[key]
            for key in (
                "chip",
                "application_sha256",
                "golden_sha256",
                "flash_bytes",
                "arena_capacity",
                "logit_tolerance",
            )
        )
        and bench["warmup"] == 10
        and bench["runs"] == 100,
        "Unexpected benchmark",
    )
    require(text.count("EDGE_MEMORY phase=benchmark ") == 1, "Missing benchmark memory")
    require(
        text.index("EDGE_VALIDATE ready") < text.index("EDGE_BENCH ") < text.index("EDGE_IMU,"),
        "Unexpected acquisition order",
    )
    summary = telemetry.stream_summary(text, dict(cfg, window=128, period_us=10000))
    require(summary and summary["windows"] == count // 64 - 1, "Missing telemetry")
    peak = cfg["static_ram_bytes"] + summary["heap_high_water_bytes"]
    require(peak <= 262144, "SRAM budget exceeded")
    return dict(stream=summary, peak_sram_bytes=peak, invoke_p95_us=bench["p95_us"])


def waveform_digest(root, slot, rows):
    # A new boot ID or edited timestamps must not disguise a reused signal.
    signal = np.stack([r[2] for r in rows]).astype("<f4")
    key = hashlib.sha256(signal.tobytes()).hexdigest()
    for other in ORDERS:
        report = root / other / "review.json"
        if other != slot and report.exists():
            require(
                strict_json(report.read_bytes())["signal_sha256"] != key, "Duplicate sensor trace"
            )
    return key


def replay_winners(engine, meta, codes):
    """Run the exact signed bytes checked against C++ without another quantization."""
    shape = tuple(meta["sensor"]["tflm_input_shape"])
    classes = meta["sensor"]["num_classes"]
    require(
        shape == (1, 1, 128, 6)
        and classes == 5
        and codes.dtype == np.int8
        and codes.ndim == 3
        and codes.shape[0] > 0
        and codes.shape[1:] == shape[2:],
        "Expected nonempty INT8 replay windows [N,128,6]",
    )
    engine.allocate_tensors()
    (source,) = engine.get_input_details()
    (dest,) = engine.get_output_details()
    q = meta["quantization"]
    for role, detail, expected in (("input", source, shape), ("output", dest, (1, classes))):
        scale, zero = q[role + "_scale"], q[role + "_zero_point"]
        params = detail["quantization_parameters"]
        require(
            detail["dtype"] == np.int8
            and tuple(detail["shape"]) == tuple(detail["shape_signature"]) == expected
            and type(scale) is float
            and np.isfinite(scale)
            and scale > 0
            and type(zero) is int
            and -128 <= zero <= 127
            and detail["quantization"] == (scale, zero)
            and np.array_equal(params["scales"], [scale])
            and np.array_equal(params["zero_points"], [zero]),
            f"Unexpected LiteRT {role} tensor or quantization",
        )
    winners = []
    for window in codes:
        engine.set_tensor(source["index"], np.ascontiguousarray(window[None, None]))
        engine.invoke()
        scores = engine.get_tensor(dest["index"])
        require(scores.shape == (1, classes) and scores.dtype == np.int8, "Invalid LiteRT result")
        # A positive per-tensor scale preserves order and the first maximum.
        winners.append(int(scores[0].argmax()))
    return winners


def review(args, meta, cfg):
    from ai_edge_litert.interpreter import Interpreter

    slot = args.slot
    folder = args.root / slot
    seal = unseal(args.root, slot, cfg, args.pin)
    plan = schedule(slot)
    path = folder / "raw.log"
    text = path.read_text(encoding="ascii")
    metrics = check_stream(text, seal["boot"], cfg, meta, plan["samples"])
    rows = recording.read_capture(path)
    qc = assess(rows, plan)
    signal = waveform_digest(args.root, slot, rows)
    _, codes, resets, stats = recording.replay(rows, meta, 64)
    require(stats["gaps"] == 0 and stats["max_jitter_us"] <= 5000, "Sample discontinuity")
    matched = recording.compare_cpp(BUNDLE, rows, resets, codes, 64)
    require(matched == codes.size, "Incomplete C++ preprocessing verification")
    labels = strict_json((BUNDLE / "labels.json").read_bytes())
    engine = Interpreter(model_path=str(BUNDLE / meta["models"]["tflite"]))
    expected = [labels[i] for i in replay_winners(engine, meta, codes)]
    require(re.findall(r"^class=(\S+) ", text, re.M) == expected, "Live replay disagreement")
    save(
        folder / "review.json",
        dict(
            quality="pass",
            plan=plan,
            seal_sha256=args.pin,
            matching_codes=matched,
            signal_sha256=signal,
            **metrics,
            **stats,
            **qc,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private campaign directory outside the kit")
    modes = parser.add_subparsers(dest="action", required=True)
    record = modes.add_parser("capture")
    record.add_argument("slot", choices=ORDERS)
    record.add_argument("--subject", required=True)
    record.add_argument("--serial", required=True)
    record.add_argument("--freeze")
    modes.add_parser("freeze")
    modes.add_parser("check")
    verify = modes.add_parser("review")
    verify.add_argument("slot", choices=ORDERS)
    verify.add_argument("--pin", required=True)
    args = parser.parse_args()
    require(not args.root.resolve().is_relative_to(KIT), "Keep private recordings outside the kit")
    meta, cfg = kit()
    if args.action == "capture":
        capture(args, cfg)
    elif args.action == "check":
        print("Offline kit integrity OK", cfg["application_sha256"])
    elif args.action == "freeze":
        print(freeze_digest(args.root))
    else:
        review(args, meta, cfg)


if __name__ == "__main__":
    main()
