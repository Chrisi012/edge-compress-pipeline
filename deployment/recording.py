"""Convert one labeled MPU capture into per-subject, unstandardized CT windows."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from .inference import verify
else:
    from inference import verify


def read_capture(path):
    """Read firmware monitor output or a strict CSV. Never interpolate gaps."""
    fields = ["timestamp_us", "sequence", "ax", "ay", "az", "gx", "gy", "gz"]
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        csv_mode = path.suffix.lower() == ".csv"
        if csv_mode and next(csv.reader(f), None) != fields:
            raise ValueError(f"Expected CSV header {fields}")
        for line in f:
            if not csv_mode:
                if "EDGE_IMU," not in line:
                    continue
                line = line.split("EDGE_IMU,", 1)[1]
            row = next(csv.reader([line]))
            if len(row) != 8:
                raise ValueError("Malformed IMU record")
            t, seq = map(int, row[:2])
            raw = np.asarray(row[2:], dtype=np.float32)
            if t < 0 or not 0 <= seq < 2**32 or not np.isfinite(raw).all():
                raise ValueError("Invalid IMU record")
            if rows and t <= rows[-1][0]:
                raise ValueError("Capture timestamps must increase within one boot")
            rows.append((t, seq, raw))
    if not rows:
        raise ValueError("Capture contains no sensor records")
    return rows


def replay(rows, meta, hop):
    sensor = meta["sensor"]
    axes = np.array(sensor["sensor_axes"])
    order = np.abs(axes) - 1
    sign = np.sign(axes).astype(np.float32)
    period = int(1e6 / sensor["sample_rate_hz"])
    length = meta["input_shape"][-1]
    if not 1 <= hop <= length:
        raise ValueError("Invalid window hop")
    last = None
    buffer, windows, resets, jitter = [], [], [], []
    for t, seq, raw in rows:
        reset = last is None
        if last is not None:
            error = abs(t - last[0] - period)
            jitter.append(error)
            reset = error > period / 2 or seq != (last[1] + 1) % 2**32
        last = t, seq
        resets.append(int(reset))
        acc = raw[order] * sign
        gyro = raw[order + 3] * sign
        if reset:
            buffer.clear()
            gravity = acc.copy()
        if sensor["acceleration"] == "body_g":
            gravity += np.float32(sensor["gravity_alpha"]) * (acc - gravity)
            acc -= gravity
            gyro *= np.float32(np.pi / 180)
        buffer.append(np.concatenate([acc, gyro]))
        if len(buffer) == length:
            windows.append(np.stack(buffer))
            del buffer[:hop]
    if not windows:
        raise ValueError("No complete contiguous window")
    x = np.stack(windows)
    normalized = (x - np.array(sensor["mean"], np.float32)) / np.array(sensor["std"], np.float32)
    q = meta["quantization"]
    codes = np.clip(
        np.rint(normalized / np.float32(q["input_scale"])) + q["input_zero_point"], -128, 127
    ).astype(np.int8)
    stats = dict(
        samples=len(rows),
        windows=len(x),
        gaps=sum(resets) - 1,
        max_jitter_us=max(jitter, default=0),
        mean_abs_jitter_us=float(np.mean(jitter or [0])),
    )
    return x.transpose(0, 2, 1), codes, resets, stats


def compare_cpp(root, rows, resets, codes, hop):
    """Compile the very same preprocessing and circular-buffer headers used on device."""
    folder = root / "firmware"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-ffp-contract=off",
                f"-DEDGE_REPLAY_HOP={hop}",
                "-I",
                str(folder / "main"),
                str(folder / "host/replay.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        data = "\n".join(
            f"{r} " + " ".join(format(float(v), ".9g") for v in sample[2])
            for sample, r in zip(rows, resets, strict=True)
        )
        result = subprocess.run([str(exe)], input=data.encode(), capture_output=True, check=True)
    actual = np.frombuffer(result.stdout, dtype=np.int8).reshape(codes.shape)
    if not np.array_equal(actual, codes):
        raise ValueError(f"Firmware preprocessing mismatch at {np.sum(actual != codes)} positions")
    return actual.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--hop", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-cpp", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    if not args.subject.strip() or not 0 <= args.label < meta["architecture"]["num_classes"]:
        raise ValueError("Invalid subject or class")
    rows = read_capture(args.capture)
    x, codes, resets, stats = replay(rows, meta, args.hop)
    if args.check_cpp:
        stats["matching_codes"] = compare_cpp(root, rows, resets, codes, args.hop)
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            x=x,
            y=np.full(len(x), args.label),
            subject_ids=np.array([args.subject] * len(x)),
            input_int8=codes,
        )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
