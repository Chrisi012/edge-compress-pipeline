"""Offline-only checks for a pinned, operator-controlled C3 diagnostic."""

import argparse
import hashlib
import io
import json
import re
import secrets
from pathlib import Path

if __package__:
    from .verify import build_report, require, sha
else:
    import sys

    sys.dont_write_bytecode = True
    from verify import build_report, require, sha


def pinned(path, pin, limit):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit, "Bad file")
    data = path.read_bytes()
    require(sha(data) == pin, f"Wrong SHA-256 for {path.name}")
    return data


def check(root, build_pin):
    report = json.loads(pinned(root / "build/build-report.json", build_pin, 16384))
    pin = report["manifest_sha256"]
    require(report == build_report(root, pin), "Build evidence mismatch")
    meta = json.loads((root / "manifest.json").read_bytes())
    require(
        meta.get("qualification") is True
        and meta["logit_tolerance"] == 1
        and meta["arena_bytes"] == 16384
        and meta["litert"] == "2.4.1"
        and meta["target"] == "esp32c3"
        and meta["model_sha256"] == meta["files"]["model.tflite"]
        and "CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y" in (root / "sdkconfig").read_text().splitlines(),
        "Expected C3 USB qualification build",
    )
    return report, meta


def encode(plan):
    return (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()


def campaign(build_pin, device, boot, token):
    for value, size in ((build_pin, 64), (device, 12), (boot, 16), (token, 32)):
        require(
            type(value) is str
            and len(value) == size
            and re.fullmatch("[0-9a-f]+", value)
            and int(value, 16) != 0,
            "Invalid campaign identifier",
        )
    return dict(
        protocol="byom-c3-v1", build_sha256=build_pin, device=device, boot=boot, token=token
    )


def records(raw, plan):
    stream = io.BytesIO(raw)
    prefix = f"@{plan['boot']}.{plan['token']} "
    beacon = f"BYOM_ARM {plan['boot']} {plan['device']}"
    digest = hashlib.sha256()
    armed = 0
    for _ in range(301):
        data = stream.readline(386)
        require(data.endswith(b"\n"), "Incomplete discovery")
        if data.removesuffix(b"\n").removesuffix(b"\r").decode("ascii") != beacon:
            stream.seek(-len(data), 1)
            break
        armed += 1
    require(1 <= armed <= 300, "Missing or excessive boot beacons")

    def read(end=False):
        data = stream.readline(386)
        require(data.endswith(b"\n"), "Incomplete record")
        line = data[:-1].removesuffix(b"\r").decode("ascii")
        require(line.startswith(prefix), "Unexpected boot, campaign or record")
        if end:
            require(line == prefix + "END " + digest.hexdigest(), "Transcript digest mismatch")
            require(not stream.read(1), "Trailing data")
        else:
            digest.update((line + "\n").encode())
        return line[len(prefix) :]

    return read


def numbers(line, prefix, count):
    require(line.startswith(prefix), "Unexpected record order")
    fields = line[len(prefix) :].split(" ")
    require(
        len(fields) == count and all(re.fullmatch("[1-9][0-9]{0,9}", n) for n in fields),
        "Invalid measurement",
    )
    return list(map(int, fields))


def replay(raw, plan, report, meta, inputs, outputs):
    read = records(raw, plan)
    size = report["application_flash_bytes"]
    app = report["artifacts"]["build/byom.bin"]
    count = meta["vectors"]
    ni, no = meta["input"]["bytes"], meta["output"]["bytes"]
    require(
        count > 0
        and ni > 0
        and no > 0
        and len(inputs) == count * ni
        and len(outputs) == count * no,
        "Panel length mismatch",
    )
    require(
        read() == f"BEGIN 1 esp32c3 {plan['device']} {app} {size} {meta['model_sha256']} "
        f"{meta['payload_sha256']} {count} 1",
        "Firmware or panel mismatch",
    )
    errors = []
    for i in range(count):
        expected = memoryview(outputs)[i * no : (i + 1) * no].cast("b")
        key = sha(inputs[i * ni : (i + 1) * ni])
        require(read() == f"INPUT {i} {key}", "Input order or hash mismatch")
        codes = bytearray()
        for offset in range(0, no, 48):
            prefix = f"OUTPUT {i} {offset} "
            line = read()
            data = line[len(prefix) :]
            require(
                line.startswith(prefix)
                and len(data) == 2 * min(48, no - offset)
                and re.fullmatch("[0-9a-f]+", data),
                "Invalid output chunk",
            )
            codes.extend(bytes.fromhex(data))
        actual = memoryview(codes).cast("b")
        error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
        require(error <= 1, "Output exceeds one INT8 step")
        if len(meta["output"]["shape"]) == 2:
            require(
                max(range(no), key=actual.__getitem__) == max(range(no), key=expected.__getitem__),
                "Winner disagreement",
            )
        errors.append(error)

    (elapsed,) = numbers(read(), "BENCH 0 10 100 ", 1)
    samples = [numbers(read(), f"US {i} ", 1)[0] for i in range(100)]
    require(max(samples) <= 0xFFFFFFFF and sum(samples) <= elapsed, "Impossible timing")
    used, reserved, total, free, minimum = numbers(read(), "MEM ", 5)
    read(end=True)
    static = report["static_ram_bytes"]
    require(
        used <= reserved == meta["arena_bytes"] <= static
        and minimum <= free <= total
        and static + total <= 400 * 1024,
        "Inconsistent SRAM",
    )
    peak = static + total - minimum
    require(peak <= 256 * 1024, "Peak internal SRAM exceeds budget")
    ordered = sorted(samples)
    return dict(
        schema_version="1.0",
        verification="offline_replay_passed",
        hardware_qualification="pending",
        campaign=plan,
        capture_sha256=sha(raw),
        application_sha256=app,
        application_flash_bytes=size,
        model_sha256=meta["model_sha256"],
        manifest_sha256=report["manifest_sha256"],
        vectors=count,
        output_elements=count * no,
        max_error_by_vector=errors,
        arena_used_bytes=used,
        arena_reserved_bytes=reserved,
        static_ram_bytes=static,
        heap_total_bytes=total,
        heap_free_bytes=free,
        heap_min_free_bytes=minimum,
        peak_internal_sram_bytes=peak,
        benchmark_input_index=0,
        warmup=10,
        runs=len(samples),
        elapsed_us=elapsed,
        p50_us=ordered[49],
        p95_us=ordered[94],
        p99_us=ordered[98],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_sha256")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check")
    prepare = modes.add_parser("prepare")
    prepare.add_argument("device")
    prepare.add_argument("boot")
    prepare.add_argument("plan", type=Path)
    verify = modes.add_parser("verify")
    verify.add_argument("plan", type=Path)
    verify.add_argument("plan_sha256")
    verify.add_argument("capture", type=Path)
    verify.add_argument("capture_sha256")
    root = Path(__file__).resolve().parent
    args = parser.parse_args()
    try:
        report, meta = check(root, args.build_sha256)
        if args.mode == "check":
            print("Cross-build only. Hardware qualification pending.")
        elif args.mode == "prepare":
            plan = campaign(args.build_sha256, args.device, args.boot, secrets.token_hex(16))
            with args.plan.open("xb") as file:
                file.write(encode(plan))
            print("Plan SHA-256", sha(encode(plan)))
            print("Q" + plan["boot"] + plan["token"])
        else:
            data = pinned(args.plan, args.plan_sha256, 1024)
            params = json.loads(data)
            plan = campaign(args.build_sha256, params["device"], params["boot"], params["token"])
            require(data == encode(plan), "Wrong build or campaign format")
            raw = pinned(args.capture, args.capture_sha256, 48 * 1024**2)
            result = replay(
                raw,
                plan,
                report,
                meta,
                (root / "inputs.bin").read_bytes(),
                (root / "outputs.bin").read_bytes(),
            )
            print(encode(dict(result, plan_sha256=args.plan_sha256)).decode(), end="")
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
