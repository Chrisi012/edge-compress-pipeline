"""Opt-in SuperMini USB capture. Only discovery may reconnect, never an armed session."""

import argparse
import hashlib
import io
import math
import re
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

if __package__:
    from .evidence import codes, digest, strict_json
    from .inference import sha, verify
else:
    from evidence import codes, digest, strict_json
    from inference import sha, verify

PROTOCOL = "c3usb-v1"
MAX_EMPTY_PER_GAP = 2
MAX_EMPTY_PER_SESSION = 64
RECORD_TIMEOUT = 5


def campaign_token(context):
    match = re.fullmatch(r"c3usb-([0-9a-f]{32})", context.get("campaign_id", ""))
    if (
        not match
        or context.get("hardware") != "esp32c3"
        or context.get("protocol") != "edge-p95-v2"
    ):
        raise ValueError("Expected fresh C3 USB campaign")
    return match[1]


def panel(root, meta):
    samples = np.load(root / "samples.npy", allow_pickle=False)
    contract = meta["hardware"]["resources"]["acceptance"]
    if (
        not meta["measurement_only"]
        or meta["sample_split"] != "val"
        or meta["dataset"] != "synthetic_imu"
        or meta["sample_indices"] != list(range(40))
        or meta["validation_sha256"] != contract["split_sha256"]
        or samples.shape != (40, 6, 128)
        or samples.dtype != np.float32
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected full ordered synthetic validation panel")
    data = [codes(x, meta["quantization"]) for x in samples]
    if digest([hashlib.sha256(x).hexdigest() for x in data]) != contract["input_sha256"]:
        raise ValueError("Stale validation inputs")
    return data


def exchange(read, session, contract, *, write=None, data=None):
    """Use the same strict record order on the wire and during offline campaign replay."""
    prefix = "@" + session + " "
    empty_left = MAX_EMPTY_PER_SESSION

    def expect(pattern):
        nonlocal empty_left
        # A transport separator never supplies credit or restarts the record deadline.
        deadline = time.monotonic() + RECORD_TIMEOUT if write else None
        gap = 0
        line = read(deadline)
        while pattern != "EDGE_BEGIN" and line in ("\n", "\r\n"):
            if gap >= MAX_EMPTY_PER_GAP or not empty_left:
                raise ValueError(f"Too many empty USB lines before {pattern}")
            gap += 1
            empty_left -= 1
            line = read(deadline)
        if not line.endswith("\n"):
            raise ValueError(f"Incomplete USB session, expected {pattern}")
        line = line.removesuffix("\n").removesuffix("\r")
        # Diagnostics are terminal, never a substitute for a tagged record or credit.
        if line.startswith(prefix + "EDGE_FAIL "):
            raise ValueError(f"Firmware failure while expecting {pattern}: {line[len(prefix) :]!r}")
        if re.fullmatch(r"abort\(\) was called at PC 0x[0-9a-fA-F]+ on core \d+", line):
            raise ValueError(f"Firmware abort while expecting {pattern}: {line}")
        match = re.fullmatch(pattern, line[len(prefix) :]) if line.startswith(prefix) else None
        if not match:
            raise ValueError(f"Unexpected USB session or record, expected {pattern}")
        return match

    if (
        contract["samples"] != 40
        or contract["classes"] != 5
        or len(contract["indices"]) != 4
        or len(set(contract["indices"])) != 4
        or any(type(i) is not int or not 0 <= i < 40 for i in contract["indices"])
        or any(type(k) is not int or not 0 <= k < 5 for k in contract["expected"])
    ):
        raise ValueError("Wrong USB campaign geometry")
    expect("EDGE_BEGIN")
    size = expect(r"Loaded INT8 TFLM flatbuffer \((\d+) bytes, shape=\[1,1,128,6\], classes=5\)")
    expect(r"EDGE_MEMORY phase=boot .*")
    arena = expect(r"AllocateTensors OK \| arena_used_bytes=(\d+) / (\d+)")
    for idx, cls in zip(contract["indices"], contract["expected"], strict=True):
        expect(f"Golden index={idx} expected={cls} predicted={cls} max_int8_diff=[01]")
    expect("EDGE_VALIDATE ready")
    hashes = []
    for i in range(40):
        if write:
            write(b"V")
        for offset in range(0, 768, 32):
            expect("EDGE_NEXT")
            if write:
                write(data[i][offset : offset + 32].hex().encode())
        h = expect(rf"EDGE_PRED {i} [0-4] ([0-9a-f]{{64}})")[1]
        if data is not None and h != hashlib.sha256(data[i]).hexdigest():
            raise ValueError("Incorrect board input digest")
        hashes.append(h)
    if digest(hashes) != contract["input_sha256"]:
        raise ValueError("Wrong ordered validation hashes")
    if write:
        write(b"X")
    bench = strict_json(expect(r"EDGE_BENCH (\{.+\})")[1])
    if (
        bench["golden_sha256"] != contract["golden_sha256"]
        or int(size[1]) != bench["model_bytes"]
        or int(arena[1]) != bench["arena_bytes"]
        or int(arena[2]) != bench["arena_capacity"]
        or bench["runs"] != 100
        or bench["warmup"] != 10
        or bench["vectors"] != 4
        or bench["numerical_parity"] is not True
    ):
        raise ValueError("Invalid USB benchmark")
    expect(r"EDGE_MEMORY phase=benchmark .*")
    last = seq = 0
    times = []
    for window in range(100):
        jitter = []
        for _ in range(128 if not window else 64):
            seq += 1
            row = expect(rf"EDGE_IMU,(\d+),{seq},([^ ]+)")
            values = row[2].split(",")
            stamp = int(row[1])
            if len(values) != 6 or not all(math.isfinite(float(x)) for x in values):
                raise ValueError("Invalid USB IMU reading")
            if last:
                jitter.append(abs(stamp - last - 10000))
            last = stamp
            times.append(last)
        result = expect(
            rf"class=\w+ seq={seq} dropped=0 errors=0 gaps=0 "
            rf"jitter_abs_mean_us={sum(jitter) // len(jitter)} jitter_max_us={max(jitter)} "
            r"queue=\d+ last_sample_to_result_us=(\d+) window_to_result_us=(\d+)"
        )
        if max(jitter) > 5000 or int(result[2]) - int(result[1]) != last - times[-128]:
            raise ValueError("Inconsistent live timestamps")
        expect(r"EDGE_MEMORY phase=stream .*")
    expect("EDGE_END")


def replay_session(text, context, contract):
    head = re.match(r"@([a-f0-9]{8})\.", text)
    if not head or not text.endswith("\n"):
        raise ValueError("Missing or incomplete USB session")
    # Split only on LF and preserve CR so replay sees the same framing as the wire.
    lines = io.StringIO(text, newline="\n")
    exchange(lambda _: lines.readline(), head[1] + "." + campaign_token(context), contract)
    if lines.readline():
        raise ValueError("Trailing records after USB session")


def _lines(port):
    # Buffer USB packets rather than issuing a Windows syscall for every byte.
    pending = bytearray()

    def read(deadline):
        expiry = min(deadline, time.monotonic() + RECORD_TIMEOUT)
        while time.monotonic() < expiry:
            end = pending.find(b"\n")
            if end >= 0:
                line = bytes(pending[: end + 1])
                del pending[: end + 1]
                return line
            if len(pending) > 2048:
                raise ValueError("Oversized USB line")
            pending.extend(port.read(max(1, min(port.in_waiting, 1024))))
        raise TimeoutError("USB session deadline expired")

    return read


def collect(connect, raw, discovery, token, contract, data, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = None
        try:
            port = connect()
            read = _lines(port)
            while True:
                line = read(deadline)
                discovery.write(line)
                beacon = re.fullmatch(rb"EDGE_ARM ([0-9a-f]{8})\r?\n", line)
                if beacon:
                    boot = beacon[1].decode()
                    break
        except OSError as exc:
            if port is not None:
                with suppress(OSError):
                    port.close()
            discovery.write(f"Discovery retry: {exc}\n".encode())
            time.sleep(0.25)
            continue
        break
    else:
        raise TimeoutError("No matching USB beacon before discovery deadline")

    def send(payload):
        if port.write(payload) != len(payload):
            raise OSError("Short USB write")

    # From the first challenge byte onwards a disconnected handle is fatal.
    try:
        # A complete 100-window stream alone takes 64.64 s.
        deadline = time.monotonic() + 180
        send(b"Q" + (boot + token).encode())
        started = False

        def receive(record_deadline):
            nonlocal started
            while True:
                line = read(min(deadline, record_deadline))
                if not started and line.rstrip(b"\r\n") == beacon[0].rstrip(b"\r\n"):
                    discovery.write(line)
                    continue
                started = True
                raw.write(line)
                return line.decode("ascii")

        exchange(receive, boot + "." + token, contract, write=send, data=data)
    finally:
        port.close()


def usb_device(ports, serial_number):
    matches = [
        p.device
        for p in ports
        if p.vid == 0x303A and p.pid == 0x1001 and p.serial_number == serial_number
    ]
    if len(matches) > 1:
        raise ValueError("Ambiguous native USB identity")
    if not matches:
        raise OSError("Waiting for native USB enumeration")
    return matches[0]


def verify_build(path, context, meta):
    build = strict_json(path.read_bytes())
    image = path.parent / "esp32_imu_classifier.bin"
    if (
        build.get("usb_protocol") != PROTOCOL
        or build["chip"] != "esp32c3"
        or build["mode"] != "live"
        or (build["sda"], build["scl"]) != (6, 7)
        or build["sdkconfig_sha256"] != context["build_sha256"]
        or build["sdkconfig_sha256"] != sha(path.parent.parent / "sdkconfig")
        or build["application_sha256"] != sha(image)
        or image.stat().st_size != build["flash_bytes"]
        or build["flash_bytes"] > 256 * 1024
        or build["flash_pass"] is not True
        or build["golden_sha256"] != meta["hardware"]["resources"]["acceptance"]["golden_sha256"]
    ):
        raise ValueError("Mismatched USB qualification build")


def main():
    import serial
    from serial.tools.list_ports import comports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usb-serial", required=True, help="Native USB serial number, not COM name"
    )
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True, help="Live USB acceptance.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    data = panel(root, meta)
    context = strict_json(args.context.read_bytes())
    token = campaign_token(context)
    verify_build(args.build, context, meta)

    def connect():
        device = usb_device(comports(), args.usb_serial)
        port = serial.Serial(port=None, baudrate=115200, timeout=0.2, write_timeout=1)
        port.rts = False
        port.port = device
        port.open()
        return port

    run = args.context.parent
    with (run / "discovery.log").open("xb") as discovery, (run / "raw.log").open("xb") as raw:
        input("Manually reset once, then immediately press Enter. Do not reset again. ")
        collect(connect, raw, discovery, token, meta["hardware"]["resources"]["acceptance"], data)
    print("Capture complete. Run offline verification before accepting any measurement.")


if __name__ == "__main__":
    main()
