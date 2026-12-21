"""In-memory protocol fixtures only. No serial ports or physical measurements."""

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from deployment import usb_session as usb
from deployment.evidence import digest, seal
from deployment.measurements import campaign, replay
from deployment.telemetry import capture_evidence, parse_log

TOKEN = "1" * 32
BOOT = "89abcdef"
ARM = b"EDGE_ARM 89abcdef\r\n"
TAG = f"@{BOOT}.{TOKEN} "
DATA = [bytes([i]) * 768 for i in range(40)]
HASHES = [hashlib.sha256(x).hexdigest() for x in DATA]
CTX = dict(
    hardware="esp32c3",
    protocol="edge-p95-v2",
    campaign_id="c3usb-" + TOKEN,
    input_shape=[1, 1, 128, 6],
    build_sha256="b" * 64,
    precision="int8",
    power_mode="fixture",
    clocks="fixture",
    runtime_version="1.4.4",
)
CONTRACT = dict(
    samples=40,
    classes=5,
    indices=[0, 13, 26, 39],
    expected=[0] * 4,
    input_sha256=digest(HASHES),
    golden_sha256="c" * 64,
    split_sha256="e" * 64,
)


@pytest.fixture(scope="module")
def transcript():
    lines = ["EDGE_BEGIN", "Loaded INT8 TFLM flatbuffer (500 bytes, shape=[1,1,128,6], classes=5)"]

    def memory(phase):
        lines.append(
            f"EDGE_MEMORY phase={phase} free_internal=8000 min_free_internal=7000 heap_total=10000 largest_block=5000 stack_watermark=2048 acquisition_stack=1024"
        )

    memory("boot")
    lines.append("AllocateTensors OK | arena_used_bytes=1000 / 2000")
    for idx in CONTRACT["indices"]:
        lines.append(f"Golden index={idx} expected=0 predicted=0 max_int8_diff=1")
    lines.append("EDGE_VALIDATE ready")
    for i, h in enumerate(HASHES):
        lines.extend(["EDGE_NEXT"] * 24)
        lines.append(f"EDGE_PRED {i} 0 {h}")
    bench = dict(
        chip="esp32c3",
        runs=100,
        warmup=10,
        artifact_sha256="a" * 64,
        application_sha256="d" * 64,
        golden_sha256="c" * 64,
        logit_tolerance=1,
        numerical_parity=True,
        vectors=4,
        p50_us=120,
        p95_us=160,
        p99_us=200,
        start_us=50,
        elapsed_us=20000,
        throughput_hz=5000,
        model_bytes=500,
        flash_bytes=235312,
        arena_bytes=1000,
        arena_capacity=2000,
        internal_heap_total=10000,
        internal_heap_min_free=9000,
    )
    lines.append("EDGE_BENCH " + json.dumps(bench))
    memory("benchmark")
    for n in range(1, 6465):
        lines.append(f"EDGE_IMU,{10000 * n},{n},1,2,3,4,5,6")
        if n >= 128 and n % 64 == 0:
            lines.append(
                f"class=walk seq={n} dropped=0 errors=0 gaps=0 jitter_abs_mean_us=0 jitter_max_us=0 queue=0 last_sample_to_result_us=1350 window_to_result_us=1271350"
            )
            memory("stream")
    lines.append("EDGE_END")
    return "".join(TAG + line + "\r\n" for line in lines)


class Port:
    def __init__(self, data):
        self.input = io.BytesIO(data)
        self.writes = []
        self.closed = False

    @property
    def in_waiting(self):
        return 81

    def read(self, n):
        chunk = self.input.read(n)
        if not chunk:
            raise PermissionError(13, "ClearCommError")
        return chunk

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def close(self):
        self.closed = True


def test_reenumerate_only_before_challenge(monkeypatch, transcript):
    monkeypatch.setattr(usb.time, "sleep", lambda _: None)
    stale = Port(b"EDGE_IMU,18176391,1538,1,2,3,4,5,6\n")
    fresh = Port(ARM + ARM + transcript.encode())
    ports = iter([stale, fresh])
    raw, discovery = io.BytesIO(), io.BytesIO()
    usb.collect(lambda: next(ports), raw, discovery, TOKEN, CONTRACT, DATA)
    assert stale.closed and not stale.writes and fresh.closed
    assert b"ClearCommError" in discovery.getvalue()
    assert raw.getvalue() == transcript.encode()
    assert fresh.writes[0] == b"Q" + (BOOT + TOKEN).encode()
    assert fresh.writes[-1] == b"X" and fresh.writes.count(b"V") == 40
    assert len(fresh.writes) == 1002
    assert b"".join(w for w in fresh.writes if len(w) == 64) == b"".join(DATA).hex().encode()


READY = "EDGE_VALIDATE ready\r\n"


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("\r\nabort() was called at PC 0x42006707 on core 0", "Firmware abort.*42006707"),
        (TAG + "EDGE_FAIL stage=start_timeout row=0 digit=-1 rx=-1 wait_us=2000000", "start_timeout"),
        (TAG + "EDGE_FAIL stage=expected_V row=0 digit=-1 rx=10 wait_us=2", "expected_V"),
        (TAG.replace(BOOT, "00000000") + "EDGE_FAIL stage=start_timeout", "Unexpected USB"),
    ],
)
def test_firmware_failure_is_terminal_and_preserved(transcript, failure, reason):
    partial = transcript.partition(READY)[0] + READY + failure + "\r\n"
    port = Port(ARM + (partial + TAG + "EDGE_NEXT\r\n").encode())
    raw = io.BytesIO()
    with pytest.raises(ValueError, match=reason):
        usb.collect(lambda: port, raw, io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert raw.getvalue() == partial.encode()
    assert port.closed and port.writes == [b"Q" + (BOOT + TOKEN).encode(), b"V"]
    with pytest.raises(ValueError, match=reason):
        usb.replay_session(partial, CTX, CONTRACT)


def test_firmware_packet_boundary_and_deadlines(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++17 compiler unavailable")
    tests = Path(__file__).resolve().parent
    src = (tests.parent / "examples/esp32_imu/main/main.cpp").read_text()
    # Compile the actual firmware functions against an in-memory USB endpoint.
    functions = src[src.index("char session[") : src.index("#else\ninline void Tag")]
    functions += src[src.index("int ReadChar(") : src.index("void Acquire(")]
    (tmp_path / "transport.inc").write_text(functions)
    exe = tmp_path / "transport.exe"
    subprocess.run(
        [compiler, "-std=c++17", "-I", tmp_path, tests / "usb_transport.cpp", "-o", exe],
        check=True,
    )
    subprocess.run([exe], check=True, timeout=10)


@pytest.mark.parametrize("separator", ["\r\n", "\n", "\n\r\n"])
def test_empty_transport_lines_preserved_without_extra_credit(transcript, separator):
    # Physical failure ended with EDGE_VALIDATE ready\r\n\r\n after four golden rows.
    framed = transcript.replace(READY, READY + separator)
    framed = framed.replace(TAG + "EDGE_END", separator + TAG + "EDGE_END")
    port = Port(ARM + framed.encode())
    raw = io.BytesIO()
    usb.collect(lambda: port, raw, io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert raw.getvalue() == framed.encode()
    assert port.writes.count(b"V") == 40
    assert [w for w in port.writes if len(w) == 64] == [
        row[i : i + 32].hex().encode() for row in DATA for i in range(0, 768, 32)
    ]
    usb.replay_session(raw.getvalue().decode(), CTX, CONTRACT)


def test_observed_truncation_still_needs_first_credit(transcript):
    partial = transcript.partition(READY)[0] + READY + "\r\n"
    port = Port(ARM + partial.encode())
    raw = io.BytesIO()
    with pytest.raises(PermissionError):
        usb.collect(lambda: port, raw, io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert raw.getvalue() == partial.encode()
    assert port.writes == [b"Q" + (BOOT + TOKEN).encode(), b"V"]
    with pytest.raises(ValueError, match="Incomplete USB session, expected EDGE_NEXT"):
        usb.replay_session(partial, CTX, CONTRACT)


@pytest.mark.parametrize(
    "extra",
    [
        "\r\n" * 3,
        " \r\n",
        "\t\n",
        "\r\r\n",
        "\v\n",
        TAG + "\r\n",
        "\r\nEDGE_ARM 00000000\n",
        "\r\n" + TAG.replace(BOOT, "00000000") + "EDGE_NEXT\n",
    ],
)
def test_empty_line_rule_never_skips_other_records(transcript, extra):
    framed = transcript.replace(READY, READY + extra)
    port = Port(ARM + framed.encode())
    with pytest.raises(ValueError):
        usb.collect(lambda: port, io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert port.writes[-1] == b"V"
    with pytest.raises(ValueError):
        usb.replay_session(framed, CTX, CONTRACT)


def test_session_empty_line_budget_is_cumulative(transcript):
    credit = TAG + "EDGE_NEXT"
    limit = usb.MAX_EMPTY_PER_SESSION
    usb.replay_session(transcript.replace(credit, "\n" + credit, limit), CTX, CONTRACT)
    framed = transcript.replace(credit, "\n" + credit, limit + 1)
    with pytest.raises(ValueError, match="Too many empty"):
        usb.replay_session(framed, CTX, CONTRACT)
    port = Port(ARM + framed.encode())
    with pytest.raises(ValueError, match="Too many empty"):
        usb.collect(lambda: port, io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA)


def test_blank_does_not_restart_record_timeout(monkeypatch, transcript):
    now = 0.0
    monkeypatch.setattr(usb.time, "monotonic", lambda: now)
    framed = transcript.replace(READY, READY + "\r\n")
    chunks = iter((ARM + framed.encode()).splitlines(keepends=True))
    port = Port(b"")

    def delayed_read(_):
        nonlocal now
        line = next(chunks)
        if line == b"\r\n" or line.endswith(b"EDGE_NEXT\r\n"):
            now += 3
        return line

    port.read = delayed_read
    with pytest.raises(TimeoutError):
        usb.collect(lambda: port, io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert port.writes[-1] == b"V" and now == 6


def test_never_resume_after_challenge(transcript):
    port = Port(ARM + transcript[:1000].encode())
    ports = iter([port])
    with pytest.raises(PermissionError):
        usb.collect(lambda: next(ports), io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert port.closed


@pytest.mark.parametrize("armed", [True, False])
def test_bounded_discovery_and_stalled_session(monkeypatch, armed):
    clock = iter(range(1000))
    monkeypatch.setattr(usb.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(usb.time, "sleep", lambda _: None)
    port = Port(ARM if armed else b"")
    port.read = port.input.read
    with pytest.raises(TimeoutError):
        usb.collect(lambda: port, io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA, timeout=10)
    assert port.closed and bool(port.writes) == armed


@pytest.mark.parametrize(
    "bad",
    [
        lambda t: "old\n" + t,
        lambda t: t + t,
        lambda t: t.replace("EDGE_PRED 1 ", "EDGE_PRED 2 ", 1),
        lambda t: t.replace(HASHES[3], HASHES[1]),
        lambda t: t.replace(TAG + "EDGE_NEXT\r\n", "", 1),
        lambda t: t.replace("max_int8_diff=1", "max_int8_diff=2", 1),
        lambda t: t.replace("EDGE_BEGIN", "EDGE_END"),
        lambda t: t.replace(TAG + "class=", TAG.replace(BOOT, "deadbeef") + "class=", 1),
        lambda t: t.replace("EDGE_IMU,10000,1,", "EDGE_IMU,10000,2,"),
        lambda t: t.replace("EDGE_BENCH", "EDGE_BENCH\nEDGE_BENCH"),
        lambda t: t[: t.index("class=walk seq=6464")] + "EDGE_END\r\n",
        lambda t: t[:-2],
        lambda t: t.replace("EDGE_NEXT", "EDGE_ARM 00000000", 1),
        lambda t: t.replace("Golden index=0", "Golden index=1", 1),
    ],
)
def test_mixed_stale_or_truncated_rejected(transcript, bad):
    with pytest.raises(ValueError):
        usb.replay_session(bad(transcript), CTX, CONTRACT)


@pytest.mark.parametrize("separator", ["", "\r\n"])
def test_full_session_and_import_replay(transcript, separator):
    transcript = transcript.replace(READY, READY + separator)
    row = parse_log(transcript, "a" * 64, 4)
    build = {
        k: row[k]
        for k in (
            "chip",
            "application_sha256",
            "golden_sha256",
            "logit_tolerance",
            "flash_bytes",
            "arena_capacity",
        )
    }
    build.update(
        mode="live",
        idf="5.3.2",
        usb_protocol=usb.PROTOCOL,
        usb_contract=CONTRACT,
        sda=6,
        scl=7,
        flash_pass=True,
        sdkconfig_sha256="b" * 64,
        lock_sha256="e" * 64,
        linker_map_sha256="f" * 64,
        sections={"dram0.data": 200, "dram0.bss": 3000, "iram0.text": 1000},
        static_ram_bytes=4200,
        window=128,
        hop=64,
        period_us=10000,
        queue_depth=64,
    )
    raw = capture_evidence(transcript, build, CTX)
    assert raw["capture"] == transcript
    report = dict(
        evidence_kind="physical",
        context=CTX,
        device_id="fixture",
        runtime="tflm",
        batch_size=1,
        input_shape=CTX["input_shape"],
        target="esp32",
        validation=dict(split="val", split_sha256="e" * 64, predictions=raw["predictions"]),
        capture=transcript,
        build=build,
        benchmark=row,
        stream=raw["stream"],
    )
    sealed = seal(report)
    identity = campaign([sealed])
    assert identity.pop("records") == [{"report": sealed}]
    assert identity["context"] == CTX
    legacy = seal({k: v for k, v in report.items() if k != "evidence_kind"})
    with pytest.raises(ValueError, match="physical evidence required"):
        campaign([legacy])
    with pytest.raises(ValueError, match="legacy receipt"):
        replay(legacy, identity, legacy_evidence_sha256="0" * 64)
    with pytest.raises(ValueError, match="unexpected evidence fields"):
        simulation = seal(dict(report, evidence_kind="simulated"))
        replay(simulation, identity, legacy_evidence_sha256=simulation["evidence_sha256"])
    if separator:
        with pytest.raises(ValueError):
            campaign([dict(sealed, capture=transcript.replace(READY + separator, READY))])
    for changes in (
        dict(context=dict(CTX, campaign_id="c3usb-" + "2" * 32)),
        dict(capture=transcript.replace(HASHES[0], HASHES[1])),
        dict(build=dict(build, usb_protocol=None)),
        dict(capture=transcript.replace(TAG, "")),
        dict(capture=transcript.replace("EDGE_END", "")),
    ):
        with pytest.raises(ValueError):
            campaign([seal(dict(report, **changes))])


def test_follow_hardware_identity_not_com_name():
    from types import SimpleNamespace

    def board(name, serial):
        return SimpleNamespace(vid=0x303A, pid=0x1001, device=name, serial_number=serial)

    old = board("COM3", "board")
    new = board("COM7", "board")
    assert usb.usb_device([old], "board") == "COM3"
    assert usb.usb_device([board("COM3", "other"), new], "board") == "COM7"
    with pytest.raises(OSError):
        usb.usb_device([board("COM3", "other")], "board")
    with pytest.raises(ValueError):
        usb.usb_device([old, new], "board")


def test_stale_command_and_short_write_are_fatal(transcript):
    port = Port(ARM + transcript.encode())
    port.write = lambda payload: len(payload) - 1
    with pytest.raises(OSError, match="Short USB write"):
        usb.collect(lambda: port, io.BytesIO(), io.BytesIO(), TOKEN, CONTRACT, DATA)
    assert port.closed
    with pytest.raises(ValueError):
        usb.replay_session(transcript, dict(CTX, campaign_id="prior-attempt"), CONTRACT)


def test_pinned_usb_preflight(tmp_path):
    import numpy as np

    meta = dict(
        hardware={"resources": {"acceptance": CONTRACT}},
        sample_indices=list(range(40)),
        measurement_only=True,
        dataset="synthetic_imu",
        sample_split="val",
        validation_sha256=CONTRACT["split_sha256"],
        quantization={"input_scale": 1.0, "input_zero_point": 0},
    )
    samples = np.broadcast_to(np.arange(40, dtype=np.float32)[:, None, None], (40, 6, 128))
    np.save(tmp_path / "samples.npy", samples)
    assert usb.panel(tmp_path, meta) == DATA
    np.save(tmp_path / "samples.npy", samples[::-1])
    with pytest.raises(ValueError, match="Stale"):
        usb.panel(tmp_path, meta)
    b = tmp_path / "build"
    b.mkdir()
    cfg = tmp_path / "sdkconfig"
    cfg.write_bytes(b"fixture")
    app = b / "esp32_imu_classifier.bin"
    app.write_bytes(b"fixture")
    build = dict(
        usb_protocol=usb.PROTOCOL,
        chip="esp32c3",
        mode="live",
        sda=6,
        scl=7,
        sdkconfig_sha256=usb.sha(cfg),
        application_sha256=usb.sha(app),
        flash_bytes=7,
        flash_pass=True,
        golden_sha256=CONTRACT["golden_sha256"],
    )
    path = b / "acceptance.json"
    path.write_text(json.dumps(build))
    context = dict(CTX, build_sha256=usb.sha(cfg))
    usb.verify_build(path, context, meta)
    app.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        usb.verify_build(path, context, meta)
