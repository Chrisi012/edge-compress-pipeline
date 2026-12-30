"""Synthetic wire records only. No device or serial module required."""

import json

import pytest

from deployment.byom_c3.replay import campaign, pinned, replay, sha
from deployment.byom_c3.verify import verify_project
from deployment.generate_tflite_firmware import generate
from tests.byom_fixtures import example

PLAN = campaign("a" * 64, "012345abcdef", "1" * 16, "2" * 32)
PREFIX = f"@{PLAN['boot']}.{PLAN['token']} "
ARM = f"BYOM_ARM {PLAN['boot']} {PLAN['device']}\n"
REPORT = dict(
    application_flash_bytes=123,
    artifacts={"build/byom.bin": "b" * 64},
    static_ram_bytes=60000,
    manifest_sha256="c" * 64,
)
INPUTS = b"\x01\xff"
OUTPUTS = b"\x7f\x80\x00\x02"
META = dict(
    vectors=2,
    input=dict(bytes=1),
    output=dict(bytes=2, shape=[1, 2]),
    model_sha256="d" * 64,
    payload_sha256="e" * 64,
    arena_bytes=16384,
)


def lines():
    return [
        f"BEGIN 1 esp32c3 012345abcdef {'b' * 64} 123 {'d' * 64} {'e' * 64} 2 1",
        f"INPUT 0 {sha(INPUTS[:1])}",
        "OUTPUT 0 0 7f81",
        f"INPUT 1 {sha(INPUTS[1:])}",
        "OUTPUT 1 0 0002",
        "BENCH 0 10 100 5100",
        *(f"US {i} {100 - i}" for i in range(100)),
        "MEM 2400 16384 300000 270000 260000",
    ]


def packet(rows):
    body = "".join(PREFIX + row + "\n" for row in rows)
    return (ARM * 2 + body + PREFIX + "END " + sha(body.encode()) + "\n").encode()


def parse(raw):
    return replay(raw, PLAN, REPORT, META, INPUTS, OUTPUTS)


def test_full_panel_one_step_and_nearest_rank():
    raw = packet(lines()).replace(b"\n", b"\r\n")
    result = parse(raw)
    assert result["max_error_by_vector"] == [1, 0]
    assert result["capture_sha256"] == sha(raw)
    assert result["hardware_qualification"] == "pending"
    assert result["peak_internal_sram_bytes"] == 100000  # arena already in static RAM
    assert [result[k] for k in ("p50_us", "p95_us", "p99_us")] == [50, 95, 99]


@pytest.mark.parametrize(
    ("i", "change"),
    [
        (0, ("esp32c3", "esp32")),
        (0, ("012345abcdef", "012345abcdee")),
        (0, ("b" * 64, "a" * 64)),
        (0, ("d" * 64, "f" * 64)),
        (0, ("e" * 64, "f" * 64)),
        (0, ("123", "124")),
        (0, ("2 1", "2 2")),
        (1, (sha(INPUTS[:1]), sha(INPUTS[1:]))),
        (2, ("7f81", "7f82")),  # nonwinning code
        (2, ("7f81", "7f7f")),  # absolute difference 255
        (2, ("7f81", "7f")),
        (4, ("0002", "0101")),  # winner changes within one step
        (4, ("1 0", "0 0")),
        (5, ("0 10", "1 10")),
        (5, ("5100", "5049")),
        (6, ("100", "0")),
        (7, ("US 1", "US 0")),
        (-1, ("2400", "16385")),
        (-1, ("16384", "32768")),
        (-1, ("260000", "0")),
        (-1, ("260000", "270001")),
        (-1, ("260000", "1000")),
        (-1, ("300000", "500000")),
    ],
)
def test_bad_records_even_with_new_digest(i, change):
    rows = lines()
    rows[i] = rows[i].replace(*change)
    with pytest.raises(ValueError):
        parse(packet(rows))


def test_reject_partial_mixed_or_replayed_evidence(tmp_path):
    raw = packet(lines())
    for altered in (
        raw[:-1],
        raw + raw,
        raw + b"\n",
        raw.replace(ARM.encode(), b""),
        raw.replace(b"@1111", b"@3333", 1),
        raw.replace(b".2222", b".3333", 1),
        raw.replace(b"US 0 100", b"US 0 101"),
        raw.replace(b"OUTPUT", b"BYOM_FAIL", 1),
        packet(lines()[:-1]),
        packet(lines()[:3] + lines()[5:]),
        packet(lines()[:3] + lines()[2:]),
        packet(lines()[:99] + lines()[100:]),
    ):
        with pytest.raises(ValueError):
            parse(altered)
    path = tmp_path / "capture"
    path.write_bytes(raw + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        pinned(path, sha(raw), 50000)


def test_spatial_chunks_cover_all_codes():
    meta = dict(META, output=dict(bytes=49, shape=[1, 7, 7, 1]))
    rows = lines()
    for i in (1, 0):
        pos = 2 + i * 2
        rows[pos : pos + 1] = [f"OUTPUT {i} 0 {'00' * 48}", f"OUTPUT {i} 48 01"]
    assert replay(packet(rows), PLAN, REPORT, meta, INPUTS, bytes(98))["output_elements"] == 98
    rows[3] = "OUTPUT 0 47 01"
    with pytest.raises(ValueError, match="chunk"):
        replay(packet(rows), PLAN, REPORT, meta, INPUTS, bytes(98))


def test_separate_qualification_profile(tmp_path):
    pytest.importorskip("ai_edge_litert.interpreter")
    model, inputs = example(tmp_path, True)
    project = tmp_path / "qualification"
    default = tmp_path / "normal"
    generate(model, inputs, default)
    pin = generate(model, inputs, project, qualification=True)
    verify_project(project, pin)
    assert json.loads((project / "manifest.json").read_bytes())["qualification"] is True
    assert not (default / "replay.py").exists()
    assert "USB_SERIAL_JTAG" not in (default / "sdkconfig.defaults").read_text()
    assert "USB_SERIAL_JTAG=y" in (project / "sdkconfig.defaults").read_text()
    for key in ("model.tflite", "inputs.bin", "outputs.bin", "preflight.json"):
        assert (project / key).read_bytes() == (default / key).read_bytes()
    (project / "replay.py").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed source"):
        verify_project(project, pin)
