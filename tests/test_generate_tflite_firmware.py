"""Independent FlatBuffer inputs and offline diagnostic checks only."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from deployment import generate_tflite_firmware as fw
from deployment.byom_c3.verify import CAP, build_report, verify_project
from deployment.inference import sha
from deployment.preflight_tflite import preflight
from tests.byom_fixtures import example
from tests.test_inspect_tflite import fixture
from tests.test_preflight_tflite import allowances, diamond


@pytest.mark.parametrize("cnn", [False, True])
def test_standalone_project_and_full_goldens(tmp_path, cnn):
    pytest.importorskip("ai_edge_litert.interpreter")
    model, inputs = example(tmp_path, cnn)
    project = tmp_path / "diagnostic"
    pin = fw.generate(model, inputs, project)
    assert pin == fw.generate(model, inputs, tmp_path / "other")
    assert pin == sha(project / "manifest.json")
    manifest = json.loads((project / "manifest.json").read_bytes())
    checked = json.loads((project / "preflight.json").read_bytes())
    assert manifest["preflight_status"] == checked["status"] == "unverified"
    assert checked["resources"]["firmware_flash_overhead_bytes"] is None
    assert manifest["preflight_sha256"] == checked["report_sha256"]
    assert manifest["model_sha256"] == sha(model)
    assert manifest["input_npy_sha256"] == sha(inputs)
    assert manifest["hardware_qualification"] == "not_assessed"
    assert manifest["device_parity"] == "not_run"
    assert manifest["litert"] == "2.4.1" and manifest["delegates"] is False
    assert manifest["logit_tolerance"] == 1 and manifest["vectors"] == 3
    assert manifest["output"]["shape"] == ([1, 2, 2, 2] if cnn else [1, 1])
    # Explicit reference codes include every channel of every spatial position.
    expected = np.array(
        [-128, 64, 0, 0, 64, -32, 127, -63, 3, -1, -9, 5, 15, -7, 21, -10] + [0] * 8
        if cnn
        else [64, 18, 0],
        np.int8,
    ).tobytes()
    assert (project / "outputs.bin").read_bytes() == expected
    codes = np.load(inputs, allow_pickle=False).tobytes()
    assert verify_project(project, pin) == model.read_bytes() + codes + expected
    header = (project / "main/model_data.h").read_text()
    assert header.count("r.Add") == 1
    assert ("r.AddConv2D()" if cnn else "r.AddFullyConnected()") in header
    assert "AddPad" not in header
    with pytest.raises(FileExistsError):
        fw.generate(model, inputs, project)
    with pytest.raises(ValueError, match="manifest SHA"):
        verify_project(project, "0" * 64)
    for name in (
        "model.tflite",
        "inputs.bin",
        "outputs.bin",
        "main/model_data.cc",
        "dependencies.lock",
    ):
        path = project / name
        original = path.read_bytes()
        path.write_bytes(original + b"x")
        with pytest.raises(ValueError, match="Changed source"):
            verify_project(project, pin)
        path.write_bytes(original)


def test_generated_resolver_is_scoped_and_deduplicated(tmp_path):
    pytest.importorskip("ai_edge_litert.interpreter")
    raw = diamond()
    model = tmp_path / "add.tflite"
    model.write_bytes(raw)
    inputs = tmp_path / "inputs.npy"
    np.save(inputs, np.arange(34, dtype=np.int8).reshape(2, 1, 17))
    assert preflight(raw, "esp32c3")["compatibility"]["resolver"] == "missing"
    project = tmp_path / "add"
    fw.generate(model, inputs, project)
    p = json.loads((project / "preflight.json").read_bytes())
    assert p["profile"]["resolver_scope"] == "standalone_diagnostic"
    assert p["profile"]["resolver"] == ["ADD"]
    assert (project / "main/model_data.h").read_text().count("r.AddAdd()") == 1
    assert preflight(raw, "esp32c3")["status"] == "unsupported"
    with pytest.raises(ValueError, match="diagnostic resolver"):
        preflight(raw, "esp32c3", diagnostic_resolver=["ADD", "CONV_2D"])


@pytest.mark.parametrize(
    "changes",
    [
        {"dynamic": True},
        {"opcode": 999},
        {"version": 5},
        {"dtype": 0},
        {"outputs": [3, 6]},
        {"ref": -2},
        {"scale": 0.5},
    ],
)
def test_invalid_or_unreviewed_stops_before_runtime(tmp_path, monkeypatch, changes):
    monkeypatch.setattr(fw, "_golden", lambda *a: pytest.fail("Unexpected inference"))
    model, inputs = example(tmp_path, False)
    model.write_bytes(fixture(**changes))
    with pytest.raises(ValueError):
        fw.generate(model, inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((0, 3), np.int8),
        np.zeros((1, 3), np.float32),
        np.zeros((1, 3), np.uint8),
        np.zeros((3, 1), np.int8),
        np.array([object()], object),
        np.zeros((66000, 3), np.int8),
    ],
)
def test_wrong_vectors_or_excess_payload(tmp_path, monkeypatch, data):
    model, inputs = example(tmp_path, False)
    np.save(inputs, data)
    monkeypatch.setattr(fw, "_golden", lambda *a: pytest.fail("Unexpected inference"))
    with pytest.raises(ValueError):
        fw.generate(model, inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_excess_and_wrong_litert_fail_closed(tmp_path, monkeypatch):
    model, inputs = example(tmp_path, True)
    result = preflight(model.read_bytes(), "esp32c3")
    estimates = allowances(result)
    estimates["firmware_flash_overhead_bytes"] = CAP
    monkeypatch.setattr(fw, "version", lambda _: "wrong")
    with pytest.raises(ValueError, match="estimated_budget_excess"):
        fw.generate(model, inputs, tmp_path / "out", estimates=estimates)
    with pytest.raises(ValueError, match="ai-edge-litert"):
        fw.generate(model, inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cpp_compares_all_codes_including_nonwinner(tmp_path):
    if not shutil.which("g++"):
        pytest.skip("Needs C++17")
    program = tmp_path / "compare.cpp"
    program.write_text(r"""
#include "compare.h"
#include <cassert>
int main() {
  int8_t a[] = {127,0,1,-128}, b[] = {127,0,1,-126};
  auto error = Compare(a,b,4);
  assert(error.winner_matches && error.changed == 1 && error.max_error == 2);
  b[3] = 127;
  assert(Compare(a,b,4).max_error == 255);
  b[3] = -128;
  assert(Compare(a,b,4).changed == 0);
  int8_t x[] = {0,1}, y[] = {1,0};
  assert(!Compare(x,y,2).winner_matches);
}
""")
    exe = tmp_path / "compare.exe"
    subprocess.run(
        ["g++", "-std=c++17", "-I", str(fw.TEMPLATES), str(program), "-o", str(exe)], check=True
    )
    subprocess.run([str(exe)], check=True)


def test_image_cap_and_linked_payload(tmp_path, monkeypatch):
    # Synthetic byte strings exercise rejection only. Real IDF builds run separately.
    from deployment.byom_c3 import verify

    monkeypatch.setattr(verify, "verify_project", lambda *a, **kw: b"expected")
    (tmp_path / "sdkconfig").write_text("CONFIG_IDF_TARGET_ESP32C3=y\n")
    (tmp_path / "build").mkdir()
    image = tmp_path / "build/byom.bin"
    image.write_bytes(bytes(CAP + 1))
    with pytest.raises(ValueError, match="256 KiB"):
        build_report(tmp_path, "fixture")
    image.write_bytes(bytes(CAP))
    with pytest.raises(ValueError, match="payload"):
        build_report(tmp_path, "fixture")
