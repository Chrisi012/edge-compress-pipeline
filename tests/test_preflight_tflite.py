"""Static BYOM checks. Byte allowances below are test inputs, never measurements."""

import hashlib
import json
import re
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
import tflite as tf
import yaml

from deployment.evidence import digest
from deployment.inspect_tflite import inspect_tflite
from deployment.preflight_tflite import main, preflight
from deployment.tflm_profiles import TARGETS, target_profile
from tests.test_inspect_tflite import fixture

CAP = 256 * 1024
ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / "examples/esp32_imu"


def allowances(report):
    return dict(
        model_sha256=report["model_sha256"],
        inspection_sha256=report["inspection_sha256"],
        profile_sha256=report["profile_sha256"],
        firmware_flash_overhead_bytes=180000,
        persistent_arena_bytes=1025,
        non_arena_sram_bytes=80000,
    )


def diamond():
    """Two ADDs read the same input. A third joins their distinct outputs."""
    b = flatbuffers.Builder(512)

    def vector(items):
        return b.CreateNumpyVector(np.array(items, dtype=np.int32))

    def offsets(items):
        b.StartVector(4, len(items), 4)
        for t in reversed(items):
            b.PrependUOffsetTRelative(t)
        return b.EndVector()

    tf.BufferStart(b)
    buffers = offsets([tf.BufferEnd(b)])
    tf.OperatorCodeStart(b)
    tf.OperatorCodeAddVersion(b, 2)
    codes = offsets([tf.OperatorCodeEnd(b)])  # ADD is code zero.
    scales = b.CreateNumpyVector(np.array([0.25], dtype=np.float32))
    zeros = b.CreateNumpyVector(np.array([0], dtype=np.int64))
    tf.QuantizationParametersStart(b)
    tf.QuantizationParametersAddScale(b, scales)
    tf.QuantizationParametersAddZeroPoint(b, zeros)
    q = tf.QuantizationParametersEnd(b)
    dims = vector([1, 17])
    tensors = []
    for _ in range(4):
        tf.TensorStart(b)
        tf.TensorAddType(b, tf.TensorType.INT8)
        tf.TensorAddShape(b, dims)
        tf.TensorAddQuantization(b, q)
        tensors.append(tf.TensorEnd(b))
    ops = []
    for i, parents in enumerate(([0, 0], [0, 0], [1, 2]), start=1):
        inputs, outputs = vector(parents), vector([i])
        tf.AddOptionsStart(b)
        opts = tf.AddOptionsEnd(b)
        tf.OperatorStart(b)
        tf.OperatorAddInputs(b, inputs)
        tf.OperatorAddOutputs(b, outputs)
        tf.OperatorAddBuiltinOptionsType(b, tf.BuiltinOptions.AddOptions)
        tf.OperatorAddBuiltinOptions(b, opts)
        ops.append(tf.OperatorEnd(b))
    ts, ops = offsets(tensors), offsets(ops)
    inputs, outputs = vector([0]), vector([3])
    tf.SubGraphStart(b)
    tf.SubGraphAddTensors(b, ts)
    tf.SubGraphAddInputs(b, inputs)
    tf.SubGraphAddOutputs(b, outputs)
    tf.SubGraphAddOperators(b, ops)
    graphs = offsets([tf.SubGraphEnd(b)])
    tf.ModelStart(b)
    tf.ModelAddVersion(b, 3)
    tf.ModelAddSubgraphs(b, graphs)
    tf.ModelAddBuffers(b, buffers)
    tf.ModelAddOperatorCodes(b, codes)
    b.Finish(tf.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.mark.parametrize("target", TARGETS)
def test_profile_matches_pins_and_resolver(target):
    profile = target_profile(target)
    lock = yaml.safe_load((FIRMWARE / "locks" / f"{target}.lock").read_bytes())
    assert profile["profile_version"] == "1.0"
    assert profile["target"] == lock["target"] == target
    for name, key in [
        ("idf", "esp_idf"),
        ("espressif/esp-nn", "esp_nn"),
        ("espressif/esp-tflite-micro", "esp_tflite_micro"),
    ]:
        assert lock["dependencies"][name]["version"] == profile[key]
    source = (FIRMWARE / "main/main.cpp").read_text()
    registered = re.findall(r"resolver\.Add(\w+)\(", source)
    assert sorted(s.lower().replace("_", "") for s in profile["resolver"]) == sorted(
        s.lower() for s in registered
    )
    assert f"alignas({profile['alignment_bytes']}) uint8_t tensor_arena" in source
    config = (FIRMWARE / "main/Kconfig.projbuild").read_text()
    assert (
        int(re.search(r"config EDGE_ARENA_BYTES\b.*?default (\d+)", config, re.S)[1])
        == profile["reserved_arena_bytes"]
    )
    assert profile["application_flash_limit_bytes"] == profile["sram_limit_bytes"] == CAP
    assert profile["arena_limit_bytes"] == 65536


@pytest.mark.parametrize("target", TARGETS)
def test_dense_constants_liveness_and_binding(target):
    raw = fixture()
    result = preflight(raw, target)
    assert result == preflight(raw, target)
    assert result["status"] == "unverified"
    assert result["compatibility"]["operators"][0]["input_types"] == ["INT8", "INT8", "INT32"]
    assert result["model_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["inspection_sha256"] == inspect_tflite(raw)["report_sha256"]
    assert result["profile_sha256"] == digest(result["profile"])
    resources = result["resources"]
    assert resources["model_bytes"] == len(raw)
    assert resources["application_flash_bytes"] is resources["total_sram_bytes"] is None
    assert resources["required_arena_bytes"] is None
    memory = resources["liveness"]
    assert memory["peak_activation_bytes"] == 5
    assert memory["peak_aligned_activation_bytes"] == 32
    assert [r["live_tensors"] for r in memory["trace"]] == [["0", "3"], ["3", "6"]]
    inputs = allowances(result)
    full = preflight(raw, target, estimates=inputs)
    assert full["status"] == "estimated_fit"
    assert full["estimates_sha256"] == digest(inputs)
    assert full["resources"]["required_arena_bytes"] == 32 + 1040
    assert full["resources"]["total_sram_bytes"] == 80000 + 16384
    assert full["resources"]["application_flash_bytes"] == 180000 + len(raw)
    assert full["hardware_qualification"] == "not_assessed"
    assert full["compatibility"]["firmware_integration"] == "not_assessed"
    assert full["evidence_kind"] == "estimated" and "measured_feasible" not in json.dumps(full)
    assert full.pop("report_sha256") == digest(full)


def test_target_specific_conv_scratch_is_never_imputed():
    data = fixture(cnn=True)
    inputs = allowances(preflight(data, "esp32"))
    result = preflight(data, "esp32", estimates=inputs)
    assert result["status"] == "unverified"
    assert result["resources"]["unknown"] == ["scratch_bytes"]
    memory = result["resources"]["liveness"]
    assert memory["unknown_scratch_indices"] == [0]
    assert memory["trace"][0]["scratch_bytes"] is memory["peak_transient_bytes"] is None
    assert result["checks"]["required_arena_bytes"]["verdict"] == "unknown"
    inputs["scratch_bytes"] = {"0": 33}
    fit = preflight(data, "esp32", estimates=inputs)
    assert fit["status"] == "estimated_fit"
    assert fit["resources"]["required_arena_bytes"] == 32 + 48 + 1040
    inputs["scratch_bytes"] = {"0": 16384}
    assert preflight(data, "esp32", estimates=inputs)["status"] == "estimated_budget_excess"
    c3 = preflight(data, "esp32c3")
    assert result["profile_sha256"] != c3["profile_sha256"]
    assert c3["resources"]["liveness"]["trace"][0]["scratch_bytes"] == 0
    assert c3["status"] == "unverified"
    assert preflight(data, "esp32c3", estimates=allowances(c3))["status"] == "estimated_fit"


def test_branch_keeps_input_and_both_results_live_but_requires_new_resolver():
    data = diamond()
    r = preflight(data, "esp32c3", estimates=allowances(preflight(data, "esp32c3")))
    assert r["status"] == "unsupported"
    c = r["compatibility"]
    assert (c["structural"], c["runtime"], c["resolver"]) == (
        "supported",
        "signature_match",
        "missing",
    )
    m = r["resources"]["liveness"]
    assert [row["live_tensors"] for row in m["trace"]] == [
        ["0", "1"],
        ["0", "1", "2"],
        ["1", "2", "3"],
    ]
    assert m["peak_activation_bytes"] == 51 and m["peak_aligned_activation_bytes"] == 96


@pytest.mark.parametrize(
    "changes",
    [
        {"opcode": 999},
        {"opcode": tf.BuiltinOperator.CUSTOM, "custom": "Other"},
        {"version": 5},
        {"output_type": tf.TensorType.UINT8},
        {"dtype": tf.TensorType.FLOAT32},
        {"scale": 0.5},
        {"dynamic": True},
        {"asymmetric": True},
        {"buffer": 90},
        {"ref": 999},
    ],
)
def test_unqualified_signatures_never_fit(changes):
    raw = fixture(**changes)
    r = preflight(raw, "esp32")
    assert r["status"] == "unsupported"
    assert preflight(raw, "esp32", estimates=allowances(r))["status"] == "unsupported"
    if changes in ({"version": 5}, {"scale": 0.5}):
        assert r["resources"]["liveness"]["trace"][0]["scratch_bytes"] is None
        c = r["compatibility"]
        assert (c["structural"], c["runtime"], c["resolver"]) == (
            "supported",
            "outside_profile",
            "registered",
        )


def test_no_unchecked_path_or_liveness_for_corrupt_graph(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unchecked graph parsing")

    monkeypatch.setattr("models.liveness._lite", forbidden)
    assert preflight(fixture(), "esp32")["status"] == "unverified"
    monkeypatch.setattr("models.liveness.live_memory", forbidden)
    for data in [b"bad", fixture()[:60], fixture(missing_input=True), fixture(opcode_ref=3)]:
        r = preflight(data, "esp32c3")
        assert r["status"] == "unsupported" and r["compatibility"]["structural"] == "invalid"
        assert r["resources"]["liveness"] is None


@pytest.mark.parametrize(
    "field", ["firmware_flash_overhead_bytes", "non_arena_sram_bytes", "persistent_arena_bytes"]
)
def test_caps_are_inclusive_and_missing_components_do_not_pass(field):
    raw = fixture()
    doc = allowances(preflight(raw, "esp32c3"))
    del doc[field]
    assert preflight(raw, "esp32c3", estimates=doc)["status"] == "unverified"
    doc[field] = {
        "firmware_flash_overhead_bytes": CAP - len(raw),
        "non_arena_sram_bytes": CAP - 16384,
        "persistent_arena_bytes": 16384 - 32,
    }[field]
    assert preflight(raw, "esp32c3", estimates=doc)["status"] == "estimated_fit"
    doc[field] += 1
    assert preflight(raw, "esp32c3", estimates=doc)["status"] == "estimated_budget_excess"


def test_known_overruns_dominate_unknowns():
    data = fixture(cnn=True)
    # Large constant-free NHWC feature maps, keeping the 1x1 filter consistent.
    raw = bytearray(data)
    graph = tf.Model.GetRootAs(raw, 0).Subgraphs(0)
    for index in (0, 3):
        graph.Tensors(index).ShapeAsNumpy()[1:3] = [128, 128]
    r = preflight(bytes(raw), "esp32")
    assert r["status"] == "estimated_budget_excess"
    assert r["resources"]["required_arena_bytes"] is None
    assert r["checks"]["required_arena_bytes"]["known_bytes"] == 3 * 128**2
    large = preflight(data + bytes(CAP), "esp32")
    assert large["status"] == "estimated_budget_excess"
    assert large["checks"]["application_flash_bytes"]["verdict"] == "excess"


@pytest.mark.parametrize(
    "update",
    [
        {"model_sha256": "a" * 64},
        {"profile_sha256": "b" * 64},
        {"inspection_sha256": "c" * 64},
        {"application_flash_limit_bytes": 2 * CAP},
        {"scratch_bytes": {"0": 0}},
        {"scratch_bytes": {"1": 16}},
        {"persistent_arena_bytes": True},
        {"firmware_flash_overhead_bytes": 0},
        {"non_arena_sram_bytes": -1},
    ],
)
def test_no_stale_unbound_or_invalid_estimates(update):
    raw = fixture(cnn=True)
    doc = allowances(preflight(raw, "esp32"))
    with pytest.raises(ValueError):
        preflight(raw, "esp32", estimates=doc | update)


def test_cli_exits_and_deterministic_reports(tmp_path, capsys):
    path = tmp_path / "model.tflite"
    path.write_bytes(fixture())
    args = [str(path), "--target", "esp32"]
    assert main(args) == 4
    first = capsys.readouterr().out
    output = tmp_path / "r.json"
    assert main(args + ["-o", str(output)]) == 4
    assert output.read_bytes() == first.encode()
    assert main(args + ["-o", str(path)]) == 1 and path.read_bytes() == fixture()
    estimates = tmp_path / "costs.json"
    estimates.write_text(json.dumps(allowances(json.loads(first))))
    assert main(args + ["--estimates", str(estimates)]) == 0
    estimates.write_text('{"scratch_bytes":{},"scratch_bytes":{}}')
    assert main(args + ["--estimates", str(estimates)]) == 1
    for data, code in [(b"invalid", 1), (diamond(), 2), (fixture() + bytes(CAP), 3)]:
        path.write_bytes(data)
        assert main(args) == code
