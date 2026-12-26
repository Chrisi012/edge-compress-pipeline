"""Independent FlatBuffers fixtures. No project exporter, checkpoints or datasets."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
import tflite as tf

from deployment.evidence import digest
from deployment.inspect_tflite import inspect_tflite

I8, I32 = tf.TensorType.INT8, tf.TensorType.INT32


def fixture(
    *,
    cnn=False,
    dtype=I8,
    output_type=I8,
    opcode=None,
    version=None,
    inputs=(0,),
    outputs=None,
    dynamic=False,
    variable=False,
    scale=0.25,
    zero=0,
    axis=0,
    weight_size=None,
    ref=0,
    buffer=1,
    custom=None,
    graphs=1,
    missing_quant=False,
    opcode_ref=0,
    missing_input=False,
    asymmetric=False,
    bad_options=False,
    missing_zeros=False,
):
    """Build two dense layers or a 1x1 NHWC convolution with two output channels."""
    b = flatbuffers.Builder(512)

    def vector(items, dtype=np.int32):
        return b.CreateNumpyVector(np.asarray(items, dtype=dtype))

    def offsets(items):
        b.StartVector(4, len(items), 4)
        for item in reversed(items):
            b.PrependUOffsetTRelative(item)
        return b.EndVector()

    def tensor(name, shape, kind, slot, scales, zeros, dim=0):
        label = b.CreateString(name)
        dims = vector(shape)
        sig = vector([-1, *shape[1:]]) if dynamic and name == "input" else None
        sv, zv = vector(scales, np.float32), vector(zeros, np.int64)
        tf.QuantizationParametersStart(b)
        tf.QuantizationParametersAddScale(b, sv)
        if not missing_zeros:
            tf.QuantizationParametersAddZeroPoint(b, zv)
        tf.QuantizationParametersAddQuantizedDimension(b, dim)
        q = tf.QuantizationParametersEnd(b)
        tf.TensorStart(b)
        tf.TensorAddName(b, label)
        tf.TensorAddType(b, kind)
        tf.TensorAddShape(b, dims)
        tf.TensorAddBuffer(b, slot)
        if not (missing_quant and name == "input"):
            tf.TensorAddQuantization(b, q)
        if sig:
            tf.TensorAddShapeSignature(b, sig)
        if variable and name == "input":
            tf.TensorAddIsVariable(b, True)
        return tf.TensorEnd(b)

    def operator(args, result):
        args, result = vector(args), vector([result])
        if cnn:
            tf.Conv2DOptionsStart(b)
            tf.Conv2DOptionsAddStrideH(b, 1)
            tf.Conv2DOptionsAddStrideW(b, 1)
            options = tf.Conv2DOptionsEnd(b)
            kind = tf.BuiltinOptions.Conv2DOptions
        else:
            tf.FullyConnectedOptionsStart(b)
            tf.FullyConnectedOptionsAddFusedActivationFunction(b, tf.ActivationFunctionType.RELU)
            options = tf.FullyConnectedOptionsEnd(b)
            kind = tf.BuiltinOptions.FullyConnectedOptions
        tf.OperatorStart(b)
        tf.OperatorAddOpcodeIndex(b, opcode_ref)
        tf.OperatorAddInputs(b, args)
        tf.OperatorAddOutputs(b, result)
        if opcode is None:
            tf.OperatorAddBuiltinOptionsType(b, 255 if bad_options else kind)
            tf.OperatorAddBuiltinOptions(b, options)
        return tf.OperatorEnd(b)

    sizes = [None, weight_size if weight_size is not None else (2 if cnn else 6), 8]
    if not cnn:
        sizes.extend([2, 4])
    buffers = []
    for size in sizes:
        data = b.CreateByteVector(bytes(range(size))) if size else None
        tf.BufferStart(b)
        if data:
            tf.BufferAddData(b, data)
        buffers.append(tf.BufferEnd(b))
    buffers = offsets(buffers)
    weights = [0.5, 0.125] if cnn else [0.5]
    tensors = [
        tensor("input", [1, 2, 2, 1] if cnn else [1, 3], dtype, 0, [scale], [zero]),
        tensor(
            "weights",
            [2, 1, 1, 1] if cnn else [2, 3],
            I8,
            buffer,
            weights,
            [int(asymmetric)] * len(weights),
            axis,
        ),
        tensor("bias", [2], I32, 2, [0.25 * x for x in weights], [0] * len(weights)),
        tensor(
            "conv" if cnn else "hidden",
            [1, 2, 2, 2] if cnn else [1, 2],
            output_type,
            0,
            [0.25],
            [0],
        ),
    ]
    operators = [operator([ref, 1, 2], 3)]
    if not cnn:
        tensors.extend(
            [
                tensor("w2", [1, 2], I8, 3, [0.5], [0]),
                tensor("b2", [1], I32, 4, [0.125], [0]),
                tensor("output", [1, 1], output_type, 0, [0.25], [0]),
            ]
        )
        operators.append(operator([6 if missing_input else 3, 4, 5], 6))
    if len(inputs) > 1:
        tensors.append(tensor("extra", [1], I8, 0, [0.25], [0]))
    ins = vector(inputs)
    outs = vector(outputs if outputs is not None else [len(tensors) - 1])
    ops, ts = offsets(operators), offsets(tensors)
    tf.SubGraphStart(b)
    tf.SubGraphAddTensors(b, ts)
    tf.SubGraphAddOperators(b, ops)
    tf.SubGraphAddInputs(b, ins)
    tf.SubGraphAddOutputs(b, outs)
    subgraphs = offsets([tf.SubGraphEnd(b)] * graphs)
    code = (
        opcode
        if opcode is not None
        else (tf.BuiltinOperator.CONV_2D if cnn else tf.BuiltinOperator.FULLY_CONNECTED)
    )
    custom_name = b.CreateString(custom) if custom else None
    tf.OperatorCodeStart(b)
    tf.OperatorCodeAddBuiltinCode(b, code)
    tf.OperatorCodeAddDeprecatedBuiltinCode(b, min(code, 127))
    tf.OperatorCodeAddVersion(b, version if version is not None else (3 if cnn else 4))
    if custom_name:
        tf.OperatorCodeAddCustomCode(b, custom_name)
    codes = offsets([tf.OperatorCodeEnd(b)])
    tf.ModelStart(b)
    tf.ModelAddVersion(b, 3)
    tf.ModelAddSubgraphs(b, subgraphs)
    tf.ModelAddBuffers(b, buffers)
    tf.ModelAddOperatorCodes(b, codes)
    b.Finish(tf.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.mark.parametrize("cnn", [False, True])
def test_external_int8_graph(cnn):
    raw = fixture(cnn=cnn)
    report = inspect_tflite(raw)
    assert report["status"] == "supported", report
    assert report["hardware_feasibility"] == "not_assessed"
    assert report["schema_version"] == "1.0" and report["model_version"] == 3
    assert report["sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["model_bytes"] == len(raw)
    assert report.pop("report_sha256") == digest(report)
    (graph,) = report["subgraphs"]
    assert graph["inputs"] == [0] and graph["outputs"] == ([3] if cnn else [6])
    assert [op["inputs"] for op in graph["operators"]] == (
        [[0, 1, 2]] if cnn else [[0, 1, 2], [3, 4, 5]]
    )
    assert [(o["name"], o["version"]) for o in graph["operators"]] == (
        [("CONV_2D", 3)] if cnn else [("FULLY_CONNECTED", 4)] * 2
    )
    x, w, bias, *_ = graph["tensors"]
    assert x["dtype"] == "INT8" and x["name"] == "input"
    assert x["shape"] == ([1, 2, 2, 1] if cnn else [1, 3])
    assert bias["dtype"] == "INT32" and bias["buffer_bytes"] == 8
    q = w["quantization"]
    assert q["quantized_dimension"] == 0
    assert q["scales"] == ([0.5, 0.125] if cnn else [0.5])
    assert q["zero_points"] == ([0, 0] if cnn else [0])


@pytest.mark.parametrize(
    ("changes", "issue"),
    [
        ({"dtype": tf.TensorType.FLOAT32}, "FLOAT32"),
        ({"output_type": tf.TensorType.UINT8}, "UINT8"),
        ({"dtype": 99}, "UNKNOWN"),
        ({"variable": True}, "variable"),
        ({"dynamic": True}, "dynamic"),
        ({"missing_quant": True}, "missing INT8"),
        ({"graphs": 2}, "Multiple subgraphs"),
        ({"inputs": [0, 7], "outputs": [6]}, "single input"),
        ({"asymmetric": True}, "asymmetric INT8 weights"),
        ({"bad_options": True}, "unexpected builtin options"),
        ({"outputs": [3, 6]}, "single input"),
        ({"version": 123}, "version 123"),
        ({"opcode": 999}, "UNKNOWN (999)"),
        ({"opcode": tf.BuiltinOperator.CUSTOM, "custom": "FancyLayer"}, "custom"),
    ],
)
def test_unsupported_is_visible(changes, issue):
    report = inspect_tflite(fixture(**changes))
    assert report["status"] == "unsupported", report
    assert any(issue in item for item in report["issues"])
    assert report["operator_codes"][0]["custom_code"] == changes.get("custom")
    assert report["hardware_feasibility"] == "not_assessed"


@pytest.mark.parametrize(
    "changes",
    [
        {"graphs": 0},
        {"missing_zeros": True},
        {"ref": -2},
        {"ref": 10},
        {"buffer": 44},
        {"weight_size": 5},
        {"opcode_ref": 1},
        {"scale": 0},
        {"scale": float("inf")},
        {"scale": float("nan")},
        {"zero": -129},
        {"axis": 4},
        {"cnn": True, "axis": 1},
        {"outputs": [-1]},
        {"inputs": [10]},
        {"missing_input": True},
        {"version": 0},
    ],
)
def test_malformed_graph_is_invalid(changes):
    report = inspect_tflite(fixture(**changes))
    assert report["status"] == "invalid" and report["issues"]
    assert "subgraphs" not in report
    json.dumps(report, allow_nan=False)


def test_damaged_offsets_vectors_and_identifier():
    raw = fixture()
    root = tf.Model.GetRootAs(raw, 0)._tab
    count = root.Vector(root.Offset(8)) - 4
    for data in [
        b"",
        b"\xff" * 4 + b"TFL3" + bytes(30),
        raw[:4] + b"TEST" + raw[8:],
        raw[:-20],
        raw[:count] + struct.pack("<I", 2**32 - 1) + raw[count + 4 :],
    ]:
        assert inspect_tflite(data)["status"] == "invalid"


def test_cli_deterministic_portable_no_overwrite(tmp_path):
    model = tmp_path / "input.tflite"
    output = tmp_path / "inspection.json"
    model.write_bytes(fixture())
    cmd = [sys.executable, "-m", "deployment.inspect_tflite"]

    def run(*args):
        return subprocess.run(
            [*cmd, *args], cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=30
        )

    first = run(model)
    assert first.returncode == 0 and not first.stderr
    report = json.loads(first.stdout)
    assert report == inspect_tflite(model.read_bytes())
    renamed = model.rename(tmp_path / "renamed.bin")
    assert run(renamed, "-o", output).returncode == 0
    assert output.read_bytes() == first.stdout
    assert run(renamed, "-o", renamed).returncode == 1
    assert renamed.read_bytes() == fixture()
    for data, code, status in [
        (fixture(dynamic=True), 2, "unsupported"),
        (b"broken", 1, "invalid"),
    ]:
        renamed.write_bytes(data)
        result = run(renamed)
        assert result.returncode == code and json.loads(result.stdout)["status"] == status
        assert b"Traceback" not in result.stderr
