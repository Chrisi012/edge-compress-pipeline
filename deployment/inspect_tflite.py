"""Inspect external TFLite graphs without constructing an interpreter or training model."""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import tflite

from deployment.evidence import digest

MAX_BYTES = 64 * 1024**2
# Conservative inspection profile, not a kernel registry. Versions outside the
# reviewed set remain visible, including future builtins absent from the schema.
VERSIONS = {
    "CONV_2D": {3},
    "DEPTHWISE_CONV_2D": {3},
    "FULLY_CONNECTED": {4, 5, 12},
    "AVERAGE_POOL_2D": {2},
    "MAX_POOL_2D": {2},
    "PAD": {2},
    "RESHAPE": {1},
    "RELU": {1, 2},
    "RELU6": {1, 2},
    "SOFTMAX": {2},
    "ADD": {2},
    "MUL": {2},
}
WEIGHTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
OPTIONS = {
    "CONV_2D": "Conv2DOptions",
    "DEPTHWISE_CONV_2D": "DepthwiseConv2DOptions",
    "FULLY_CONNECTED": "FullyConnectedOptions",
    "AVERAGE_POOL_2D": "Pool2DOptions",
    "MAX_POOL_2D": "Pool2DOptions",
    "PAD": "PadOptions",
    "RESHAPE": "ReshapeOptions",
    "SOFTMAX": "SoftmaxOptions",
    "ADD": "AddOptions",
    "MUL": "MulOptions",
}


def _names(enum):
    return {v: k for k, v in vars(enum).items() if type(v) is int}


TYPES = _names(tflite.TensorType)
BUILTINS = _names(tflite.BuiltinOperator)
OPTION_NAMES = _names(tflite.BuiltinOptions)


class InvalidModel(ValueError):
    """The inspected structure cannot be read consistently."""


def _require(condition, message):
    if not condition:
        raise InvalidModel(message)


def _table(obj):
    # Generated Python accessors are lazy and allow negative Python offsets.
    # Check each table before following any field in it. Shared vtables may
    # occur on either side of the table.
    table = getattr(obj, "_tab", obj)
    buf, pos = table.Bytes, table.Pos
    _require(8 <= pos <= len(buf) - 4, "Invalid table offset")
    start = pos - struct.unpack_from("<i", buf, pos)[0]
    _require(8 <= start <= len(buf) - 4, "Invalid vtable offset")
    length, size = struct.unpack_from("<HH", buf, start)
    _require(
        4 <= length <= 512
        and length % 2 == 0
        and start + length <= len(buf)
        and size >= 4
        and pos + size <= len(buf),
        "Invalid table size",
    )
    for (offset,) in struct.iter_unpack("<H", buf[start + 4 : start + length]):
        _require(offset == 0 or 4 <= offset < size, "Invalid table field")
    return obj


class _Reader:
    """Bound work even if many fields alias the same vector or string."""

    def __init__(self):
        self.remaining = 500_000
        self.issues = []

    def issue(self, message):
        self.issues.append(message)

    def consume(self, count):
        self.remaining -= count
        _require(self.remaining >= 0, "Inspection metadata limit exceeded")

    def vector(self, obj, field, *, tables=False, limit=65536):
        n = getattr(obj, field + "Length")()
        _require(n <= limit, f"Oversized {field} vector")
        self.consume(n * (8 if tables else 1))
        get = getattr(obj, field)
        return [_table(get(i)) if tables else get(i) for i in range(n)]

    def string(self, obj, slot):
        tab = obj._tab
        offset = tab.Offset(4 + 2 * slot)
        if not offset:
            return None
        start = tab.Vector(offset)
        length = tab.VectorLen(offset)
        self.consume(length)
        end = start + length
        _require(end < len(tab.Bytes) and tab.Bytes[end] == 0, "Truncated string")
        return tab.Bytes[start:end].decode("utf-8")

    def opcode(self, code, index):
        # TFLite kept the legacy byte field for builtin codes below 127.
        legacy = code.DeprecatedBuiltinCode()
        value = legacy
        field = code._tab.Offset(10)
        if field:
            value = struct.unpack_from("<i", code._tab.Bytes, code._tab.Pos + field)[0]
            if code._tab.Offset(4):
                _require(legacy == min(value, 127), "Conflicting builtin codes")
        version = code.Version()
        _require(value >= 0 and version > 0, "Invalid operator code or version")
        name = BUILTINS.get(value, "UNKNOWN")
        custom = self.string(code, 1)
        if name == "CUSTOM":
            _require(custom, "Missing custom operator name")
            self.issue(f"opcode {index}: custom operator")
        elif custom is not None:
            raise InvalidModel("Unexpected custom code on builtin")
        elif name not in VERSIONS:
            self.issue(f"opcode {index}: unsupported {name} ({value})")
        elif version not in VERSIONS[name]:
            self.issue(f"opcode {index}: unsupported {name} version {version}")
        return dict(index=index, builtin_code=value, name=name, custom_code=custom, version=version)

    def buffer(self, obj):
        length = obj.DataLength()
        field = obj._tab.Offset(4)
        if field:
            _require(obj._tab.Vector(field) + length <= len(obj._tab.Bytes), "Truncated buffer")
        if obj.Offset() or obj.Size():
            self.issue("External buffers are unsupported")
        return length

    def quantization(self, obj, dtype, shape, where):
        if obj is None:
            if dtype == "INT8":
                self.issue(f"{where}: missing INT8 quantization")
            return None
        q = _table(obj)
        if q.DetailsType() or q.Details() is not None:
            self.issue(f"{where}: unsupported quantization details")
        scales = self.vector(q, "Scale")
        zeros = self.vector(q, "ZeroPoint")
        axis = q.QuantizedDimension()
        _require(len(scales) == len(zeros), f"{where}: inconsistent quantization lengths")
        _require(all(math.isfinite(x) and x > 0 for x in scales), f"{where}: invalid scale")
        if dtype == "INT8" and not scales:
            self.issue(f"{where}: missing INT8 scales")
        if dtype in ("INT8", "INT32"):
            bound = 128 if dtype == "INT8" else 2**31
            _require(all(-bound <= z < bound for z in zeros), f"{where}: invalid zero point")
        if scales:
            _require(0 <= axis < max(1, len(shape)), f"{where}: invalid quantized dimension")
            if len(scales) > 1:
                _require(shape and shape[axis] == len(scales), f"{where}: invalid channel count")
        minimum = self.vector(q, "Min")
        maximum = self.vector(q, "Max")
        _require(all(math.isfinite(x) for x in minimum + maximum), f"{where}: nonfinite range")
        return dict(
            scales=scales, zero_points=zeros, quantized_dimension=axis, min=minimum, max=maximum
        )

    def tensor(self, tensor, index, buffers, graph):
        where = f"subgraph {graph} tensor {index}"
        shape = self.vector(tensor, "Shape", limit=32)
        signature = self.vector(tensor, "ShapeSignature", limit=32)
        if (
            (not shape and not tensor.HasRank())
            or any(d <= 0 for d in shape)
            or (signature and signature != shape)
        ):
            self.issue(f"{where}: dynamic or unknown shape")
        if tensor.IsVariable() or tensor.Sparsity() is not None or tensor.VariantTensorsLength():
            self.issue(f"{where}: variable, sparse or variant tensor")
        buffer = tensor.Buffer()
        _require(buffer < len(buffers), f"{where}: invalid buffer index")
        dtype = TYPES.get(tensor.Type(), "UNKNOWN")
        length = buffers[buffer]
        if dtype not in ("INT8", "INT32"):
            self.issue(f"{where}: unsupported dtype {dtype} ({tensor.Type()})")
        elif length and tensor.Sparsity() is None and all(d > 0 for d in shape):
            width = 1 if dtype == "INT8" else 4
            _require(length == width * math.prod(shape), f"{where}: wrong constant buffer size")
        quant = self.quantization(tensor.Quantization(), dtype, shape, where)
        if not length and quant and len(quant["scales"]) > 1:
            self.issue(f"{where}: per-axis activations")
        return dict(
            index=index,
            name=self.string(tensor, 3),
            shape=shape,
            shape_signature=signature,
            dtype=dtype,
            type_code=tensor.Type(),
            buffer=buffer,
            buffer_bytes=length,
            quantization=quant,
        )

    def graph(self, graph, index, buffers, codes):
        where = f"subgraph {index}"
        tensors = [
            self.tensor(t, i, buffers, index)
            for i, t in enumerate(self.vector(graph, "Tensors", tables=True))
        ]
        inputs = self.vector(graph, "Inputs")
        outputs = self.vector(graph, "Outputs")
        valid = range(len(tensors))
        _require(
            tensors and all(i in valid for i in inputs + outputs), f"{where}: invalid graph I/O"
        )
        if len(inputs) != 1 or len(outputs) != 1:
            self.issue(f"{where}: expected a single input and output")
        if any(tensors[i]["dtype"] != "INT8" for i in inputs + outputs):
            self.issue(f"{where}: expected INT8 graph I/O")
        constants = {i for i, t in enumerate(tensors) if t["buffer_bytes"]}
        _require(not constants.intersection(inputs), f"{where}: constant graph input")
        available = constants.union(inputs)
        auxiliary = set()
        operators = []
        for i, op in enumerate(self.vector(graph, "Operators", tables=True)):
            location = f"{where} operator {i}"
            ref = op.OpcodeIndex()
            _require(ref < len(codes), f"{location}: invalid opcode index")
            name = codes[ref]["name"]
            args = self.vector(op, "Inputs")
            results = self.vector(op, "Outputs")
            temps = self.vector(op, "Intermediates")
            _require(
                all(t in valid or t == -1 for t in args + temps)
                and all(t in valid for t in results),
                f"{location}: invalid tensor reference",
            )
            if (
                temps
                or op.MutatingVariableInputsLength()
                or op.CustomOptionsLength()
                or op.LargeCustomOptionsSize()
                or op.LargeCustomOptionsOffset()
                or op.BuiltinOptions2Type()
            ):
                self.issue(f"{location}: unsupported operator features")
            options = op.BuiltinOptions()
            tag = op.BuiltinOptionsType()
            _require(bool(tag) == (options is not None), f"{location}: inconsistent options")
            if options is not None:
                _table(options)
            if codes[ref]["version"] in VERSIONS.get(name, ()):
                if tag and OPTION_NAMES.get(tag) != OPTIONS.get(name, "NONE"):
                    self.issue(f"{location}: unexpected builtin options {tag}")
                if not tag and name in WEIGHTED | {"AVERAGE_POOL_2D", "MAX_POOL_2D"}:
                    self.issue(f"{location}: missing builtin options")
                _require(
                    all(t == -1 or t in available for t in args),
                    f"{location}: input without producer",
                )
                _require(
                    len(results) == 1 and results[0] not in available, f"{location}: invalid output"
                )
                self.check_inputs(name, args, tensors, auxiliary, location)
            available.update(results)
            operators.append(
                dict(
                    index=i,
                    opcode_index=ref,
                    name=name,
                    version=codes[ref]["version"],
                    builtin_options_type=tag,
                    inputs=args,
                    outputs=results,
                    intermediates=temps,
                )
            )
        _require(all(i in available for i in outputs), f"{where}: unproduced output")
        if not operators:
            self.issue(f"{where}: empty operator list")
        for t in tensors:
            if t["dtype"] == "INT32" and t["index"] not in auxiliary:
                self.issue(f"{where} tensor {t['index']}: INT32 outside constant bias or shape")
        return dict(
            index=index,
            name=self.string(graph, 4),
            inputs=inputs,
            outputs=outputs,
            tensors=tensors,
            operators=operators,
        )

    def check_inputs(self, name, args, tensors, auxiliary, location):
        if name in WEIGHTED:
            counts = {2, 3}
        elif name == "RESHAPE":
            counts = {1, 2}
        else:
            counts = {2} if name in {"ADD", "MUL", "PAD"} else {1}
        _require(len(args) in counts, f"{location}: wrong input count")
        for j, t in enumerate(args):
            bias = name in WEIGHTED and j == 2
            shape = name in {"PAD", "RESHAPE"} and j == 1
            if t == -1:
                _require(bias, f"{location}: invalid optional input")
                continue
            tensor = tensors[t]
            if bias or shape:
                auxiliary.add(t)
                if tensor["dtype"] != "INT32" or not tensor["buffer_bytes"]:
                    self.issue(f"{location}: expected constant INT32 bias or shape")
            elif tensor["dtype"] != "INT8":
                self.issue(f"{location}: expected INT8 data or weights")
            if name in WEIGHTED and j == 1:
                if not tensor["buffer_bytes"]:
                    self.issue(f"{location}: nonconstant weights")
                quant = tensor["quantization"]
                if quant and any(quant["zero_points"]):
                    self.issue(f"{location}: asymmetric INT8 weights")
                if quant and len(quant["scales"]) > 1:
                    axis = 3 if name == "DEPTHWISE_CONV_2D" else 0
                    if quant["quantized_dimension"] != axis:
                        self.issue(f"{location}: unsupported weight quantization axis")
            if bias:
                quant = tensor["quantization"]
                if not quant or not quant["scales"] or any(quant["zero_points"]):
                    self.issue(f"{location}: missing or asymmetric bias quantization")

    def inspect(self, data):
        _require(len(data) >= 16 and data[4:8] == b"TFL3", "Missing TFL3 identifier")
        model = _table(tflite.Model.GetRootAs(data, 0))
        _require(model.Version() == 3, "Unsupported TFLite schema version")
        buffers = [self.buffer(b) for b in self.vector(model, "Buffers", tables=True)]
        _require(buffers and buffers[0] == 0, "Expected empty buffer zero")
        codes = [
            self.opcode(c, i)
            for i, c in enumerate(self.vector(model, "OperatorCodes", tables=True))
        ]
        graphs = self.vector(model, "Subgraphs", tables=True)
        _require(graphs, "No subgraphs")
        if len(graphs) != 1:
            self.issue("Multiple subgraphs")
        return dict(
            model_version=model.Version(),
            description=self.string(model, 3),
            operator_codes=codes,
            buffer_bytes=buffers,
            subgraphs=[self.graph(g, i, buffers, codes) for i, g in enumerate(graphs)],
        )


def inspect_tflite(data: bytes) -> dict:
    """Describe one byte snapshot. No target, runtime or firmware is assumed."""
    report = dict(
        schema_version="1.0",
        model_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        hardware_feasibility="not_assessed",
    )
    reader = _Reader()
    try:
        _require(len(data) <= MAX_BYTES, "Model exceeds inspection size limit")
        report.update(reader.inspect(data))
    except InvalidModel as exc:
        report.update(status="invalid", issues=[str(exc)])
    except (struct.error, IndexError, TypeError, OverflowError, ValueError):
        report.update(status="invalid", issues=["Malformed TFLite FlatBuffer"])
    else:
        report.update(status="unsupported" if reader.issues else "supported", issues=reader.issues)
    report["report_sha256"] = digest(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, help="Create a new JSON file instead of stdout"
    )
    args = parser.parse_args(argv)
    try:
        if not args.model.is_file() or args.model.stat().st_size > MAX_BYTES:
            print("Expected a regular TFLite file of at most 64 MiB", file=sys.stderr)
            return 1
        with args.model.open("rb") as source:
            report = inspect_tflite(source.read(MAX_BYTES + 1))
        text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as out:
                out.write(text)
        else:
            sys.stdout.buffer.write(text.encode("utf-8"))
    except OSError as exc:
        print(f"Inspection failed: {exc}", file=sys.stderr)
        return 1
    return {"supported": 0, "unsupported": 2, "invalid": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
