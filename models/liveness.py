"""Static, unfused batch-one memory estimates from the actual deployment graph."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import onnx
import tflite


class Op(NamedTuple):
    kind: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def live_memory(
    ops: list[Op],
    sizes: dict[str, int],
    inputs: set[str],
    outputs: set[str],
    workspace: dict[str, int] | None = None,
) -> dict:
    """Allocate outputs before releasing last-use inputs. Graph outputs stay pinned.

    Static initializers are excluded by the readers. Views count as copies, with
    no reuse assumed within an operator. Workspace is transient at that op only.
    """
    workspace = workspace or {}
    last = {name: i for i, op in enumerate(ops) for name in op.inputs}
    last.update(dict.fromkeys(outputs, len(ops)))
    live = inputs.copy()
    trace = []
    for i, op in enumerate(ops):
        if not live.issuperset(op.inputs):
            raise ValueError(f"Unknown or released input at {op.kind}")
        live.update(op.outputs)
        total = sum(sizes[n] for n in live)
        scratch = workspace.get(op.kind)
        trace.append(
            dict(
                index=i,
                operator=op.kind,
                live_bytes=total,
                workspace_bytes=scratch,
                total_bytes=total + (scratch or 0),
                live_tensors=sorted(live),
            )
        )
        live = {n for n in live if last.get(n, i) > i}
    if not trace or not live.issuperset(outputs):
        raise ValueError("Incomplete activation graph")
    peak = max(trace, key=lambda x: x["total_bytes"])
    return dict(
        peak_activation_bytes=max(x["live_bytes"] for x in trace),
        peak_with_workspace_bytes=peak["total_bytes"],
        peak_op=peak["index"],
        unknown_workspace_ops=sorted({op.kind for op in ops} - workspace.keys()),
        tensor_bytes=sizes,
        trace=trace,
    )


def _lite(path: Path):
    model = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    widths = {tflite.TensorType.INT8: 1, tflite.TensorType.INT32: 4, tflite.TensorType.FLOAT32: 4}
    names = {
        code: name for name, code in vars(tflite.BuiltinOperator).items() if isinstance(code, int)
    }
    sizes, types = {}, {}
    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        if model.Buffers(t.Buffer()).DataLength():
            continue
        width = widths[t.Type()]
        sizes[str(i)] = math.prod(map(int, t.ShapeAsNumpy())) * width
        types[str(i)] = {
            tflite.TensorType.INT8: "INT8",
            tflite.TensorType.INT32: "INT32",
            tflite.TensorType.FLOAT32: "FLOAT",
        }[t.Type()]

    def dynamic(indices):
        return tuple(str(j) for j in indices if str(j) in sizes)

    ops = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        ops.append(Op(names[code], dynamic(op.InputsAsNumpy()), dynamic(op.OutputsAsNumpy())))
    return (
        ops,
        sizes,
        set(dynamic(graph.InputsAsNumpy())),
        set(dynamic(graph.OutputsAsNumpy())),
        types,
    )


def _onnx(path: Path):
    graph = onnx.shape_inference.infer_shapes(onnx.load(path), strict_mode=True).graph
    constants = {v.name for v in graph.initializer}
    ops = []
    for node in graph.node:
        if node.op_type == "Constant" or (
            node.op_type == "Identity" and node.input[0] in constants
        ):
            constants.update(node.output)
            continue
        # Include materialized Q/DQ intermediates, even for weight transforms.
        ops.append(
            Op(
                node.op_type,
                tuple(n for n in node.input if n and n not in constants),
                tuple(n for n in node.output if n),
            )
        )
    sizes, types = {}, {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        if value.name in constants:
            continue
        tensor = value.type.tensor_type
        dims = [d.dim_value for d in tensor.shape.dim]
        if not tensor.HasField("shape") or any(d <= 0 for d in dims):
            raise ValueError(f"Unresolved deployment shape for {value.name}")
        sizes[value.name] = (
            math.prod(dims) * onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type).itemsize
        )
        types[value.name] = onnx.TensorProto.DataType.Name(tensor.elem_type)
    return (
        ops,
        sizes,
        {v.name for v in graph.input} - constants,
        {v.name for v in graph.output},
        types,
    )


def deployment_memory(path: Path, workspace: dict[str, int] | None = None) -> dict:
    """Estimate live intermediate bytes including padding, Q/DQ and configured scratch."""
    ops, sizes, inputs, outputs, types = (_lite if path.suffix == ".tflite" else _onnx)(path)
    return {**live_memory(ops, sizes, inputs, outputs, workspace), "tensor_dtypes": types}
