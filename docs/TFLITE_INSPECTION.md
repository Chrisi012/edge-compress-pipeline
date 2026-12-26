# Inspect an external TFLite model

Run from the repository root in the [Quickstart](../README.md#quickstart) environment. The inspector uses the existing TFLite schema bindings, FlatBuffers and NumPy. It needs no architecture definition, dataset, checkpoint, interpreter or hardware.

```bash
python -m deployment.inspect_tflite external.tflite
python -m deployment.inspect_tflite external.tflite -o inspection.json
```

The first command prints JSON to stdout. The second creates a new file and refuses to overwrite an existing path. Treat reports as potentially sensitive because they include model and tensor descriptions.

| Exit | JSON status | Interpretation |
|---|---|---|
| 0 | `supported` | Inspected fields match the static INT8 profile below. |
| 2 | `unsupported` | Readable graph with features outside the profile. Check `issues` and the operator and tensor indices. |
| 1 | `invalid` | Malformed input, inconsistent graph references or an inspection limit prevented a complete read. |

File errors go to stderr with exit 1. Invalid command syntax exits 2. Neither produces a report.

## Inspection profile

- TFLite v3 (`TFL3`), one subgraph, one input and one output, positive static dimensions and no variable or sparse tensors.
- INT8 activations with per-tensor quantization. Constant INT8 weights may use per-channel scales. Constant INT32 tensors are allowed for bias, padding and reshape parameters.
- The initial operator version list covers `CONV_2D` and `DEPTHWISE_CONV_2D` v3, `FULLY_CONNECTED` v4/5/12, `RESHAPE` v1, `RELU` and `RELU6` v1/2, plus `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `PAD`, `SOFTMAX`, `ADD` and `MUL` v2. Custom operators, unknown codes and other versions are reported outside this profile.
- The CLI accepts regular files up to 64 MiB. The reader bounds table, vector, name and shape traversal. It checks the fields it reads, including indices, producer order for recognized operators, constant byte counts, scale validity and zero-point ranges. It does not validate every optional FlatBuffer field, infer operator output shapes, resolve kernels or execute the graph.

## JSON schema 1.0

`schema_version` identifies this report format. `model_version` identifies the TFLite schema. `model_bytes` and `sha256` refer to the exact input bytes. To verify report integrity, remove `report_sha256` and apply [deployment.evidence.digest](../deployment/evidence.py) to the remaining JSON object. The report excludes paths, timestamps and environment details.

`subgraphs` lists graph inputs, outputs, tensors and operators in file order. Tensor indices are local to a subgraph. Each operator references the model-wide `operator_codes` list and its input and output tensors. A bias index of -1 indicates an omitted optional input. For quantized tensors, inspect `quantization.scales`, `zero_points` and `quantized_dimension`. Buffer lengths describe serialized storage only.

**Hardware feasibility always remains `not_assessed`.** A supported profile supplies no evidence of accuracy, runtime compatibility, memory fit, timing or physical acceptance. No model conversion or training occurs. Existing device qualification and both BLOCKED OSF studies remain unchanged.
