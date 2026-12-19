"""Portable inference example. Run inside a trusted, unpacked deployment bundle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def ort_session(source):
    """Use one CPU execution contract, including unfused Q/DQ on x86."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    if (
        manifest["version"] != 1
        or not {"metadata.json", "labels.json", "samples.npy", "inference.py"} <= files.keys()
    ):
        raise ValueError("Incomplete bundle manifest")
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Integrity mismatch: {name}")
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if not set(meta["models"].values()) <= files.keys():
        raise ValueError("Unverified model")
    if "export_inventory" in meta:
        verified = meta["export_inventory"]["files"]
        if any(verified.get(name) != files[name] for name in meta["models"].values()):
            raise ValueError("Model disagrees with export inventory")
    if "hardware" in meta:
        selected = meta["models"][meta["default"]]
        resources = meta["hardware"]["resources"]
        if selected != resources["filename"] or files[selected] != resources["sha256"]:
            raise ValueError("Selected model does not match the hardware report")
    return meta


def prepare(raw, meta):
    """CHW RGB or CT feature window, after sensor conditioning and before z-scoring."""
    if raw.shape != tuple(meta["input_shape"][1:]) or not np.isfinite(raw).all():
        raise ValueError("Invalid input shape or values")
    x = raw.astype(np.float32)
    if raw.dtype == np.uint8 and meta["target"] == "gpu_sbc":
        x /= 255.0
    stats = meta["standardizer"]
    if stats:
        shape = (-1,) + (1,) * (raw.ndim - 1)
        x = (x - np.asarray(stats["mean"], np.float32).reshape(shape)) / np.asarray(
            stats["std"], np.float32
        ).reshape(shape)
    return x


def predict(root, meta, mode, samples):
    path = root / meta["models"][mode]
    if mode == "tflite":
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(model_path=str(path))
        interpreter.allocate_tensors()
        inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        scale, zero = inp["quantization"]
        out_scale, out_zero = out["quantization"]
        for x in samples:
            codes = np.clip(np.rint(x.T / scale) + zero, -128, 127).astype(np.int8)
            interpreter.set_tensor(inp["index"], np.ascontiguousarray(codes[None, None]))
            interpreter.invoke()
            logits = interpreter.get_tensor(out["index"])[0].astype(np.float32)
            yield (logits - out_zero) * out_scale
    else:
        session = ort_session(str(path))
        dtype = np.float16 if mode == "fp16" else np.float32
        name = session.get_inputs()[0].name
        for x in samples:
            yield session.run(None, {name: x[None].astype(dtype)})[0][0].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode")
    parser.add_argument("--input", type=Path, help="One unstandardized CHW or CT .npy")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    samples = (
        [prepare(np.load(args.input, allow_pickle=False), meta)]
        if args.input
        else np.load(root / "samples.npy", allow_pickle=False)
    )
    for logits in predict(root, meta, args.mode or meta["default"], samples):
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite inference")
        print(json.dumps({"label": labels[int(logits.argmax())], "logits": logits.tolist()}))


if __name__ == "__main__":
    main()
