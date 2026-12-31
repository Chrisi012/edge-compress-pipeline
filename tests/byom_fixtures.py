"""Create independent schema-built BYOM projects for the two C3 cross-builds."""

import argparse
from pathlib import Path

import numpy as np
import tflite

from deployment.generate_tflite_firmware import generate
from tests.test_inspect_tflite import fixture


def example(root, cnn):
    # Reuse the independent inspector graphs, with nonsaturating test parameters.
    data = bytearray(fixture(cnn=cnn))
    fb = tflite.Model.GetRootAs(data, 0)
    fb.Buffers(1).DataAsNumpy().view(np.int8)[:] = [2, -4] if cnn else [1, -2, 1, -2, 1, 0]
    fb.Buffers(2).DataAsNumpy()[:] = 0
    if not cnn:
        fb.Buffers(3).DataAsNumpy()[:] = [2, 1]
        fb.Buffers(4).DataAsNumpy()[:] = 0
    data_path = root / "external.tflite"
    data_path.write_bytes(data)
    vector_path = root / "vectors.npy"
    vectors = np.array([[-128, 0, 64, 127], [3, -9, 15, 21], [0, 0, 0, 0]], dtype=np.int8)
    np.save(vector_path, vectors.reshape(3, 2, 2, 1) if cnn else vectors[:, :3])
    return data_path, vector_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qualification", action="store_true")
    args = parser.parse_args()
    for kind in ("mlp", "cnn"):
        directory = args.output / kind
        directory.mkdir(parents=True)
        model, vectors = example(directory, kind == "cnn")
        pin = generate(model, vectors, directory / "project", qualification=args.qualification)
        (directory / "manifest.sha256").write_text(pin + "\n")
        print(kind, pin)
