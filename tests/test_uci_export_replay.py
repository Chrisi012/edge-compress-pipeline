"""Opt-in validation replay of the immutable 948db76 UCI-HAR checkpoints."""

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch

from data.imu_dataset import ChannelStandardizer, IMUWindowDataset, subject_wise_split
from deployment.inference import ort_session
from stages.export.quality import paired_quality, validation_probes
from utils.artifacts import _digest, file_sha256, safe_load_checkpoint_payload, split_digest
from utils.config import load_config

pytestmark = pytest.mark.skipif(
    os.environ.get("EDGE_UCI_HAR_REPLAY") != "1", reason="requires local paired-v2 artifacts"
)
ROOT = Path("artifacts/uci_har_paired_v2")
PLAN = "3f3f1adcb0df9e75a3b3deebb7e853650410ddadee02c2058e559f2df787a450"
stage = importlib.import_module("stages.4_export_edge")


@pytest.fixture(scope="module")
def validation():
    plan = json.loads((ROOT / "analysis_plan.json").read_bytes())
    assert _digest(plan) == PLAN
    identity = json.loads((ROOT / "study_identity.json").read_bytes())["payload"]
    assert identity.pop("analysis_plan_sha256") == PLAN
    assert _digest(identity) == plan["study_inputs_sha256"]
    run = identity["run"]
    # The standard loader opens both official partitions. Only parse validation rows here.
    src = Path("data/raw/UCI HAR Dataset/train")
    subjects = np.loadtxt(src / "subject_train.txt", dtype=np.int64)
    sizes = dict(train=5600, val=1050, calibration=700)
    ids = subject_wise_split(subjects, sizes, seed=run["split_seed"], split_names=tuple(sizes))[
        "val"
    ]
    assert _digest(ids.tolist()) == plan["ordered_indices_sha256"]["val"]
    wanted = set(ids.tolist())

    def read_rows(path, dtype):
        with path.open("rb") as stream:
            rows = {i: row for i, row in enumerate(stream) if i in wanted}
        return np.loadtxt((rows[i] for i in ids), dtype=dtype)

    signals = [
        read_rows(src / "Inertial Signals" / f"body_{sensor}_{axis}_train.txt", np.float32)
        for sensor in ("acc", "gyro")
        for axis in "xyz"
    ]
    dataset = IMUWindowDataset(
        np.stack(signals, axis=1),
        read_rows(src / "y_train.txt", np.int64) - 1,
        ChannelStandardizer.from_dict(run["standardizer"]),
        subjects[ids],
    )
    assert split_digest(dataset) == plan["splits"]["val"]["sha256"]
    cfg = load_config("configs/research/imu_esp32_uci_har_research.yaml")
    assert cfg["stages"]["export_edge"]["parity"] == plan["stages"]["export_edge"]["parity"]
    gates = stage.resolve_parity_thresholds(cfg)
    bundle = SimpleNamespace(datasets={"val": dataset}, class_names=run["class_names"])
    x, y, _ = validation_probes(bundle, gates.eval_samples)
    assert len(x) == 1095
    previous = torch.backends.quantized.engine
    try:
        yield x, y, gates
    finally:
        torch.backends.quantized.engine = previous


@pytest.mark.parametrize(
    "seed,digest",
    [
        (123, "6028c8b128c0a2750fa55aad79fe44e87801d762a86a0c059e869908e317f72e"),
        (789, "797dc63f2ee50fa33f2022091e86d4d0a43a474b4cb8496d5ac2f9b50e5a1778"),
        (42, "c2569ff1e829c923d1e2708bc4c3fa2d4304c4a7c752100fa842f80d1aa958e3"),
        (999, "656eeddff6466250a4b3fb37cce0e9adbc06f3d463387e25a567cf3cd0f95883"),
        (456, "337aa0eb6859db4b713df2e89eeebf5d7046ef5a44142d0ca975b8a19132c694"),
    ],
)
@torch.no_grad()
def test_validation_replay(seed, digest, validation, tmp_path):
    from ai_edge_litert.interpreter import Interpreter

    x, y, gates = validation
    arm = "04_ptq_minmax" if seed == 789 else "06_qat_int8"
    source = ROOT / "ablation_runs" / f"seed_{seed}" / arm
    checkpoint = source / "quantized_qat.pth"
    assert file_sha256(checkpoint) == digest
    ckpt = safe_load_checkpoint_payload(checkpoint)
    model = stage.load_quantized_model_from_checkpoint(ckpt).eval()
    assert torch.backends.quantized.engine == "qnnpack"
    params = stage.extract_quant_params(model)
    arch = ckpt["arch_config"]
    folded = stage.extract_folded_fp32_state_dict(model)

    def infer(module):
        return torch.cat([module(sample) for sample in x.split(1)]).numpy()

    eager = infer(model)
    wrapper = infer(stage.FoldedQDQIMUNet(arch, folded, params).eval())
    dest = tmp_path / "model.onnx"
    report = stage.export_onnx_qdq(
        arch,
        folded,
        params,
        dest,
        eager_logits=eager,
        eval_inputs=x,
        eval_labels=y,
        seed=seed,
        thresholds=gates,
    )
    session = ort_session(str(dest))
    graph = np.concatenate([session.run(None, {"imu_window": row[None]})[0] for row in x.numpy()])
    step = params["classifier"]["output_scale"]
    for leg, ref, out in (
        ("eager_to_graph", eager, graph),
        ("eager_to_wrapper", eager, wrapper),
        ("wrapper_to_graph", wrapper, graph),
    ):
        actual = paired_quality(ref, out, y, step=step)
        assert all(report["comparisons"][leg][k] == v for k, v in actual.items())
    # Check serialized Conv biases directly against the checkpoint, independently of the wrapper.
    proto = onnx.load(dest)
    arrays = {a.name: onnx.numpy_helper.to_array(a) for a in proto.graph.initializer}
    scale = params["input_scale"]
    for node, block in zip(
        (z for z in proto.graph.node if z.op_type == "Conv"), model.blocks, strict=True
    ):
        conv = block.conv
        unit = scale * conv.weight().q_scale()
        expected = np.rint(conv.bias().numpy().astype(np.float64) / unit) * unit
        np.testing.assert_array_equal(arrays[node.input[2]], expected.astype(np.float32))
        scale = conv.scale
    blob = stage.build_tflite_v3_int8_flatbuffer(
        int8_model=model, arch_config=arch, quant_params=params
    )
    if seed == 456:
        assert blob == (source / "model_int8.tflite").read_bytes()
    lite = stage.verify_tflite_int8_parity(
        blob, model, eval_inputs=x, eval_labels=y, thresholds=gates
    )
    interpreter = Interpreter(model_content=blob)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    # Use eager input codes directly, translated from unsigned to signed storage.
    codes = model.quant(x).int_repr().transpose(1, 2).numpy().astype(np.int16) - 128
    logits = []
    for row in codes:
        interpreter.set_tensor(inp["index"], np.ascontiguousarray(row[None, None], dtype=np.int8))
        interpreter.invoke()
        logits.append(interpreter.get_tensor(out["index"]))
    scale, zero = out["quantization"]
    assert (scale, zero + 128) == (step, params["classifier"]["output_zero_point"])
    observed = (np.concatenate(logits).astype(np.float32) - zero) * scale
    assert lite["validation_quality"] == paired_quality(eager, observed, y, step=scale)
