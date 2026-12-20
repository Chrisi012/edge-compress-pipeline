"""Native profile isolation, graph contracts and optional real ModelOpt CPU replay."""

import copy

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from data import build_dataloaders
from deployment import modelopt_ptq as ptq
from deployment.modelopt_graph import inspect_qdq, separate_conv_bias
from deployment.modelopt_inspection import diagnose
from deployment.modelopt_layout import LAYOUT, export_layout, projection_layout
from models import build_model
from stages.export.integrity import expected_export_filenames, resolve_parity_thresholds
from stages.export.quality import ExportQualityError
from utils.artifacts import StageArtifactManager, file_sha256
from utils.config import load_config, validate_config


@pytest.fixture
def parent(tmp_path):
    cfg = load_config("configs/ci/gpu_sbc_ci.yaml")
    data = build_dataloaders(cfg)
    torch.manual_seed(42)
    model = build_model(cfg).eval()
    # Deterministic untrained fixture with a stable class margin.
    with torch.no_grad():
        model.classifier.bias[0] += 1
    mgr = StageArtifactManager("source", tmp_path)
    mgr.bind_run(cfg, data)
    for stage in ("train_base", "prune", "retrain"):
        name = cfg["stages"][stage]["checkpoint_name"]
        path = mgr.save_checkpoint(
            name,
            model.state_dict(),
            model.export_architecture_config(),
            stage,
            seed=42,
            extra={"standardizer": data.standardizer.to_dict()},
        )
        mgr.load_checkpoint(name)

    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("Training or held-out data touched")

    for k in ("train", "test"):
        data.datasets[k] = data.loaders[k] = Forbidden()
    return cfg, path, file_sha256(path), data


def test_opt_in_only(tmp_path):
    for name in ("imu_esp32", "gpu_sbc"):
        cfg = load_config(f"configs/{name}.yaml")
        validate_config(cfg)
        files = expected_export_filenames(cfg)
        assert ptq.GRAPH not in files
        if name == "imu_esp32":
            assert "model_int8.tflite" in files
            with pytest.raises(ValueError, match="gpu_sbc"):
                ptq.run(cfg, None, None, tmp_path / "bad", device="cpu")
        else:
            assert "model_int8_qdq.onnx" in files
        cfg["stages"]["quantize_qat"]["backend"] = ptq.PROFILE
        with pytest.raises(ValueError, match="backend"):
            validate_config(cfg)


@pytest.mark.parametrize("change", ["digest", "calibration", "val", "order", "kd"])
def test_stale_inputs_fail_before_modelopt(parent, tmp_path, change):
    cfg, path, digest, bundle = parent
    if change == "digest":
        digest = "0" * 64
    elif change == "kd":
        cfg["stages"]["retrain"]["distillation"]["alpha"] = 0.3
    elif change == "order":
        bundle.datasets["val"].source_indices = np.arange(len(bundle.datasets["val"]))[::-1]
    else:
        bundle.datasets[change].x[0] += 1
    with pytest.raises(ValueError, match="digest|provenance"):
        ptq.run(cfg, path, digest, tmp_path / "out", device="cpu", bundle=bundle)


def test_separate_native_serialization_and_fp32_task_gates():
    gates = resolve_parity_thresholds(load_config("configs/research/gpu_sbc_eurosat_research.yaml"))
    x = np.tile([1.0, 0.0], (102, 1))
    y = np.zeros(100, dtype=int)
    wrong = x.copy()
    wrong[:3] = [0.0, 1.0]
    with pytest.raises(ExportQualityError) as e:
        ptq._compare(x, wrong, wrong, y, gates)
    assert "fp32_to_native" in str(e.value) and "native_to_graph" not in str(e.value)
    with pytest.raises(ExportQualityError, match="native_to_graph"):
        ptq._compare(x, x, wrong, y, gates)
    wrong[-1] = np.inf
    with pytest.raises(ValueError, match="edge"):
        ptq._compare(x, x, wrong, y, gates)


def test_native_float_agreement_is_checked_per_seed_without_rounding():
    gates = resolve_parity_thresholds(load_config("configs/research/gpu_sbc_eurosat_research.yaml"))
    ref = np.tile([1.0, 0.0], (2702, 1))
    y = np.zeros(2700, dtype=int)
    graph = ref.copy()
    graph[:2] = [0.0, 1.0]
    ptq._compare(ref, ref, graph, y, gates)
    graph[2] = [0.0, 1.0]
    with pytest.raises(ExportQualityError, match="native_to_graph") as err:
        ptq._compare(ref, ref, graph, y, gates)
    comparisons = err.value.diagnostics["comparisons"][ptq.GRAPH]
    assert comparisons["native_to_graph"]["disagreements"] == 3
    assert comparisons["fp32_to_native"]["disagreements"] == 0


def test_interrupted_serialization_never_publishes(parent, tmp_path, monkeypatch):
    cfg, path, digest, bundle = parent

    def abort(model, sample, out, arch):
        out.write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(ptq, "_calibrate", lambda m, *args: (m, "recipe"))
    monkeypatch.setattr(ptq, "_export_cpu", abort)
    with pytest.raises(RuntimeError, match="interrupted"):
        ptq.run(cfg, path, digest, tmp_path / "out", device="cpu", bundle=bundle)
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob(".tmp_export_*"))
    assert file_sha256(path) == digest


def test_modelopt_cpu_export_and_bias_rewrite(parent, tmp_path):
    pytest.importorskip("modelopt")
    cfg, path, digest, bundle = parent
    out = tmp_path / "out"
    manifest = ptq.run(cfg, path, digest, out, device="cpu", bundle=bundle)
    assert not (out / LAYOUT).exists()
    evidence = ptq.verify_inventory(out, manifest)
    assert not evidence["deployment_qualified"] and evidence["checkpoint_sha256"] == digest
    assert evidence["seed"] == 42 and evidence["export_device"] == "cpu"
    assert evidence["scales"]["blocks.0.conv.input"] == float(
        bundle.datasets["calibration"].x.abs().max() / 127
    )
    assert len(evidence["scales"]["classifier.weight"]) == 10
    assert "output_step" not in evidence["comparisons"]["native_to_graph"]
    graph = onnx.load(out / ptq.GRAPH)
    for field in ("zero", "axis", "scale"):
        bad = copy.deepcopy(graph)
        q = next(b for b in bad.graph.node if b.op_type == "QuantizeLinear" and "weight" in b.name)
        if field == "axis":
            q.attribute[0].i = 1
        else:
            const = next(
                b for b in bad.graph.node if b.output[0] == q.input[2 if field == "zero" else 1]
            )
            t = const.attribute[0].t
            a = onnx.numpy_helper.to_array(t).copy()
            a[0] = 1 if field == "zero" else np.nan
            t.CopyFrom(onnx.numpy_helper.from_array(a))
        with pytest.raises(ValueError):
            inspect_qdq(bad, evidence["arch_config"])

    assert evidence["conv_bias"] == "fp32_add_before_activation"
    assert evidence["floating_output_contract"] == "pending"
    assert evidence["comparisons"]["native_to_graph"]["disagreements"] == 0
    assert all(len(node.input) == 2 for node in graph.graph.node if node.op_type == "Conv")
    checkpoint = ptq.safe_load_checkpoint_payload(path)
    original = ptq.load_model_from_checkpoint(checkpoint).eval().fuse_model()
    tensors = {t.name: onnx.numpy_helper.to_array(t) for t in graph.graph.initializer}
    for i, block in enumerate(original.blocks):
        key = f"blocks.{i}.conv"
        raw = block.conv.bias.detach().numpy()
        np.testing.assert_array_equal(tensors[key + ".bias"], raw.reshape(1, -1, 1, 1))
        sx = evidence["scales"][key + ".input"]
        grid = sx * np.array(evidence["scales"][key + ".weight"])
        projected = (np.rint(raw / grid) * grid).astype(np.float32)
        assert evidence["int32_bias_projection_max_abs_by_layer"][key] == float(
            abs(raw - projected).max()
        )
    for bad in ("twice", "bypass", "nan"):
        altered = copy.deepcopy(graph)
        conv = next(node for node in altered.graph.node if node.op_type == "Conv")
        add = next(node for node in altered.graph.node if node.op_type == "Add")
        if bad == "twice":
            conv.input.append(add.input[1])
        elif bad == "bypass":
            activation = next(node for node in altered.graph.node if add.output[0] in node.input)
            activation.input[0] = conv.output[0]
        else:
            t = next(v for v in altered.graph.initializer if v.name == add.input[1])
            t.CopyFrom(onnx.numpy_helper.from_array(np.full(t.dims, np.nan, np.float32), t.name))
        with pytest.raises(ValueError):
            inspect_qdq(altered, evidence["arch_config"])
    with pytest.raises(FileExistsError):
        ptq.run(cfg, path, digest, out, device="cpu", bundle=bundle)
    with pytest.raises(ValueError, match="digest"):
        ptq.verify_inventory(out, "0" * 64)
    (out / ptq.GRAPH).write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory"):
        ptq.verify_inventory(out, manifest)


def test_optional_projection_preserves_parameters_and_rejects_drift(parent, tmp_path):
    pytest.importorskip("modelopt")
    cfg, path, digest, bundle = parent
    out = tmp_path / "projection"
    pin = ptq.run(cfg, path, digest, out, device="cpu", bundle=bundle, tensorrt_layout=True)
    evidence = ptq.verify_inventory(out, pin)
    layout = evidence["tensorrt_layout"]
    assert not layout["deployment_qualified"]
    assert layout["exact_ort_probes"] == len(evidence["validation_indices"]) + 2
    assert layout["expected_ops"]["/classifier/Conv/BiasAdd"] == "Add"
    original = onnx.load(out / ptq.GRAPH)
    result = onnx.load(out / LAYOUT)
    assert [n.op_type for n in result.graph.node[-3:]] == ["Conv", "Add", "Flatten"]
    assert sum(n.op_type == "GlobalAveragePool" for n in result.graph.node) == 1
    before = {t.name: onnx.numpy_helper.to_array(t) for t in original.graph.initializer}
    for t in result.graph.initializer:
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(t).ravel(), before[t.name].ravel())
    arch = evidence["arch_config"]
    for field in ("alpha", "beta"):
        bad = copy.deepcopy(original)
        next(a for a in bad.graph.node[-1].attribute if a.name == field).f = 0.5
        with pytest.raises(ValueError, match="arithmetic"):
            projection_layout(bad, arch)
    probes = bundle.datasets["val"].x[:3].numpy()
    with pytest.raises(ValueError, match="pinned"):
        diagnose(out, "0" * 64, probes)
    with pytest.raises(ValueError, match="input mismatch"):
        diagnose(out, pin, np.zeros_like(bundle.datasets["val"].x.numpy()))
    scratch = tmp_path / ptq.GRAPH
    onnx.save(original, scratch)
    with pytest.raises(ValueError, match="changed ORT"):
        export_layout(scratch, arch, probes, np.full((3, arch["num_classes"]), np.nan))
    (out / LAYOUT).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="inventory"):
        ptq.verify_inventory(out, pin)


def test_basic_preserves_fractional_bias_and_winner():
    # Channel grids are 1/8 and 1/16. Projecting 0.06 and 0.04 reverses the winner.
    h = onnx.helper
    bias = np.array([0.06, 0.04], np.float32)
    values = {
        "sx": np.array(0.5, np.float32),
        "zx": np.array(0, np.int8),
        "sw": np.array([0.25, 0.125], np.float32),
        "zw": np.zeros(2, np.int8),
        "w": np.array([0.25, 0.125], np.float32).reshape(2, 1, 1, 1),
        "bias": bias,
        "sy": np.array(1 / 128, np.float32),
    }
    nodes = []
    for key, axis in [("x", {}), ("w", {"axis": 0})]:
        grid = ["s" + key, "z" + key]
        nodes.extend(
            [
                h.make_node("QuantizeLinear", [key, *grid], [key + "q"], **axis),
                h.make_node("DequantizeLinear", [key + "q", *grid], [key + "dq"], **axis),
            ]
        )
    nodes.extend(
        [
            h.make_node("Conv", ["xdq", "wdq", "bias"], ["conv"], name="conv"),
            h.make_node("Relu", ["conv"], ["act"]),
            h.make_node("QuantizeLinear", ["act", "sy", "zx"], ["yq"]),
            h.make_node("DequantizeLinear", ["yq", "sy", "zx"], ["result"]),
        ]
    )
    graph = h.make_graph(
        nodes,
        "per_channel",
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 1, 1, 1])],
        [h.make_tensor_value_info("result", onnx.TensorProto.FLOAT, [1, 2, 1, 1])],
        [onnx.numpy_helper.from_array(v, k) for k, v in values.items()],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)

    def predict():
        session = ptq.ort_session(model.SerializeToString())
        assert (
            session.get_session_options().graph_optimization_level
            == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )
        return session.run(None, {"x": np.zeros((1, 1, 1, 1), np.float32)})[0].ravel()

    original = predict()
    np.testing.assert_array_equal(original, [0.0, 0.0625])
    separate_conv_bias(model)
    onnx.checker.check_model(model)
    np.testing.assert_array_equal(predict(), np.rint(bias * 128) / 128)
