"""Native profile isolation, graph contracts and optional real ModelOpt CPU replay."""

import copy

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from data import build_dataloaders
from deployment import modelopt_ptq as ptq
from deployment.modelopt_graph import inspect_qdq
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

    check_bias_rewrite(graph, bundle.datasets["val"].x.numpy(), tmp_path)
    with pytest.raises(FileExistsError):
        ptq.run(cfg, path, digest, out, device="cpu", bundle=bundle)
    with pytest.raises(ValueError, match="digest"):
        ptq.verify_inventory(out, "0" * 64)
    (out / ptq.GRAPH).write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory"):
        ptq.verify_inventory(out, manifest)


def check_bias_rewrite(graph, images, tmp_path):
    # Diagnostic only. Independently reconstruct the bias change made by ORT BASIC.
    def session(model, level):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = level
        if level == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC:
            options.optimized_model_filepath = str(tmp_path / "basic.onnx")
        return ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )

    basic = session(graph, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
    optimized = onnx.load(tmp_path / "basic.onnx").graph
    params = {i.name: onnx.numpy_helper.to_array(i) for i in optimized.initializer}
    producers = {n.output[0]: n for n in optimized.node}
    convs = {n.name: n for n in optimized.node if n.op_type == "Conv"}
    assert convs
    for node in graph.graph.node:
        if node.op_type != "Conv":
            continue
        dq = producers[convs[node.name].input[2]]
        assert dq.op_type == "DequantizeLinear"
        codes, step = (params[k] for k in dq.input[:2])
        assert codes.dtype == np.int32
        bias = next(i for i in graph.graph.initializer if i.name == node.input[2])
        np.testing.assert_array_equal(codes, np.rint(onnx.numpy_helper.to_array(bias) / step))
        bias.CopyFrom(onnx.numpy_helper.from_array(codes.astype(np.float32) * step, bias.name))
    isolated = session(graph, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    for x in images:
        np.testing.assert_array_equal(
            basic.run(None, {"image": x[None]})[0], isolated.run(None, {"image": x[None]})[0]
        )
