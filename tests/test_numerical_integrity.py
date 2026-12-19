"""Audit reproductions for export acceptance, resource provenance and width guards."""

import copy
import importlib
from pathlib import Path

import pytest
import torch

from data import build_dataloaders
from run_pipeline import run_pipeline
from stages.export import publication
from stages.export.integrity import ParityThresholds, verify_export_artifacts
from stages.export.quality import (
    ExportQualityError,
    enforce_conversion,
    paired_quality,
    validate_probes,
)
from stages.export.tflite_flatbuffer import _bias_codes
from utils.artifacts import StageArtifactManager, _validate_quant_params_dict, file_sha256
from utils.config import load_config


def test_nonfinite_threshold():
    with pytest.raises(ValueError):
        ParityThresholds(onnx_qdq_max_diff_steps=float("inf"))


def test_missing_quant_blocks():
    with pytest.raises(ValueError):
        _validate_quant_params_dict(
            dict(input_scale=1, classifier=dict(output_scale=1, weight_scale=1))
        )


@pytest.fixture()
def vision(tmp_path):
    cfg = load_config("configs/ci/gpu_sbc_ci.yaml")
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["benchmark"]["enabled"] = False
    run_pipeline(cfg)
    manager = StageArtifactManager(cfg["experiment"]["name"], tmp_path)
    return cfg, manager, build_dataloaders(cfg)


def test_metrics_cannot_change_macs(vision):
    cfg, mgr, bundle = vision
    name = cfg["stages"]["export_edge"]["metrics_name"]
    export = mgr.load_metrics(name)
    assert export["hardware"]["resources"]["macs"] == 203072
    bad = copy.deepcopy(export)
    bad["arch_config"]["conv_channels"] = [4, 4, 4]
    mgr.save_metrics(name, bad)
    with pytest.raises(ValueError, match="provenance"):
        verify_export_artifacts(cfg, mgr, bundle)
    # Even re-hashing the edited report cannot substitute for checkpoint geometry.
    inventory = mgr.load_metrics(publication.INVENTORY)
    inventory["files"][name] = file_sha256(mgr.metrics_path(name))
    mgr.save_metrics(publication.INVENTORY, inventory)
    with pytest.raises(ValueError, match="provenance"):
        verify_export_artifacts(cfg, mgr, bundle)


def test_every_graph_has_independent_parity_and_bound_evidence(vision):
    cfg, mgr, bundle = vision
    name = cfg["stages"]["export_edge"]["metrics_name"]
    export = verify_export_artifacts(cfg, mgr, bundle)
    for mode, source in [("qdq", "onnx_int8_qdq"), ("trt_qdq", "onnx_tensorrt_qdq")]:
        original = export[source]
        compact = export["onnx_compact_" + mode]
        assert original["comparisons"] == compact["comparisons"]
        for leg in ("eager_to_graph", "wrapper_to_graph", "eager_to_wrapper"):
            q = compact["comparisons"][leg]
            assert q["samples"] == len(export["validation_indices"])
            assert q["p99_diff_steps"] >= q["p95_diff_steps"]
            assert sum(q["per_class_disagreements"]) == q["disagreements"]
            assert (
                q["accuracy_drop_pp"]
                == q["reference"]["accuracy_pct"] - q["candidate"]["accuracy_pct"]
            )
    for field in (
        "runtime",
        "parity_thresholds",
        "probe_sha256",
        "validation_indices",
        "onnx_compact_trt_qdq",
    ):
        mgr.save_metrics(name, {k: v for k, v in export.items() if k != field})
        with pytest.raises(ValueError, match="provenance"):
            verify_export_artifacts(cfg, mgr, bundle)
    params = export["quant_params"]
    for field, invalid in [
        ("weight_zero_point", 1),
        ("output_scale", float("inf")),
        ("out_channels", 1),
        ("output_zero_point", False),
    ]:
        bad = copy.deepcopy(params)
        bad["blocks"][0][field] = invalid
        with pytest.raises(ValueError):
            _validate_quant_params_dict(bad, export["arch_config"])


@pytest.mark.parametrize("labels", [None, [-1], [2], [1.0], [True], [], [0, 1]])
def test_invalid_labels_cannot_skip_parity(labels):
    with pytest.raises(ValueError):
        validate_probes(torch.ones(1, 1, 1), labels, 2, 1)


def test_overflows_and_missing_evidence():
    with pytest.raises(ValueError):
        _bias_codes([1.0], 1e-12)
    with pytest.raises(ValueError):
        paired_quality([[-1e308, 0]], [[1e308, 0]], [1])
    with pytest.raises(ValueError):
        validate_probes(torch.full((1, 1, 1), float("nan")), [0], 2, 1)
    with pytest.raises(ValueError):
        enforce_conversion({}, ParityThresholds(), "eager_to_graph")
    for key in ("top1_agreement_pct", "mean_diff_steps", "max_diff_steps"):
        metrics = paired_quality([[1, 0]], [[1, 0]], [0], step=1)
        metrics[key] = float("nan")
        with pytest.raises(ValueError):
            enforce_conversion(metrics, ParityThresholds(), "eager_to_graph")


def test_signed_conversion_can_fail_with_perfect_serialization(vision, tmp_path):
    cfg, mgr, bundle = vision
    stage = importlib.import_module("stages.4_export_edge")
    ckpt = mgr.load_checkpoint(cfg["stages"]["quantize_qat"]["checkpoint_name"])
    eager = stage.load_quantized_model_from_checkpoint(ckpt)
    params = stage.extract_quant_params(eager)
    x, y, _ = stage._validation_probes(bundle, 10)
    path = tmp_path / "signed.onnx"
    # Common-mode shift preserves top-1 but must fail conversion in eager units.
    with pytest.raises(ExportQualityError, match="eager_to_wrapper"):
        stage.export_vision_qdq_onnx(
            ckpt["arch_config"],
            stage.extract_folded_fp32_state_dict(eager),
            params,
            path,
            eval_inputs=x,
            eval_labels=y,
            tensorrt=True,
            eager_logits=eager(x).numpy() + 30 * params["classifier"]["output_scale"],
            thresholds=stage.resolve_parity_thresholds(cfg),
        )
    assert not path.exists()


def test_interrupted_promotion_restores_all_files(tmp_path, monkeypatch):
    mgr = StageArtifactManager("rollback", tmp_path)
    root = mgr.experiment_dir
    stage = root / "stage"
    stage.mkdir()
    for name in ("model.onnx", "stale.onnx", "metrics.json", publication.INVENTORY):
        (root / name).write_bytes(b"old")
    original = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    (stage / "model.onnx").write_bytes(b"new")
    (stage / "fresh.onnx").write_bytes(b"new")
    replace = publication.os.replace

    def interrupt(src, dst):
        if Path(src) == stage / publication.INVENTORY:
            raise KeyboardInterrupt
        replace(src, dst)

    monkeypatch.setattr(publication.os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        publication.publish(
            mgr, stage, {"model.onnx", "fresh.onnx"}, {"stale.onnx"}, "metrics.json", {}
        )
    assert {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()} == original
    assert not (root / publication.JOURNAL).exists()


def test_direct_geometry_check_rejects_smaller_metadata(vision):
    from models import build_model, profile_model
    from models.graph_geometry import verify_geometry

    cfg, mgr, bundle = vision
    fake = dict(cfg["model"], conv_channels=[4, 4, 4])
    profile = profile_model(build_model(fake), bundle.input_shape)
    assert profile.total_macs == 39208
    with pytest.raises(ValueError, match="graph geometry"):
        verify_geometry(
            mgr.artifact_path("model_int8_compact_qdq.onnx"), fake, bundle.input_shape, profile
        )


def test_diagnostics_distinguish_saturation_from_endpoint_occupancy():
    from models import IMUNet
    from models.quant_diagnostics import layer_errors

    stage = importlib.import_module("stages.3_quantize_qat")
    model = IMUNet().eval()
    samples = torch.ones(2, 6, 128)
    eager = stage.calibrate_ptq(model, [(samples, None)], "minmax")
    # Both windows quantize to endpoints. Only one exceeds the calibrated grid.
    data = torch.stack([samples[0] * 0, samples[1] * 10])
    stats = layer_errors(model, eager, [(data, None)])["input"]
    assert stats["saturation_rate"] == 0.5
    assert stats["endpoint_rate"] == 1
    with pytest.raises(ValueError, match="Non-finite"):
        stage.calibrate_ptq(model, [(data * torch.nan, None)], "minmax")


def test_eager_proxy_never_on_pareto_front():
    from tests.test_hardware import candidate
    from utils.hardware import rank_candidates

    point = candidate()
    point["validation"]["runtime"] = "eager_int8_proxy"
    cfg = load_config("configs/ci/imu_esp32_ci.yaml")
    assert rank_candidates([point], cfg, {})["selected_id"] is None
    assert point["rank"] is None
    assert not point["compliance"]["feasible"]
