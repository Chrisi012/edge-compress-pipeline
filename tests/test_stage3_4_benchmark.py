"""Unit and end-to-end integration tests for Stage 3, Stage 4, and benchmarking."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from data import build_imu_dataloaders
from models import IMUNet
from run_pipeline import run_pipeline
from utils import StageArtifactManager, load_config

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")
stage2 = importlib.import_module("stages.2_retrain")
stage3 = importlib.import_module("stages.3_quantize_qat")
stage4 = importlib.import_module("stages.4_export_edge")
benchmark = importlib.import_module("eval.benchmark")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fast_e2e_cfg(tmp_path: Path, exp_name: str = "e2e_test") -> dict[str, Any]:
    """Create a fast end-to-end config for testing Stages 0-4 and benchmarking."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["experiment"]["name"] = exp_name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {
        "train": 300,
        "val": 100,
        "calibration": 64,
        "test": 150,
    }
    cfg["stages"]["train_base"]["epochs"] = 8
    cfg["stages"]["retrain"]["epochs"] = 6
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 4
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 2
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 3
    cfg["benchmark"]["warmup_runs"] = 5
    cfg["benchmark"]["timed_runs"] = 20
    return cfg


def test_ptq_observers_prevent_spike_scale_inflation() -> None:
    """Histogram and Percentile observers must yield smaller scale S than MinMax under spikes."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "imu_esp32.yaml"))
    cfg["dataset"]["splits"] = {
        "train": 200,
        "val": 60,
        "calibration": 128,
        "test": 60,
    }
    cfg["dataset"]["noise"]["spike_prob"] = 0.50
    cfg["dataset"]["noise"]["spike_amplitude_accel"] = 8.0
    cfg["dataset"]["noise"]["spike_amplitude_gyro"] = 250.0
    bundle = build_imu_dataloaders(cfg)

    torch.manual_seed(42)
    fp32_model = IMUNet(conv_channels=(16, 32, 48))

    q_minmax = stage3.calibrate_ptq(
        fp32_model, bundle.calibration_loader, observer_type="minmax", calibration_batches=4
    )
    q_hist = stage3.calibrate_ptq(
        fp32_model, bundle.calibration_loader, observer_type="histogram", calibration_batches=4
    )
    q_pct = stage3.calibrate_ptq(
        fp32_model, bundle.calibration_loader, observer_type="percentile", calibration_batches=4
    )

    s_minmax = float(q_minmax.quant.scale.item())
    s_hist = float(q_hist.quant.scale.item())
    s_pct = float(q_pct.quant.scale.item())

    assert s_hist < s_minmax
    assert s_pct < s_minmax


def test_quantization_backend_fallback_warns_on_unsupported_host(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unsupported requested backend (e.g., fbgemm on ARM64) must warn and fall back."""
    with caplog.at_level("WARNING", logger="edge_compress.stage3_quantize_qat"):
        chosen_arm = stage3.resolve_quantization_backend(
            "fbgemm", supported_engines=["qnnpack", "none"]
        )
    assert chosen_arm == "qnnpack"
    assert any("fbgemm" in rec.message and "qnnpack" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level("WARNING", logger="edge_compress.stage3_quantize_qat"):
        chosen_x86 = stage3.resolve_quantization_backend(
            "fbgemm", supported_engines=["x86", "none"]
        )
    assert chosen_x86 == "x86"
    assert any("x86" in rec.message for rec in caplog.records)

    with pytest.raises(RuntimeError, match="No usable PyTorch quantized backend"):
        stage3.resolve_quantization_backend("fbgemm", supported_engines=["none"])


def test_stage3_qat_reload_parity_and_stage4_edge_export(tmp_path: Path) -> None:
    """Verify Stage 3 QAT/reload parity and Stage 4 ONNX/TFLite/C-array exports."""
    cfg = _fast_e2e_cfg(tmp_path, exp_name="stage3_4_unit")
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    bundle = build_imu_dataloaders(cfg)

    stage0.run(cfg, mgr, data_bundle=bundle)
    stage1.run(cfg, mgr, data_bundle=bundle)
    stage2.run(cfg, mgr, data_bundle=bundle)
    q_metrics = stage3.run(cfg, mgr, data_bundle=bundle)

    assert mgr.checkpoint_exists("quantized_qat.pth")
    assert mgr.metrics_exists("quant_metrics.json")
    assert q_metrics["arch_config"]["conv_channels"] == [16, 32, 48]
    assert q_metrics["ptq_comparison"]["scale_inflation_ratio"] > 1.0
    assert q_metrics["test_accuracy"] >= 0.75

    # Exact reload parity for INT8 quantized checkpoint
    ckpt = mgr.load_checkpoint("quantized_qat.pth")
    int8_reloaded = stage3.load_quantized_imunet_from_checkpoint(ckpt)
    x_probe = torch.randn(2, 6, 128)
    with torch.no_grad():
        out_a = int8_reloaded(x_probe)
        out_b = stage3.load_quantized_imunet_from_checkpoint(ckpt)(x_probe)
    assert out_a.shape == (2, 5)
    assert torch.allclose(out_a, out_b, atol=0.0)

    # Stage 3 disabled skips recomputation
    cfg_skip3 = copy.deepcopy(cfg)
    cfg_skip3["stages"]["quantize_qat"]["enabled"] = False
    mtime_q = mgr.checkpoint_path("quantized_qat.pth").stat().st_mtime_ns
    resumed_q = stage3.run(cfg_skip3, mgr, data_bundle=bundle)
    assert mgr.checkpoint_path("quantized_qat.pth").stat().st_mtime_ns == mtime_q
    assert resumed_q["test_accuracy"] == q_metrics["test_accuracy"]

    # Stage 4 export verification
    exp_metrics = stage4.run(cfg, mgr)
    onnx_path = mgr.experiment_dir / "model.onnx"
    tflite_path = mgr.experiment_dir / "model_int8.tflite"
    header_path = mgr.experiment_dir / "model_data.h"
    source_path = mgr.experiment_dir / "model_data.cc"

    assert onnx_path.is_file()
    assert tflite_path.is_file()
    assert header_path.is_file()
    assert source_path.is_file()
    assert mgr.metrics_exists("export_metrics.json")

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = {node.op_type for node in onnx_model.graph.node}
    assert "BatchNormalization" not in op_types
    assert "QuantizeLinear" in op_types
    assert "DequantizeLinear" in op_types
    assert exp_metrics["onnx"]["ort_max_abs_diff"] < 1e-4

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"imu_window": x_probe[:1].numpy()})[0]
    assert ort_logits.shape == (1, 5)

    tflite_bytes = tflite_path.read_bytes()
    assert len(tflite_bytes) > 4096
    assert tflite_bytes[4:8] == b"TFL3"

    fb_info = stage4.verify_tflite_flatbuffer_structure(tflite_bytes)
    assert fb_info["version"] == 3
    assert fb_info["operator_count"] == 6
    assert all(sh > 0 and sw > 0 for sh, sw in fb_info["conv_strides"])
    assert all(fh > 0 and fw > 0 for fh, fw in fb_info["pool_filters"])

    # Verify with real Google LiteRT / TFLite interpreter when installed
    litert_mod = importlib.util.find_spec("ai_edge_litert")
    if litert_mod is not None:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]

        interp = Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        assert list(in_det["shape"]) == [1, 1, 128, 6]
        assert in_det["dtype"] == np.int8
        assert list(out_det["shape"]) == [1, 5]
        assert out_det["dtype"] == np.int8

        in_s, in_zp = in_det["quantization"]
        out_s, out_zp = out_det["quantization"]
        agree = 0
        checked = 0
        for x_b, _ in bundle.test_loader:
            with torch.no_grad():
                pt_logits = int8_reloaded(x_b).numpy()
            for i in range(x_b.shape[0]):
                xi = x_b[i : i + 1].numpy()
                xq = (
                    np.clip(np.round(xi / in_s) + in_zp, -128, 127)
                    .astype(np.int8)[:, None, :, :]
                    .transpose(0, 1, 3, 2)
                )
                interp.set_tensor(in_det["index"], np.ascontiguousarray(xq))
                interp.invoke()
                yq = interp.get_tensor(out_det["index"]).astype(np.float32)
                tfl_logits = (yq - out_zp) * out_s
                agree += int(int(np.argmax(pt_logits[i])) == int(np.argmax(tfl_logits[0])))
                checked += 1
        assert checked == len(bundle.datasets["test"])
        assert (agree / checked) >= 0.95

    header_txt = header_path.read_text(encoding="utf-8")
    source_txt = source_path.read_text(encoding="utf-8")
    assert f"#define MODEL_DATA_SIZE_BYTES {len(tflite_bytes)}U" in header_txt
    assert "extern const unsigned char model_data[];" in header_txt
    assert "extern const unsigned int model_data_len;" in header_txt
    assert "alignas(MODEL_DATA_ALIGNMENT) const unsigned char model_data[]" in source_txt
    assert "const unsigned int model_data_len = MODEL_DATA_SIZE_BYTES;" in source_txt
    assert "static_assert(sizeof(model_data) == MODEL_DATA_SIZE_BYTES" in source_txt
    hex_bytes = re.findall(r"0x[0-9a-f]{2}", source_txt)
    assert len(hex_bytes) == len(tflite_bytes)

    gxx = shutil.which("g++")
    if gxx is not None:
        obj_path = tmp_path / "model_data.o"
        res = subprocess.run(
            [gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-c", str(source_path), "-o", str(obj_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"g++ compilation failed: {res.stderr}"
        assert obj_path.is_file() and obj_path.stat().st_size > 0


def test_end_to_end_pipeline_and_disabled_stage_resume(tmp_path: Path) -> None:
    """Full run_pipeline(cfg) must complete Stages 0-4, benchmark, and skip cleanly."""
    cfg = _fast_e2e_cfg(tmp_path, exp_name="e2e_full")
    summary = run_pipeline(cfg, dry_run=False)

    for stage_key in ("train_base", "prune", "retrain", "quantize_qat", "export_edge"):
        assert summary["stages"][stage_key]["status"] == "completed"
    assert summary["benchmark"]["status"] == "completed"

    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    report = mgr.load_metrics("benchmark_report.json")
    md_text = (mgr.experiment_dir / "benchmark_table.md").read_text(encoding="utf-8")

    rows = report["stages"]
    assert [r["stage"] for r in rows] == [
        "FP32 Base",
        "Pruned",
        "Retrained",
        "INT8 Quantized",
    ]
    assert "| FP32 Base" in md_text
    assert "| INT8 Quantized" in md_text

    base_row, pruned_row, retrained_row, int8_row = rows
    assert base_row["params"] == 30_885
    assert pruned_row["params"] == 8_277
    assert retrained_row["params"] == 8_277
    assert int8_row["params"] == 8_277

    assert base_row["macs"] == 709_088
    assert pruned_row["macs"] == 198_896
    assert int8_row["macs"] == 198_896

    assert base_row["peak_sram_kb"] == 16.0
    assert pruned_row["peak_sram_kb"] == 8.0
    assert int8_row["peak_sram_kb"] == 2.0
    assert int8_row["size_source"] == "model_int8.tflite"

    # Resume path: disable all stages and re-run benchmark only
    ckpt_mtimes = {
        name: mgr.checkpoint_path(name).stat().st_mtime_ns
        for name in ("base_fp32.pth", "pruned_model.pth", "retrained_model.pth", "quantized_qat.pth")
    }
    cfg_resume = copy.deepcopy(cfg)
    for stage_key in cfg_resume["stages"]:
        cfg_resume["stages"][stage_key]["enabled"] = False
    resume_summary = run_pipeline(cfg_resume, dry_run=False)

    for stage_key in cfg_resume["stages"]:
        assert resume_summary["stages"][stage_key]["status"] == "skipped"
        assert resume_summary["stages"][stage_key]["resolved_checkpoint"] is not None
    assert resume_summary["benchmark"]["status"] == "completed"

    for name, prev_mtime in ckpt_mtimes.items():
        assert mgr.checkpoint_path(name).stat().st_mtime_ns == prev_mtime
