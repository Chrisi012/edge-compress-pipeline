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

from data import build_dataloaders, build_imu_dataloaders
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
    assert q_metrics["val_accuracy"] >= 0.75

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
    assert resumed_q["val_accuracy"] == q_metrics["val_accuracy"]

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
    sensor_header_path = mgr.experiment_dir / "sensor_params.h"
    test_sample_header_path = mgr.experiment_dir / "test_sample.h"
    assert sensor_header_path.is_file()
    assert test_sample_header_path.is_file()
    assert mgr.metrics_exists("export_metrics.json")

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = {node.op_type for node in onnx_model.graph.node}
    assert "BatchNormalization" not in op_types
    assert "QuantizeLinear" in op_types
    assert "DequantizeLinear" in op_types
    assert exp_metrics["onnx"]["ort_max_diff_steps"] <= 1.0001

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"imu_window": x_probe[:1].numpy()})[0]
    assert ort_logits.shape == (1, 5)

    tflite_bytes = tflite_path.read_bytes()
    assert len(tflite_bytes) > 4096
    assert tflite_bytes[4:8] == b"TFL3"

    fb_info = stage4.verify_tflite_flatbuffer_structure(tflite_bytes)
    assert fb_info["version"] == 3
    assert fb_info["operator_count"] == 9
    assert fb_info["temporal_padding"] == [3, 2, 1]
    assert fb_info["peak_adjacent_int8_bytes"] == 2112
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
    sensor_txt = sensor_header_path.read_text(encoding="utf-8")
    sample_txt = test_sample_header_path.read_text(encoding="utf-8")
    assert f"#define MODEL_DATA_SIZE_BYTES {len(tflite_bytes)}U" in header_txt
    assert "extern const unsigned char model_data[];" in header_txt
    assert "extern const unsigned int model_data_len;" in header_txt
    assert "alignas(MODEL_DATA_ALIGNMENT) const unsigned char model_data[]" in source_txt
    assert "const unsigned int model_data_len = MODEL_DATA_SIZE_BYTES;" in source_txt
    assert "static_assert(sizeof(model_data) == MODEL_DATA_SIZE_BYTES" in source_txt
    assert "kHasChannelStandardizer = true;" in sensor_txt
    assert "kChannelMean[kInputChannels]" in sensor_txt
    assert "kTestSampleInputInt8[kWindowLength * kInputChannels]" in sample_txt
    assert "kTestSampleExpectedLogitsInt8[kNumClasses]" in sample_txt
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

        probe_cpp = mgr.experiment_dir / "firmware_probe.cpp"
        probe_cpp.write_text(
            '#include <cassert>\n'
            '#include "model_data.h"\n'
            '#include "sensor_params.h"\n'
            '#include "test_sample.h"\n'
            "int main() {\n"
            "  assert(model_data_len == MODEL_DATA_SIZE_BYTES);\n"
            "  assert(kHasChannelStandardizer);\n"
            "  assert(kClassNames[kTestSampleExpectedClass] != nullptr);\n"
            "  (void)kTestSampleExpectedLogitsFp32[0];\n"
            "  (void)model_data[0];\n"
            "  for (int c = 0; c < kNumClasses; ++c) {\n"
            "    if (kTestSampleExpectedLogitsInt8[c] >\n"
            "        kTestSampleExpectedLogitsInt8[kTestSampleExpectedClass]) return 3;\n"
            "  }\n"
            "  for (int i = 0; i < kWindowLength * kInputChannels; ++i) {\n"
            "    const int8_t q = QuantizeNormalizedToInt8(\n"
            "        kTestSampleWindowFloat[i], kTestSampleInputScale, kTestSampleInputZeroPoint);\n"
            "    const int diff = static_cast<int>(q) - static_cast<int>(kTestSampleInputInt8[i]);\n"
            "    if (diff < -1 || diff > 1) return 2;\n"
            "  }\n"
            "  return (model_data_len == MODEL_DATA_SIZE_BYTES) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        probe_bin = tmp_path / "firmware_probe"
        link_res = subprocess.run(
            [
                gxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(mgr.experiment_dir),
                str(probe_cpp),
                str(source_path),
                "-o",
                str(probe_bin),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert link_res.returncode == 0, f"g++ probe link failed: {link_res.stderr}"
        run_res = subprocess.run([str(probe_bin)], check=False, capture_output=True, text=True)
        assert run_res.returncode == 0, f"firmware_probe execution failed: rc={run_res.returncode}"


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

    litert = report["litert_verification"]
    assert litert["peak_adjacent_int8_bytes"] == 2112
    assert "LiteRT" in md_text
    if importlib.util.find_spec("ai_edge_litert") is not None:
        assert litert["verified"]
        assert litert["num_samples"] == litert["parity"]["samples"] == cfg["dataset"]["splits"]["val"]
        assert litert["pytorch_int8_agreement_pct"] >= 95.0
    else:
        assert not litert["verified"]

    # Resume path: disable all stages and re-run benchmark only
    ckpt_mtimes = {
        name: mgr.checkpoint_path(name).stat().st_mtime_ns
        for name in ("base_fp32.pth", "pruned_model.pth", "retrained_model.pth", "quantized_qat.pth")
    }
    cfg_resume = copy.deepcopy(cfg)
    for stage_key in cfg_resume["stages"]:
        cfg_resume["stages"][stage_key]["enabled"] = False
    cfg_resume["target"]["arena_budget_kb"] = 2.0
    resume_summary = run_pipeline(cfg_resume, dry_run=False)
    assert mgr.load_metrics("benchmark_report.json")["hardware"]["compliance"] == resume_summary["hardware"]
    assert resume_summary["hardware"]["status"] == "infeasible"
    assert resume_summary["hardware"]["checks"]["arena_bytes"]["value"] == 2112

    for stage_key in cfg_resume["stages"]:
        assert resume_summary["stages"][stage_key]["status"] == "skipped"
        assert resume_summary["stages"][stage_key]["resolved_checkpoint"] is not None
    assert resume_summary["benchmark"]["status"] == "completed"

    for name, prev_mtime in ckpt_mtimes.items():
        assert mgr.checkpoint_path(name).stat().st_mtime_ns == prev_mtime

    (mgr.experiment_dir / "model_int8.tflite").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Export provenance mismatch"):
        run_pipeline(cfg_resume)


def test_stage4_firmware_headers_with_and_without_standardizer(tmp_path: Path) -> None:
    """Verify sensor_params.h and test_sample.h with ChannelStandardizer and identity fallback."""
    # Case 1: train-only ChannelStandardizer enabled
    cfg_norm = _fast_e2e_cfg(tmp_path / "with_std", exp_name="fw_with_std")
    cfg_norm["dataset"]["normalize"] = True
    mgr_norm = StageArtifactManager(cfg_norm["experiment"]["name"], artifacts_root=tmp_path / "with_std")
    bundle_norm = build_dataloaders(cfg_norm)
    assert bundle_norm.standardizer is not None

    stage0.run(cfg_norm, mgr_norm, data_bundle=bundle_norm)
    stage1.run(cfg_norm, mgr_norm, data_bundle=bundle_norm)
    stage2.run(cfg_norm, mgr_norm, data_bundle=bundle_norm)
    stage3.run(cfg_norm, mgr_norm, data_bundle=bundle_norm)
    exp_norm = stage4.run(cfg_norm, mgr_norm, data_bundle=bundle_norm)

    sp_norm = exp_norm["sensor_params"]
    ts_norm = exp_norm["test_sample"]
    assert ts_norm["sample_index"] == 0
    assert ts_norm["split"] == "val"
    assert ts_norm["ground_truth_class"] == int(bundle_norm.datasets["val"][0][1])
    assert {"sensor_params.h", "test_sample.h", "model_data.cc", "model_data.h"} <= set(
        exp_norm["artifact_sha256"]
    )
    std_dict = bundle_norm.standardizer.to_dict()
    assert sp_norm["has_channel_standardizer"] is True
    assert np.allclose(sp_norm["mean"], std_dict["mean"], atol=1e-5)
    assert np.allclose(sp_norm["std"], std_dict["std"], atol=1e-5)
    assert (mgr_norm.experiment_dir / "sensor_params.h").is_file()
    assert (mgr_norm.experiment_dir / "test_sample.h").is_file()

    if importlib.util.find_spec("ai_edge_litert") is not None:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]

        assert ts_norm["parity_backend"] == "ai_edge_litert"
        interp = Interpreter(model_path=exp_norm["tflite"]["tflite_path"])
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        sample_txt = (mgr_norm.experiment_dir / "test_sample.h").read_text(encoding="utf-8")
        arr_match = re.search(
            r"kTestSampleInputInt8\[kWindowLength \* kInputChannels\]\s*=\s*\{(.*?)\};",
            sample_txt,
            re.DOTALL,
        )
        assert arr_match is not None
        vals = np.asarray([int(x.strip()) for x in arr_match.group(1).split(",")], dtype=np.int8)
        interp.set_tensor(in_det["index"], vals.reshape(1, 1, 128, 6))
        interp.invoke()
        out_logits = interp.get_tensor(out_det["index"]).astype(np.int8).reshape(-1).tolist()
        assert out_logits == ts_norm["expected_logits_int8"]
        assert int(np.argmax(out_logits)) == ts_norm["expected_class"]

    # Case 2: normalize=False + stripped extra fallback -> identity mean=0.0f, std=1.0f
    cfg_raw = _fast_e2e_cfg(tmp_path / "no_std", exp_name="fw_no_std")
    cfg_raw["dataset"]["normalize"] = False
    mgr_raw = StageArtifactManager(cfg_raw["experiment"]["name"], artifacts_root=tmp_path / "no_std")
    bundle_raw = build_dataloaders(cfg_raw)
    assert bundle_raw.standardizer is None

    stage0.run(cfg_raw, mgr_raw, data_bundle=bundle_raw)
    stage1.run(cfg_raw, mgr_raw, data_bundle=bundle_raw)
    stage2.run(cfg_raw, mgr_raw, data_bundle=bundle_raw)
    stage3.run(cfg_raw, mgr_raw, data_bundle=bundle_raw)
    exp_raw = stage4.run(cfg_raw, mgr_raw, data_bundle=bundle_raw)

    sp_raw = exp_raw["sensor_params"]
    assert sp_raw["has_channel_standardizer"] is False
    assert sp_raw["mean"] == [0.0] * 6
    assert sp_raw["std"] == [1.0] * 6
    sensor_raw_txt = (mgr_raw.experiment_dir / "sensor_params.h").read_text(encoding="utf-8")
    assert "kHasChannelStandardizer = false;" in sensor_raw_txt
    assert "0.0f" in sensor_raw_txt
    assert "1.0f" in sensor_raw_txt

    disabled = copy.deepcopy(cfg_norm)
    disabled["stages"]["export_edge"]["enabled"] = False
    (mgr_norm.experiment_dir / "sensor_params.h").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="Export provenance mismatch for sensor_params.h"):
        stage4.run(disabled, mgr_norm, data_bundle=bundle_norm)

    # Explicit fallback test: remove 'standardizer' from quantized_qat.pth and remove base_fp32.pth
    isolated_root = tmp_path / "isolated_no_std"
    iso_mgr = StageArtifactManager("iso_fallback", artifacts_root=isolated_root)
    q_ckpt = mgr_raw.load_checkpoint("quantized_qat.pth", map_location="cpu")
    q_ckpt["extra"].pop("standardizer", None)
    torch.save(q_ckpt, iso_mgr.checkpoint_path("quantized_qat.pth"))
    exp_iso = stage4.run(cfg_raw, iso_mgr, data_bundle=bundle_raw)
    assert exp_iso["sensor_params"]["has_channel_standardizer"] is False
    assert exp_iso["sensor_params"]["mean"] == [0.0] * 6
    assert exp_iso["sensor_params"]["std"] == [1.0] * 6

    gxx = shutil.which("g++")
    if gxx is not None:
        probe_no_std = iso_mgr.experiment_dir / "probe_no_std.cpp"
        probe_no_std.write_text(
            '#include "model_data.h"\n'
            '#include "sensor_params.h"\n'
            '#include "test_sample.h"\n'
            "float check_identity(float v, int ch) { return NormalizeSensorChannel(v, ch); }\n"
            "int8_t check_q(float v) { return QuantizeNormalizedToInt8(v, kTestSampleInputScale, kTestSampleInputZeroPoint); }\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                gxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                "-I",
                str(iso_mgr.experiment_dir),
                str(probe_no_std),
                "-o",
                str(tmp_path / "probe_no_std.o"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"g++ identity fallback check failed: {res.stderr}"


def test_litert_temporal_impulses_match_eager_padding() -> None:
    """A stride-two center tap must retain samples 0, 8, ... through all three layers."""
    litert = pytest.importorskip("ai_edge_litert.interpreter")
    model = IMUNet(conv_channels=(4, 4, 4)).eval()
    with torch.no_grad():
        for block in model.blocks:
            block.conv.weight.zero_()
            block.conv.weight[0, 0, block.conv.kernel_size[0] // 2] = 1
        model.classifier.weight.zero_()
        model.classifier.weight[0, 0] = 1
        model.classifier.bias.zero_()
    probes = torch.zeros(6, 6, 128)
    for row, t in enumerate([0, 1, 7, 8, 120, 127]):
        probes[row, 0, t] = 4
    eager = stage3.calibrate_ptq(model, [(torch.cat([probes, -probes]), None)], "minmax")
    fb = stage4.build_tflite_v3_int8_flatbuffer(
        eager, model.export_architecture_config(), stage3.extract_quant_params(eager)
    )
    # Inspect the original intermediate tensors without delegate substitutions.
    interpreter = litert.Interpreter(
        model_content=fb,
        experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        experimental_preserve_all_tensors=True,
    )
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    scale, zp = inp["quantization"]
    assert zp != -128
    tensors = {t["name"]: t["index"] for t in interpreter.get_tensor_details()}
    for probe in probes:
        x = probe.numpy().T[None, None]
        interpreter.set_tensor(inp["index"], np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8))
        interpreter.invoke()
        ref = eager.quant(probe.unsqueeze(0))
        for i, block in enumerate(eager.blocks):
            ref = block(ref)
            expected = ref.int_repr().numpy().transpose(0, 2, 1).astype(np.int16) - 128
            actual = interpreter.get_tensor(tensors[f"blocks.{i}.act"])
            np.testing.assert_allclose(actual[:, 0], expected, atol=1, rtol=0)


def test_full_calibration_covers_last_subject_and_partial_batch() -> None:
    for name in ("imu_esp32_uci_har", "gpu_sbc_eurosat"):
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        assert cfg["stages"]["quantize_qat"]["ptq"]["calibration_batches"] == 0
    data = torch.utils.data.TensorDataset(torch.randn(9, 6, 128), torch.arange(9) % 5)
    data.subject_ids = np.array([26] * 8 + [13])
    loader = torch.utils.data.DataLoader(data, batch_size=4)
    for limit, subjects, count in [(2, [26], 8), (0, [13, 26], 9)]:
        coverage = {}
        stage3.calibrate_ptq(IMUNet(), loader, "minmax", limit, coverage=coverage)
        assert coverage["subjects"] == subjects
        assert coverage["samples"] == sum(coverage["class_counts"].values()) == count
        assert coverage["available"] == 9
