"""Unit and integration tests for the multi-target Edge GPU / SBC (2D CNN) workflow.

Verifies:
    - ``EdgeVisionNet`` `(B, C, H, W)` shapes, exact MACs/params/peak activation memory,
      BN folding parity, and ``export_architecture_config()`` roundtrip.
    - ``build_dataloaders(cfg)`` factory dispatch, deterministic splits, and
      ``VisionTensorDataset`` NumPy/NPZ swappability.
    - Physical 2D structured pruning (`DepGraph`) + ``min_channels`` guard.
    - ``fbgemm`` QAT reload parity and Stage 4 static ``(1, 3, 32, 32)`` FP32, FP16,
      and INT8 QDQ ONNX export validation via ``onnx.checker`` and ``onnxruntime``
      (ensuring ESP32 `.tflite`/C-array files are skipped).
    - Full end-to-end ``run_pipeline(gpu_cfg)`` and ONNX Runtime benchmark report.
"""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from data import VisionTensorDataset, build_dataloaders
from models import EdgeVisionNet, build_model, profile_model
from run_pipeline import run_pipeline
from utils.artifacts import StageArtifactManager
from utils.config import load_config

_stage0 = importlib.import_module("stages.0_train_base")
_stage1 = importlib.import_module("stages.1_prune")
_stage2 = importlib.import_module("stages.2_retrain")
_stage3 = importlib.import_module("stages.3_quantize_qat")
_stage4 = importlib.import_module("stages.4_export_edge")


def _fast_gpu_sbc_cfg(tmp_path: Path, exp_name: str = "gpu_sbc_fast") -> dict[str, Any]:
    """Create a fast synthetic gpu_sbc configuration isolated inside tmp_path."""
    cfg = copy.deepcopy(load_config(Path("configs/gpu_sbc.yaml")))
    cfg["experiment"]["name"] = exp_name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["experiment"]["device"] = "cpu"
    cfg["dataset"]["splits"] = {
        "train": 160,
        "val": 40,
        "calibration": 32,
        "test": 60,
    }
    cfg["dataset"]["dataloader"]["batch_size"] = 32
    cfg["stages"]["train_base"]["epochs"] = 2
    cfg["stages"]["retrain"]["epochs"] = 2
    cfg["stages"]["quantize_qat"]["ptq"]["calibration_batches"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 2
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1
    cfg["benchmark"]["warmup_runs"] = 2
    cfg["benchmark"]["timed_runs"] = 5
    return cfg


@pytest.mark.parametrize("batch_size", [1, 8])
def test_edge_vision_net_shapes_profile_fusion_and_arch_roundtrip(batch_size: int) -> None:
    """Verify `(B, C, H, W)` -> `(B, K)` shapes, baseline profile, BN folding, and rebuild."""
    model = EdgeVisionNet(
        in_channels=3,
        num_classes=10,
        image_size=32,
        conv_channels=[32, 64, 128],
        kernel_sizes=[3, 3, 3],
        strides=[2, 2, 2],
        dropout=0.0,
    ).eval()
    x = torch.randn(batch_size, 3, 32, 32, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (batch_size, 10)

    prof = profile_model(model, input_shape=(1, 3, 32, 32))
    assert prof.total_params == 94_762
    assert prof.total_macs == 2_581_760
    assert prof.peak_sram_kb_fp32 == pytest.approx(48.00, rel=1e-4)
    assert prof.peak_sram_kb_int8 == pytest.approx(12.00, rel=1e-4)

    arch_cfg = model.export_architecture_config()
    assert arch_cfg["architecture"] == "edge_vision_2d_cnn"
    assert arch_cfg["conv_channels"] == [32, 64, 128]
    rebuilt = build_model(arch_cfg).eval()
    rebuilt.load_state_dict(model.state_dict())

    fused = copy.deepcopy(model).eval()
    fused.fuse_model()
    assert fused._is_fused is True
    assert not fused.training
    with torch.no_grad():
        max_diff = float(torch.max(torch.abs(rebuilt(x) - fused(x))).item())
    assert max_diff < 1e-5


def test_vision_dataset_factory_splits_determinism_and_npz_roundtrip(tmp_path: Path) -> None:
    """Verify factory dispatch returns deterministic `(B, 3, 32, 32)` splits and NPZ reload works."""
    cfg = copy.deepcopy(load_config(Path("configs/gpu_sbc.yaml")))
    cfg["dataset"]["splits"] = {"train": 100, "val": 30, "calibration": 20, "test": 40}

    bundle_a = build_dataloaders(cfg)
    bundle_b = build_dataloaders(cfg)
    assert bundle_a.input_shape == (1, 3, 32, 32)
    assert len(bundle_a.datasets["train"]) == 100
    assert len(bundle_a.datasets["val"]) == 30
    assert len(bundle_a.datasets["calibration"]) == 20
    assert len(bundle_a.datasets["test"]) == 40

    xb_a, yb_a = next(iter(bundle_a.test_loader))
    xb_b, yb_b = next(iter(bundle_b.test_loader))
    assert xb_a.shape[1:] == (3, 32, 32)
    assert xb_a.dtype == torch.float32
    assert yb_a.dtype == torch.int64
    assert torch.equal(xb_a, xb_b)
    assert torch.equal(yb_a, yb_b)

    # Verify VisionTensorDataset.from_numpy and .from_npz swappability
    raw_imgs = np.random.default_rng(7).standard_normal((12, 3, 32, 32)).astype(np.float32)
    raw_lbls = np.arange(12, dtype=np.int64) % 10
    npz_path = tmp_path / "vision_custom.npz"
    np.savez(npz_path, images=raw_imgs, labels=raw_lbls)

    ds_np = VisionTensorDataset.from_numpy(raw_imgs, raw_lbls, standardizer=bundle_a.standardizer)
    ds_npz = VisionTensorDataset.from_npz(npz_path, standardizer=bundle_a.standardizer)
    assert len(ds_np) == 12
    assert torch.allclose(ds_np.x, ds_npz.x)
    assert torch.equal(ds_np.y, ds_npz.y)


def test_gpu_sbc_2d_structured_pruning_and_min_channels_guard() -> None:
    """Verify DepGraph physically shrinks Conv2d channels and enforces min_channels floor."""
    model = EdgeVisionNet(conv_channels=[32, 64, 128]).eval()
    before_prof = profile_model(model, input_shape=(1, 3, 32, 32))

    pruned = _stage1.prune_model(
        model=copy.deepcopy(model),
        target_ratio=0.50,
        method="structured_l1",
        iterative_steps=2,
        round_to=4,
        min_channels=8,
        input_shape=(1, 3, 32, 32),
        protect_input_channels=True,
        protect_output_logits=True,
    )
    arch_after = pruned.export_architecture_config()
    assert arch_after["in_channels"] == 3
    assert arch_after["num_classes"] == 10
    assert arch_after["conv_channels"] == [16, 32, 64]

    after_prof = profile_model(pruned, input_shape=(1, 3, 32, 32))
    assert after_prof.total_params < before_prof.total_params
    assert after_prof.total_macs < before_prof.total_macs

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        assert pruned(x).shape == (4, 10)

    # Extreme ratio guard: min_channels=8 must prevent zero-channel collapse
    extreme_pruned = _stage1.prune_model(
        model=copy.deepcopy(model),
        target_ratio=0.90,
        method="structured_l1",
        iterative_steps=1,
        round_to=4,
        min_channels=8,
        input_shape=(1, 3, 32, 32),
    )
    kept_channels = extreme_pruned.export_architecture_config()["conv_channels"]
    assert all(ch >= 8 for ch in kept_channels)
    with torch.no_grad():
        assert extreme_pruned(x).shape == (4, 10)


def test_gpu_sbc_qat_reload_and_onnx_exports(tmp_path: Path) -> None:
    """Verify Stage 3 reload parity and Stage 4 FP32/FP16/QDQ ONNX exports without ESP32 files."""
    cfg = _fast_gpu_sbc_cfg(tmp_path, exp_name="gpu_onnx_unit")
    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    bundle = build_dataloaders(cfg)

    _stage0.run(cfg, mgr, data_bundle=bundle)
    _stage1.run(cfg, mgr, data_bundle=bundle)
    _stage2.run(cfg, mgr, data_bundle=bundle)
    q_metrics = _stage3.run(cfg, mgr, data_bundle=bundle)
    exp_metrics = _stage4.run(cfg, mgr)

    assert q_metrics["backend"] in {"fbgemm", "x86", "onednn", "qnnpack"}
    assert q_metrics["arch_config"]["conv_channels"] == [16, 32, 64]

    # Verify exact INT8 model reload parity
    q_ckpt = mgr.load_checkpoint("quantized_qat.pth", map_location="cpu")
    reloaded_int8 = _stage3.load_quantized_model_from_checkpoint(q_ckpt)
    probe_x = torch.randn(8, 3, 32, 32, dtype=torch.float32)
    with torch.no_grad():
        # Compare reloaded converted INT8 model against second fresh reload (deterministic)
        reloaded_again = _stage3.load_quantized_model_from_checkpoint(q_ckpt)
        assert float(torch.max(torch.abs(reloaded_int8(probe_x) - reloaded_again(probe_x)))) == 0.0

    exp_dir = mgr.experiment_dir
    fp32_onnx = exp_dir / "model_fp32.onnx"
    fp16_onnx = exp_dir / "model_fp16.onnx"
    qdq_onnx = exp_dir / "model_int8_qdq.onnx"
    assert fp32_onnx.is_file()
    assert fp16_onnx.is_file()
    assert qdq_onnx.is_file()
    memory = exp_metrics["hardware"]["resources"]["memory"]
    assert {"FLOAT", "INT8"} <= set(memory["tensor_dtypes"].values())
    assert memory["peak_activation_bytes"] > 0
    assert exp_metrics["hardware"]["resources"]["filename"] == "model_int8_compact_trt_qdq.onnx"
    for profile in ("qdq", "trt_qdq"):
        meta = exp_metrics[f"onnx_compact_{profile}"]
        compact = Path(meta["onnx_path"])
        assert compact.stat().st_size == meta["onnx_size_bytes"] < meta["original_bytes"]
        graph = onnx.load(compact)
        onnx.checker.check_model(graph)
        assert meta["folded_weights"] == len(cfg["model"]["conv_channels"]) + 1
        assert sum(t.data_type == onnx.TensorProto.INT8 and len(t.dims) >= 2
                   for t in graph.graph.initializer) == meta["folded_weights"]
        if profile == "trt_qdq":
            _stage4._check_signed_qdq(graph)
    trt = onnx.load(str(exp_dir / "model_int8_trt_qdq.onnx"))
    _stage4._check_signed_qdq(trt)
    assert exp_metrics["onnx_tensorrt_qdq"]["profile"] == "tensorrt_symmetric"
    assert exp_metrics["onnx_tensorrt_qdq"]["verified_runtime"] == "onnxruntime_cpu"
    with pytest.raises(ValueError, match="symmetric"):
        _stage4._check_signed_qdq(onnx.load(str(qdq_onnx)))
    graph = onnx.load(str(qdq_onnx)).graph
    pool = next(n for n in graph.node if n.op_type == "GlobalAveragePool")
    assert any(n.op_type == "QuantizeLinear" and n.input[0] == pool.output[0] for n in graph.node)

    # ESP32 TFLite / C byte arrays / firmware headers must NOT exist for gpu_sbc target
    assert not (exp_dir / "model_int8.tflite").exists()
    assert not (exp_dir / "model_data.h").exists()
    assert not (exp_dir / "model_data.cc").exists()
    assert not (exp_dir / "sensor_params.h").exists()
    assert not (exp_dir / "test_sample.h").exists()

    # Verify onnx.checker, zero BatchNormalization nodes, and QDQ op presence
    for p in (fp32_onnx, fp16_onnx, qdq_onnx):
        m = onnx.load(str(p))
        onnx.checker.check_model(m)
        ops = {n.op_type for n in m.graph.node}
        assert "BatchNormalization" not in ops

    qdq_ops = {n.op_type for n in onnx.load(str(qdq_onnx)).graph.node}
    assert "QuantizeLinear" in qdq_ops
    assert "DequantizeLinear" in qdq_ops

    assert exp_metrics["onnx_fp32"]["ort_max_abs_diff"] < 1e-4
    # Fused ORT pooling can break half-step ties in the opposite direction.
    assert exp_metrics["onnx_int8_qdq"]["ort_max_diff_steps"] <= 1.0001
    if q_ckpt["extra"]["backend"] in {"fbgemm", "x86"}:
        for block in reloaded_int8.blocks:
            weights = block.conv.weight().int_repr()
            assert weights.min() >= -64 and weights.max() <= 63
    assert exp_metrics["onnx_fp16"]["ort_max_abs_diff"] < 1e-2

    # Direct ORT check across FP32, FP16, and INT8 QDQ graphs
    single_x = probe_x[:1].numpy()
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(fp16_onnx), providers=["CPUExecutionProvider"])
    sess_qdq = ort.InferenceSession(str(qdq_onnx), providers=["CPUExecutionProvider"])

    out_fp32 = sess_fp32.run(None, {"image": single_x.astype(np.float32)})[0]
    out_fp16 = sess_fp16.run(None, {"image": single_x.astype(np.float16)})[0]
    out_qdq = sess_qdq.run(None, {"image": single_x.astype(np.float32)})[0]

    assert out_fp32.shape == (1, 10) and out_fp32.dtype == np.float32
    assert out_fp16.shape == (1, 10) and out_fp16.dtype == np.float16
    assert out_qdq.shape == (1, 10) and out_qdq.dtype == np.float32
    assert float(np.max(np.abs(out_fp32 - out_fp16.astype(np.float32)))) < 1e-2


def test_gpu_sbc_end_to_end_pipeline_and_benchmark(tmp_path: Path) -> None:
    """Verify full run_pipeline(gpu_cfg) completes and populates ORT benchmark report."""
    cfg = _fast_gpu_sbc_cfg(tmp_path, exp_name="gpu_e2e_full")
    summary = run_pipeline(cfg, dry_run=False)

    for stage_key in ("train_base", "prune", "retrain", "quantize_qat", "export_edge"):
        assert summary["stages"][stage_key]["status"] == "completed"
    assert summary["benchmark"]["status"] == "completed"

    mgr = StageArtifactManager(cfg["experiment"]["name"], artifacts_root=tmp_path)
    report = mgr.load_metrics("benchmark_report.json")
    md_text = (mgr.experiment_dir / "benchmark_table.md").read_text(encoding="utf-8")

    expected_stages = [
        "FP32 Base",
        "Pruned",
        "Retrained",
        "INT8 Quantized",
        "ONNX FP32 (ORT)",
        "ONNX FP16 (ORT)",
        "ONNX INT8 QDQ (ORT)",
    ]
    assert [row["stage"] for row in report["stages"]] == expected_stages
    assert "ONNX INT8 QDQ (ORT)" in md_text
    assert "Disk Size (KB / MB)" in md_text

    base_row = report["stages"][0]
    int8_ort_row = report["stages"][-1]
    assert base_row["params"] == 94_762
    assert int8_ort_row["channels"] == [16, 32, 64]
    assert int8_ort_row["params"] < base_row["params"]
    assert int8_ort_row["macs"] < base_row["macs"]
    assert int8_ort_row["disk_size_mb"] > 0.0
    assert int8_ort_row["checkpoint_bytes"] is None
    assert int8_ort_row["model_bytes"] > int8_ort_row["weight_bytes"]
    assert base_row["checkpoint_bytes"] > 0 and base_row["model_bytes"] is None
    assert int8_ort_row["structural_weight_ratio_vs_base"] == pytest.approx(
        base_row["weight_bytes"] / int8_ort_row["weight_bytes"]
    )
    paired = int8_ort_row["parity"]
    assert paired["eager_vs_symmetric_ort"]["runtime"] == "onnxruntime_cpu"
    for pair in paired.values():
        assert pair["samples"] == cfg["dataset"]["splits"]["test"]
        assert pair["disagreements"] >= pair["candidate_only_correct"] + pair["reference_only_correct"]
    assert paired["eager_vs_ort"]["top1_agreement_pct"] >= 95.0
    assert int8_ort_row["cpu_latency_ms"] > 0.0
    assert not (mgr.experiment_dir / "model_int8.tflite").exists()
