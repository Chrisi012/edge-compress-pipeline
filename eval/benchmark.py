"""Automated cross-stage benchmarking across FP32, Pruned, Retrained, INT8, and ONNX.

Evaluates every available pipeline checkpoint (and exported FP32/FP16/QDQ ONNX
models for ``gpu_sbc`` targets) on the identical deterministic test split and
reports:
    1. Parameter Count (computed from ``build_model(arch_config)`` so packed
       INT8 modules report accurate architectural parameter counts)
    2. Disk / Flash Size (KB / MB)
    3. Exact MACs per static single-sample inference input
    4. Estimated Peak Activation Memory / SRAM Arena (KB)
    5. Test Accuracy (%)
    6. Single-sample CPU / ONNX Runtime Inference Latency (ms, ``batch_size=1``)
"""

from __future__ import annotations

import importlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from tabulate import tabulate

from data import build_dataloaders
from models import build_model, profile_model
from utils.artifacts import StageArtifactManager
from utils.reproducibility import set_deterministic_seed
from utils.training import evaluate_classifier, load_model_from_checkpoint

_stage3 = importlib.import_module("stages.3_quantize_qat")
load_quantized_model_from_checkpoint = _stage3.load_quantized_model_from_checkpoint
_FLOAT32_DTYPE: np.dtype[Any] = np.dtype(np.float32)

logger = logging.getLogger("edge_compress.benchmark")


def measure_cpu_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 6, 128),
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure single-sample PyTorch CPU forward-pass latency in milliseconds."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")

    was_training = model.training
    dummy = torch.randn(input_shape, dtype=torch.float32)
    latencies_ms: list[float] = []

    try:
        model.cpu().eval()
        with torch.inference_mode():
            for _ in range(max(warmup_runs, 0)):
                _ = model(dummy)
            for _ in range(timed_runs):
                t0 = time.perf_counter()
                _ = model(dummy)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        model.train(was_training)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def evaluate_onnx_classifier(
    onnx_path: Path,
    data_loader: Any,
    input_dtype: np.dtype[Any] = _FLOAT32_DTYPE,
) -> dict[str, float]:
    """Evaluate a static batch-1 ONNX classifier sample-by-sample with ORT."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    correct = 0
    total = 0

    for inputs, targets in data_loader:
        x_np = inputs.detach().cpu().numpy().astype(input_dtype, copy=False)
        y_np = targets.detach().cpu().numpy()
        for i in range(x_np.shape[0]):
            logits = session.run(None, {input_name: x_np[i : i + 1]})[0]
            pred = int(np.argmax(logits, axis=1)[0])
            correct += int(pred == int(y_np[i]))
            total += 1

    return {
        "accuracy": float(correct) / float(max(total, 1)),
        "total_samples": float(total),
    }


def measure_onnx_latency_ms(
    onnx_path: Path,
    input_shape: tuple[int, ...],
    input_dtype: np.dtype[Any] = _FLOAT32_DTYPE,
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure single-sample ONNX Runtime CPU latency in milliseconds."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    static_shape = (1, *input_shape[1:])
    rng = np.random.default_rng(0)
    dummy = rng.standard_normal(static_shape).astype(input_dtype)
    latencies_ms: list[float] = []

    for _ in range(max(warmup_runs, 0)):
        _ = session.run(None, {input_name: dummy})
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
) -> dict[str, Any]:
    """Benchmark available stage checkpoints and emit JSON + Markdown reports."""
    bench_cfg = cfg.get("benchmark", {})
    if not bool(bench_cfg.get("enabled", True)):
        logger.info("[Benchmark] Benchmarking disabled in config.")
        return {"status": "skipped"}

    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    set_deterministic_seed(seed=seed, deterministic=bool(exp_cfg.get("deterministic", True)))

    target_name = str(cfg.get("target", {}).get("name", "esp32"))
    bundle = data_bundle or build_dataloaders(cfg)
    warmup_runs = int(bench_cfg.get("warmup_runs", 20))
    timed_runs = int(bench_cfg.get("timed_runs", 200))
    bench_bsz = int(bench_cfg.get("batch_size", 1))
    lat_shape = (bench_bsz, *bundle.input_shape[1:])

    stage_specs: tuple[tuple[str, str, bool], ...] = (
        ("FP32 Base", "train_base", False),
        ("Pruned", "prune", False),
        ("Retrained", "retrain", False),
        ("INT8 Quantized", "quantize_qat", True),
    )

    records: list[dict[str, Any]] = []
    stages_cfg = cfg["stages"]
    last_arch_config: dict[str, Any] | None = None
    last_profile: Any | None = None

    for label, stage_key, is_quantized in stage_specs:
        ckpt_name = str(stages_cfg[stage_key]["checkpoint_name"])
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            logger.info("[Benchmark] Checkpoint '%s' not found; skipping '%s'", ckpt_name, label)
            continue

        ckpt_path = artifact_mgr.checkpoint_path(ckpt_name)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location="cpu")
        arch_config = ckpt.get("arch_config") or ckpt["model_config"]

        # Compute Params/MACs from structural FP32 model(arch_config) because
        # torch.ao.nn.quantized packed weights are not exposed as nn.Parameters.
        structural_model = build_model(arch_config)
        profile = profile_model(structural_model, input_shape=bundle.input_shape)
        last_arch_config = arch_config
        last_profile = profile

        if is_quantized:
            eval_model = load_quantized_model_from_checkpoint(ckpt)
            peak_sram_kb = profile.peak_sram_kb_int8
            weight_flash_kb = profile.weight_kb_int8_est
            tflite_path = artifact_mgr.experiment_dir / "model_int8.tflite"
            if target_name != "gpu_sbc" and tflite_path.is_file():
                disk_flash_kb = tflite_path.stat().st_size / 1024.0
                size_source = "model_int8.tflite"
            else:
                disk_flash_kb = ckpt_path.stat().st_size / 1024.0
                size_source = ckpt_name
        else:
            eval_model = load_model_from_checkpoint(ckpt, device="cpu")
            peak_sram_kb = profile.peak_sram_kb_fp32
            weight_flash_kb = profile.weight_kb_fp32
            disk_flash_kb = ckpt_path.stat().st_size / 1024.0
            size_source = ckpt_name

        test_eval = evaluate_classifier(eval_model, bundle.test_loader, device="cpu")
        latency = measure_cpu_latency_ms(
            eval_model,
            input_shape=lat_shape,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )

        records.append(
            {
                "stage": label,
                "stage_key": stage_key,
                "runtime": "pytorch_cpu",
                "channels": list(arch_config.get("conv_channels", [])),
                "params": profile.total_params,
                "disk_flash_kb": round(disk_flash_kb, 2),
                "disk_size_mb": round(disk_flash_kb / 1024.0, 4),
                "size_source": size_source,
                "ckpt_disk_kb": round(ckpt_path.stat().st_size / 1024.0, 2),
                "weight_flash_kb": round(weight_flash_kb, 2),
                "macs": profile.total_macs,
                "peak_sram_kb": round(peak_sram_kb, 2),
                "test_accuracy_pct": round(100.0 * float(test_eval["accuracy"]), 2),
                "cpu_latency_ms": round(latency["mean_ms"], 3),
                "cpu_latency_p95_ms": round(latency["p95_ms"], 3),
            }
        )

    if target_name == "gpu_sbc" and last_arch_config is not None and last_profile is not None:
        onnx_specs = (
            ("ONNX FP32 (ORT)", "export_onnx_fp32", "model_fp32.onnx", np.dtype(np.float32), last_profile.peak_sram_kb_fp32),
            ("ONNX FP16 (ORT)", "export_onnx_fp16", "model_fp16.onnx", np.dtype(np.float16), last_profile.peak_sram_kb_fp32 / 2.0),
            ("ONNX INT8 QDQ (ORT)", "export_onnx_int8_qdq", "model_int8_qdq.onnx", np.dtype(np.float32), last_profile.peak_sram_kb_int8),
        )
        for label, stage_key, filename, np_dtype, peak_kb in onnx_specs:
            onnx_path = artifact_mgr.experiment_dir / filename
            if not onnx_path.is_file():
                continue
            disk_kb = onnx_path.stat().st_size / 1024.0
            onnx_eval = evaluate_onnx_classifier(onnx_path, bundle.test_loader, input_dtype=np_dtype)
            onnx_lat = measure_onnx_latency_ms(
                onnx_path,
                input_shape=bundle.input_shape,
                input_dtype=np_dtype,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            )
            records.append(
                {
                    "stage": label,
                    "stage_key": stage_key,
                    "runtime": "onnxruntime_cpu",
                    "channels": list(last_arch_config.get("conv_channels", [])),
                    "params": last_profile.total_params,
                    "disk_flash_kb": round(disk_kb, 2),
                    "disk_size_mb": round(disk_kb / 1024.0, 4),
                    "size_source": filename,
                    "ckpt_disk_kb": round(disk_kb, 2),
                    "weight_flash_kb": round(disk_kb, 2),
                    "macs": last_profile.total_macs,
                    "peak_sram_kb": round(peak_kb, 2),
                    "test_accuracy_pct": round(100.0 * float(onnx_eval["accuracy"]), 2),
                    "cpu_latency_ms": round(onnx_lat["mean_ms"], 3),
                    "cpu_latency_p95_ms": round(onnx_lat["p95_ms"], 3),
                }
            )

    if not records:
        raise FileNotFoundError(
            f"No stage checkpoints found to benchmark in {artifact_mgr.experiment_dir}"
        )

    if target_name == "gpu_sbc":
        headers = [
            "Stage",
            "Channels",
            "Params",
            "Disk Size (KB / MB)",
            "MACs",
            "Peak Mem (KB)",
            "Test Acc (%)",
            "Latency (ms)",
        ]
        rows = [
            [
                r["stage"],
                str(r["channels"]),
                f"{r['params']:,}",
                f"{r['disk_flash_kb']:.2f} KB / {r['disk_size_mb']:.3f} MB ({r['size_source']})",
                f"{r['macs']:,}",
                f"{r['peak_sram_kb']:.2f}",
                f"{r['test_accuracy_pct']:.2f}",
                f"{r['cpu_latency_ms']:.3f} ({r['runtime']})",
            ]
            for r in records
        ]
    else:
        headers = [
            "Stage",
            "Channels",
            "Params",
            "Disk/Flash (KB)",
            "MACs",
            "Peak SRAM (KB)",
            "Test Acc (%)",
            "CPU Latency (ms)",
        ]
        rows = [
            [
                r["stage"],
                str(r["channels"]),
                f"{r['params']:,}",
                f"{r['disk_flash_kb']:.2f} ({r['size_source']})",
                f"{r['macs']:,}",
                f"{r['peak_sram_kb']:.2f}",
                f"{r['test_accuracy_pct']:.2f}",
                f"{r['cpu_latency_ms']:.3f}",
            ]
            for r in records
        ]
    markdown_table = tabulate(rows, headers=headers, tablefmt="github")

    report_json_name = str(bench_cfg.get("report_json", "benchmark_report.json"))
    report_md_name = str(bench_cfg.get("report_markdown", "benchmark_table.md"))

    report: dict[str, Any] = {
        "experiment": exp_cfg["name"],
        "target": cfg["target"],
        "stages": records,
        "markdown_table": markdown_table,
    }
    artifact_mgr.save_metrics(report_json_name, report)

    md_path = artifact_mgr.experiment_dir / report_md_name
    md_content = (
        f"# Compression Benchmark — `{exp_cfg['name']}` ({cfg['target']['name']})\n\n"
        f"{markdown_table}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")

    print(f"\n{markdown_table}\n")
    logger.info("[Benchmark] Saved %s and %s", report_json_name, report_md_name)
    return report
