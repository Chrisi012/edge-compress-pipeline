"""Automated cross-stage benchmarking comparing Base, Pruned, Retrained, and INT8.

Evaluates every available pipeline checkpoint on the identical deterministic
test split and reports:
    1. Parameter Count (computed from ``IMUNet(arch_config)`` so packed INT8
       modules report accurate architectural parameter counts)
    2. Disk / Flash Size (KB) — ``.pth`` checkpoint size for FP32 stages and
       exported ``model_int8.tflite`` size (or ``quantized_qat.pth`` fallback)
       for the INT8 stage
    3. Exact MACs per ``(1, C_in, T)`` inference window
    4. Estimated Peak Activation SRAM Arena (KB) — FP32 (4 B/elem) vs. INT8 (1 B/elem)
    5. Test Accuracy (%)
    6. Single-window CPU Inference Latency (ms, ``batch_size=1``)
"""

from __future__ import annotations

import importlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tabulate import tabulate

from data.imu_dataset import IMUDataBundle, build_imu_dataloaders
from models.imu_net import build_imu_net, profile_model
from utils.artifacts import StageArtifactManager
from utils.reproducibility import set_deterministic_seed
from utils.training import evaluate_classifier, load_imunet_from_checkpoint

_stage3 = importlib.import_module("stages.3_quantize_qat")
load_quantized_imunet_from_checkpoint = _stage3.load_quantized_imunet_from_checkpoint

logger = logging.getLogger("edge_compress.benchmark")


def measure_cpu_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, int, int] = (1, 6, 128),
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure single-sample CPU forward-pass latency in milliseconds."""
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


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: IMUDataBundle | None = None,
) -> dict[str, Any]:
    """Benchmark available stage checkpoints and emit JSON + Markdown reports."""
    bench_cfg = cfg.get("benchmark", {})
    if not bool(bench_cfg.get("enabled", True)):
        logger.info("[Benchmark] Benchmarking disabled in config.")
        return {"status": "skipped"}

    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    set_deterministic_seed(seed=seed, deterministic=bool(exp_cfg.get("deterministic", True)))

    bundle = data_bundle or build_imu_dataloaders(cfg)
    warmup_runs = int(bench_cfg.get("warmup_runs", 20))
    timed_runs = int(bench_cfg.get("timed_runs", 200))
    bench_bsz = int(bench_cfg.get("batch_size", 1))
    lat_shape = (bench_bsz, bundle.input_shape[1], bundle.input_shape[2])

    stage_specs: tuple[tuple[str, str, bool], ...] = (
        ("FP32 Base", "train_base", False),
        ("Pruned", "prune", False),
        ("Retrained", "retrain", False),
        ("INT8 Quantized", "quantize_qat", True),
    )

    records: list[dict[str, Any]] = []
    stages_cfg = cfg["stages"]

    for label, stage_key, is_quantized in stage_specs:
        ckpt_name = str(stages_cfg[stage_key]["checkpoint_name"])
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            logger.info("[Benchmark] Checkpoint '%s' not found; skipping '%s'", ckpt_name, label)
            continue

        ckpt_path = artifact_mgr.checkpoint_path(ckpt_name)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location="cpu")
        arch_config = ckpt.get("arch_config") or ckpt["model_config"]

        # Always compute Params/MACs from structural IMUNet(arch_config) because
        # torch.ao.nn.quantized packed weights are not exposed as nn.Parameters.
        structural_model = build_imu_net(arch_config)
        profile = profile_model(structural_model, input_shape=bundle.input_shape)

        if is_quantized:
            eval_model = load_quantized_imunet_from_checkpoint(ckpt)
            peak_sram_kb = profile.peak_sram_kb_int8
            weight_flash_kb = profile.weight_kb_int8_est
            tflite_path = artifact_mgr.experiment_dir / "model_int8.tflite"
            if tflite_path.is_file():
                disk_flash_kb = tflite_path.stat().st_size / 1024.0
                size_source = "model_int8.tflite"
            else:
                disk_flash_kb = ckpt_path.stat().st_size / 1024.0
                size_source = ckpt_name
        else:
            eval_model = load_imunet_from_checkpoint(ckpt, device="cpu")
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
                "channels": list(arch_config.get("conv_channels", [])),
                "params": profile.total_params,
                "disk_flash_kb": round(disk_flash_kb, 2),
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

    if not records:
        raise FileNotFoundError(
            f"No stage checkpoints found to benchmark in {artifact_mgr.experiment_dir}"
        )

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
