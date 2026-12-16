"""Automated Pruning & Quantization Pareto Stress-Test Sweep.

Sweeps physical structured channel pruning across aggressive ratios (default
``[0.50, 0.70, 0.80, 0.85]``) with a ``min_channels`` guard, executes
Stages 1 -> 2 (KD Retrain) -> 3 (PTQ + INT8 QAT) -> 4 (Edge Export) while
reusing the existing ``base_fp32.pth`` checkpoint, and emits:
    * ``artifacts/<experiment_name>/pareto_sweep.json``
    * ``artifacts/<experiment_name>/pareto_table.md``
    * ``docs/assets/pareto_frontier.png`` (2-panel Matplotlib Pareto chart)
"""

from __future__ import annotations

import argparse
import copy
import importlib
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate

from data import build_dataloaders
from models.profiler import profile_model
from utils.artifacts import StageArtifactManager, atomic_output_path, atomic_write_text
from utils.config import load_config, validate_config
from utils.reproducibility import set_deterministic_seed
from utils.training import (
    evaluate_classifier,
    load_model_from_checkpoint,
    resolve_device,
)

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")
stage2 = importlib.import_module("stages.2_retrain")
stage3 = importlib.import_module("stages.3_quantize_qat")
stage4 = importlib.import_module("stages.4_export_edge")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("edge_compress.pareto_sweep")

DEFAULT_SWEEP_RATIOS: tuple[float, ...] = (0.50, 0.70, 0.80, 0.85)


def _ensure_baseline_checkpoint(
    cfg: dict[str, Any],
    base_mgr: StageArtifactManager,
    data_bundle: Any,
) -> dict[str, Any]:
    """Reuse existing ``base_fp32.pth`` if available, else train Stage 0 once."""
    base_cfg = cfg["stages"]["train_base"]
    base_ckpt_name = str(base_cfg["checkpoint_name"])
    base_metrics_name = str(base_cfg["metrics_name"])
    device = resolve_device(cfg["experiment"].get("device", "cpu"))

    if base_mgr.checkpoint_exists(base_ckpt_name):
        logger.info(
            "[Pareto] Reusing existing FP32 baseline checkpoint: %s",
            base_mgr.checkpoint_path(base_ckpt_name),
        )
        ckpt = base_mgr.load_checkpoint(base_ckpt_name, map_location=device)
        model = load_model_from_checkpoint(ckpt, device=device)
        profile = profile_model(model, input_shape=data_bundle.input_shape)
        if base_mgr.metrics_exists(base_metrics_name):
            metrics = base_mgr.load_verified_stage_metrics(
                base_metrics_name,
                stage="train_base",
                checkpoint_filename=base_ckpt_name,
                checkpoint_payload=ckpt,
            )
        else:
            test_eval = evaluate_classifier(model, data_bundle.test_loader, device=device)
            metrics = {
                "stage": "train_base",
                "arch_config": model.export_architecture_config(),
                "test_accuracy": float(test_eval["accuracy"]),
                "test_loss": float(test_eval["loss"]),
                "total_params": profile.total_params,
                "total_macs": profile.total_macs,
                "weight_kb_fp32": profile.weight_kb_fp32,
                "peak_sram_kb_fp32": profile.peak_sram_kb_fp32,
                "disk_size_kb": base_mgr.checkpoint_path(base_ckpt_name).stat().st_size / 1024.0,
            }
        return {
            "channels": list(model.export_architecture_config()["conv_channels"]),
            "params": int(profile.total_params),
            "macs": int(profile.total_macs),
            "disk_size_kb": round(
                float(
                    metrics.get(
                        "disk_size_kb",
                        base_mgr.checkpoint_path(base_ckpt_name).stat().st_size / 1024.0,
                    )
                ),
                2,
            ),
            "weight_kb_fp32": round(float(profile.weight_kb_fp32), 2),
            "peak_sram_fp32_kb": round(float(profile.peak_sram_kb_fp32), 2),
            "peak_sram_int8_kb": round(float(profile.peak_sram_kb_int8), 2),
            "test_accuracy_pct": round(100.0 * float(metrics["test_accuracy"]), 2),
        }

    logger.info("[Pareto] Baseline checkpoint missing; running Stage 0 once...")
    base_metrics = stage0.run(cfg, base_mgr, data_bundle=data_bundle)
    return {
        "channels": list(base_metrics["arch_config"]["conv_channels"]),
        "params": int(base_metrics["total_params"]),
        "macs": int(base_metrics["total_macs"]),
        "disk_size_kb": round(float(base_metrics["disk_size_kb"]), 2),
        "weight_kb_fp32": round(float(base_metrics["weight_kb_fp32"]), 2),
        "peak_sram_fp32_kb": round(float(base_metrics["peak_sram_kb_fp32"]), 2),
        "peak_sram_int8_kb": round(float(base_metrics["peak_sram_kb_int8"]), 2),
        "test_accuracy_pct": round(100.0 * float(base_metrics["test_accuracy"]), 2),
    }


def plot_pareto_frontier(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render a 2-panel Pareto frontier figure comparing accuracy vs MACs, Flash/ONNX, and SRAM.

    Panels:
        - Left: INT8 QAT Test Accuracy (%) and Retrained FP32 Accuracy (%) vs.
          Compute (kMACs, log scale), annotated with pruning ratio and channel widths.
        - Right: INT8 QAT Test Accuracy (%) vs. deployed artifact size (``.tflite`` or
          INT8 QDQ ``.onnx`` KB) on bottom axis and Peak INT8 SRAM/Memory (KB) on top axis.
    """
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    baseline = report["baseline_fp32"]
    raw_points = report["points"]
    if not raw_points:
        raise ValueError("Cannot plot Pareto frontier with empty sweep points")

    target_lower = str(report.get("target", "esp32")).lower()
    is_gpu_sbc = target_lower == "gpu_sbc"

    # Sort ascending by MACs so curve connects leftmost (heaviest pruning) to rightmost
    points = sorted(raw_points, key=lambda p: p["macs"])

    ratios_pct = [round(100.0 * p["target_ratio"]) for p in points]
    kmacs = [p["macs"] / 1000.0 for p in points]
    flash_kb = [
        float(p.get("deployed_size_kb", p.get("int8_tflite_flash_kb", p.get("onnx_int8_qdq_kb", 0.0))))
        for p in points
    ]
    sram_kb = [p["peak_sram_int8_kb"] for p in points]
    retrained_acc = [p["retrained_fp32_acc_pct"] for p in points]
    int8_acc = [p["int8_qat_acc_pct"] for p in points]
    channels_lbl = [f"[{','.join(str(c) for c in p['channels'])}]" for p in points]

    base_acc = float(baseline["test_accuracy_pct"])
    base_kmacs = float(baseline["macs"]) / 1000.0
    base_ch = f"[{','.join(str(c) for c in baseline['channels'])}]"

    all_accs = [*int8_acc, *retrained_acc, base_acc]
    min_acc = min(all_accs)
    max_acc = max(all_accs)
    span = max(max_acc - min_acc, 1.0)
    y_min = max(0.0, min_acc - max(1.8, 0.35 * span))
    y_max = min(101.5, max(100.55, max_acc + max(0.75, 0.20 * span)))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )

    fig, (ax_mac, ax_mem) = plt.subplots(
        1, 2, figsize=(14.2, 6.0), dpi=300, facecolor="white"
    )
    fig.subplots_adjust(wspace=0.23, top=0.80, bottom=0.14, left=0.06, right=0.97)

    # --- Left Panel: Test Accuracy (%) vs Compute (kMACs, log scale) ---
    ax_mac.plot(
        kmacs,
        retrained_acc,
        linestyle="--",
        marker="^",
        markersize=6.5,
        linewidth=1.5,
        color="#64748b",
        alpha=0.85,
        label="Retrained FP32 Acc (%)",
        zorder=2,
    )
    ax_mac.plot(
        kmacs,
        int8_acc,
        linestyle="-",
        marker="o",
        markersize=7.5,
        linewidth=2.3,
        color="#2563eb",
        label="INT8 QAT Acc (%)",
        zorder=4,
    )
    ax_mac.scatter(
        [base_kmacs],
        [base_acc],
        marker="*",
        s=170,
        color="#dc2626",
        zorder=5,
        label=f"FP32 Base ({base_acc:.2f}% @ {base_kmacs:.0f}k MACs)",
    )
    ax_mac.axhline(
        base_acc,
        linestyle=":",
        linewidth=1.3,
        color="#dc2626",
        alpha=0.7,
        zorder=1,
    )
    ax_mac.annotate(
        f"Base {base_ch}\n({base_acc:.2f}%)",
        xy=(base_kmacs, base_acc),
        xytext=(-14, -32),
        textcoords="offset points",
        fontsize=8.2,
        color="#991b1b",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#fecaca", alpha=0.95),
        arrowprops=dict(arrowstyle="-", color="#dc2626", lw=0.8),
    )

    mac_offsets = [(0, 34), (0, -42), (4, 30), (-10, 28)]
    for idx, (x_val, y_val, r_pct, ch_str) in enumerate(
        zip(kmacs, int8_acc, ratios_pct, channels_lbl)
    ):
        dx, dy = mac_offsets[idx % len(mac_offsets)]
        ha = "left" if dx >= 15 else ("right" if dx <= -10 else "center")
        ax_mac.annotate(
            f"{r_pct}% {ch_str}\n({y_val:.2f}%)",
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            color="#0f172a",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1", alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.85),
        )

    ax_mac.set_xscale("log")
    x_min_mac = min(kmacs) * 0.62
    x_max_mac = max(base_kmacs, max(kmacs)) * 1.45
    ax_mac.set_xlim(x_min_mac, x_max_mac)
    candidate_ticks = [15, 20, 30, 40, 70, 100, 200, 400, 700, 1000, 1500, 2500, 4000]
    ticks = [t for t in candidate_ticks if x_min_mac <= t <= x_max_mac]
    if ticks:
        ax_mac.set_xticks(ticks)
    ax_mac.xaxis.set_major_formatter(ScalarFormatter())
    ax_mac.xaxis.set_minor_formatter(NullFormatter())

    ax_mac.set_title("Accuracy vs. Compute (kMACs, Log Scale)", pad=18)
    ax_mac.set_xlabel("Compute per Sample (kMACs)" if is_gpu_sbc else "Compute per Window (kMACs)")
    ax_mac.set_ylabel("Test Accuracy (%)")
    ax_mac.set_ylim(y_min, y_max)
    ax_mac.grid(True, which="major", linestyle="--", alpha=0.38, color="#94a3b8")
    ax_mac.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.95)

    # --- Right Panel: Test Accuracy (%) vs Deployed INT8 Size (KB) & Peak INT8 Memory (KB) ---
    size_legend = "INT8 QDQ (.onnx KB)" if is_gpu_sbc else "INT8 Flash (.tflite KB)"
    mem_legend = "Peak INT8 Mem (KB)" if is_gpu_sbc else "Peak INT8 SRAM (KB)"
    ax_mem.plot(
        flash_kb,
        int8_acc,
        linestyle="-",
        marker="o",
        markersize=7.5,
        linewidth=2.3,
        color="#1d4ed8",
        label=size_legend,
        zorder=4,
    )
    ax_mem.axhline(
        base_acc,
        linestyle=":",
        linewidth=1.3,
        color="#dc2626",
        alpha=0.7,
        label=f"FP32 Base Acc ({base_acc:.2f}%)",
        zorder=1,
    )

    ax_sram = ax_mem.twiny()
    ax_sram.plot(
        sram_kb,
        int8_acc,
        linestyle="--",
        marker="s",
        markersize=6.8,
        linewidth=1.9,
        color="#0f766e",
        label=mem_legend,
        zorder=3,
    )

    size_short = "ONNX" if is_gpu_sbc else "Flash"
    mem_short = "Mem" if is_gpu_sbc else "SRAM"
    mem_offsets = [(14, -42), (-6, 36), (34, -22), (-24, -38)]
    for idx, (f_kb, s_kb, y_val, r_pct, ch_str) in enumerate(
        zip(flash_kb, sram_kb, int8_acc, ratios_pct, channels_lbl)
    ):
        dx, dy = mem_offsets[idx % len(mem_offsets)]
        ha = "left" if dx >= 12 else ("right" if dx <= -12 else "center")
        ax_mem.annotate(
            f"{r_pct}% {ch_str}\n{f_kb:.2f} KB {size_short} | {s_kb:.2f} KB {mem_short}",
            xy=(f_kb, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.1,
            color="#0f172a",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1", alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.85),
        )

    ax_mem.set_xlabel(
        "INT8 QDQ ONNX Size (KB)" if is_gpu_sbc else "INT8 .tflite Flash Size (KB)  [ESP32 Budget: 256 KB]",
        color="#1d4ed8",
    )
    ax_sram.set_xlabel(
        "Peak INT8 Activation Memory (KB)" if is_gpu_sbc else "Peak INT8 SRAM Arena (KB)  [ESP32 Budget: 64 KB]",
        color="#0f766e",
        labelpad=8,
    )
    ax_mem.set_ylabel("Test Accuracy (%)")
    ax_mem.tick_params(axis="x", colors="#1d4ed8")
    ax_sram.tick_params(axis="x", colors="#0f766e")

    f_span = max(max(flash_kb) - min(flash_kb), 1.0)
    s_span = max(max(sram_kb) - min(sram_kb), 0.25)
    ax_mem.set_xlim(max(0.5, min(flash_kb) - 0.22 * f_span), max(flash_kb) + 0.20 * f_span)
    ax_sram.set_xlim(max(0.2, min(sram_kb) - 0.28 * s_span), max(sram_kb) + 0.22 * s_span)
    ax_mem.set_ylim(y_min, y_max)
    ax_mem.grid(True, linestyle="--", alpha=0.38, color="#94a3b8")

    h1, l1 = ax_mem.get_legend_handles_labels()
    h2, l2 = ax_sram.get_legend_handles_labels()
    ax_mem.legend(
        h1 + h2, l1 + l2, loc="lower right", fontsize=8.4, frameon=True, framealpha=0.95
    )

    target_name = report.get("target", "esp32").upper()
    model_title = "EdgeVisionNet" if is_gpu_sbc else "IMUNet"
    fig.suptitle(
        f"{model_title} Compression Stress-Test: Structured Pruning + INT8 QAT Pareto Frontier ({target_name})",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    with atomic_output_path(out_path) as tmp_plot:
        fig.savefig(tmp_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("[Pareto] Saved Pareto frontier plot to %s", out_path)
    return out_path


def run_pareto_sweep(
    cfg: dict[str, Any],
    ratios: Sequence[float] = DEFAULT_SWEEP_RATIOS,
    round_to: int = 2,
    min_channels: int = 4,
    plot_path: str | Path | None = Path("docs/assets/pareto_frontier.png"),
) -> dict[str, Any]:
    """Execute the multi-ratio compression stress-test sweep and build reports.

    Args:
        cfg: Validated pipeline configuration dictionary.
        ratios: Sequence of structured pruning ratios in ``(0.0, 0.95)``.
        round_to: Channel alignment rounding step for pruned Conv1d blocks.
        min_channels: Floor preventing any Conv1d layer from collapsing to zero.
        plot_path: Optional output image path for the 2-panel Pareto chart.

    Returns:
        Structured Pareto sweep report dictionary.
    """
    if not ratios:
        raise ValueError("ratios must contain at least one pruning ratio")

    target_name = str(cfg.get("target", {}).get("name", "esp32"))
    if target_name not in {"esp32", "gpu_sbc"}:
        raise ValueError(
            f"Unsupported Pareto sweep target '{target_name}' (expected 'esp32' or 'gpu_sbc')."
        )
    validate_config(cfg)
    is_gpu_sbc = target_name == "gpu_sbc"

    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))
    set_deterministic_seed(seed=seed, deterministic=deterministic)

    exp_name = str(exp_cfg["name"])
    artifacts_root = Path(exp_cfg.get("artifacts_dir", "artifacts"))
    base_mgr = StageArtifactManager(exp_name, artifacts_root=artifacts_root)
    data_bundle = build_dataloaders(cfg)

    base_mgr.bind_run(cfg, data_bundle)
    baseline_fp32 = _ensure_baseline_checkpoint(cfg, base_mgr, data_bundle)

    base_ckpt_name = str(cfg["stages"]["train_base"]["checkpoint_name"])
    base_metrics_name = str(cfg["stages"]["train_base"]["metrics_name"])
    base_ckpt_src = base_mgr.checkpoint_path(base_ckpt_name)
    base_metrics_src = base_mgr.metrics_path(base_metrics_name)

    points: list[dict[str, Any]] = []

    for ratio in ratios:
        ratio_val = float(ratio)
        pct_tag = int(round(ratio_val * 100))
        sub_exp = f"{exp_name}/pareto_runs/ratio_{pct_tag:02d}"
        run_mgr = StageArtifactManager(sub_exp, artifacts_root=artifacts_root)

        # Seed the isolated sweep directory with the reused baseline checkpoint
        shutil.copy2(base_ckpt_src, run_mgr.checkpoint_path(base_ckpt_name))
        if base_metrics_src.is_file():
            shutil.copy2(base_metrics_src, run_mgr.metrics_path(base_metrics_name))

        run_cfg = copy.deepcopy(cfg)
        run_cfg["stages"]["train_base"]["enabled"] = False
        run_cfg["stages"]["prune"]["enabled"] = True
        run_cfg["stages"]["prune"]["target_ratio"] = ratio_val
        run_cfg["stages"]["prune"]["round_to"] = int(round_to)
        run_cfg["stages"]["prune"]["min_channels"] = int(min_channels)
        run_cfg["stages"]["retrain"]["enabled"] = True
        run_cfg["stages"]["quantize_qat"]["enabled"] = True
        run_cfg["stages"]["export_edge"]["enabled"] = True

        logger.info(
            "=== [Pareto Sweep:%s] ratio=%.2f (round_to=%d, min_channels=%d) ===",
            target_name,
            ratio_val,
            round_to,
            min_channels,
        )
        prune_m = stage1.run(run_cfg, run_mgr, data_bundle=data_bundle)
        retrain_m = stage2.run(run_cfg, run_mgr, data_bundle=data_bundle)
        quant_m = stage3.run(run_cfg, run_mgr, data_bundle=data_bundle)
        export_m = stage4.run(run_cfg, run_mgr, data_bundle=data_bundle)

        point: dict[str, Any] = {
            "target_ratio": ratio_val,
            "channels": list(prune_m["after_channels"]),
            "params": int(quant_m["total_params"]),
            "macs": int(quant_m["total_macs"]),
            "param_reduction_pct": round(float(prune_m["param_reduction_pct"]), 2),
            "mac_reduction_pct": round(float(prune_m["mac_reduction_pct"]), 2),
            "peak_sram_int8_kb": round(float(quant_m["peak_sram_kb_int8"]), 2),
            "pruned_only_acc_pct": round(100.0 * float(prune_m["test_accuracy"]), 2),
            "retrained_fp32_acc_pct": round(
                100.0 * float(retrain_m["test_accuracy"]), 2
            ),
            "int8_qat_acc_pct": round(100.0 * float(quant_m["test_accuracy"]), 2),
            "ptq_scale_inflation_ratio": round(
                float(quant_m["ptq_comparison"]["scale_inflation_ratio"]), 3
            ),
            "run_dir": str(run_mgr.experiment_dir),
        }
        if is_gpu_sbc:
            qdq_kb = round(float(export_m["onnx_int8_qdq"]["onnx_size_kb"]), 2)
            point["onnx_fp32_kb"] = round(float(export_m["onnx_fp32"]["onnx_size_kb"]), 2)
            point["onnx_fp16_kb"] = round(
                float(export_m.get("onnx_fp16", {}).get("onnx_size_kb", 0.0)), 2
            )
            point["onnx_int8_qdq_kb"] = qdq_kb
            point["deployed_size_kb"] = qdq_kb
        else:
            tflite_kb = round(float(export_m["tflite"]["tflite_size_kb"]), 2)
            point["int8_tflite_flash_kb"] = tflite_kb
            point["int8_c_array_bytes"] = int(export_m["c_array"]["c_array_bytes"])
            point["deployed_size_kb"] = tflite_kb
        points.append(point)

    size_header = "ONNX INT8 (KB)" if is_gpu_sbc else "Flash (KB)"
    mem_header = "Peak Mem (KB)" if is_gpu_sbc else "Peak SRAM (KB)"
    headers = [
        "Prune Ratio",
        "Channels",
        "Params",
        "MACs",
        size_header,
        mem_header,
        "Pruned Acc (%)",
        "Retrained FP32 (%)",
        "INT8 QAT (%)",
    ]
    rows: list[list[Any]] = [
        [
            "0% (FP32 Base)",
            str(baseline_fp32["channels"]),
            f"{baseline_fp32['params']:,}",
            f"{baseline_fp32['macs']:,}",
            f"{baseline_fp32['disk_size_kb']:.2f} (.pth)",
            f"{baseline_fp32['peak_sram_fp32_kb']:.2f} (FP32)",
            f"{baseline_fp32['test_accuracy_pct']:.2f}",
            "—",
            "—",
        ]
    ]
    size_suffix = "(qdq.onnx)" if is_gpu_sbc else "(.tflite)"
    for p in points:
        rows.append(
            [
                f"{round(100.0 * p['target_ratio'])}%",
                str(p["channels"]),
                f"{p['params']:,}",
                f"{p['macs']:,}",
                f"{p['deployed_size_kb']:.2f} {size_suffix}",
                f"{p['peak_sram_int8_kb']:.2f} (INT8)",
                f"{p['pruned_only_acc_pct']:.2f}",
                f"{p['retrained_fp32_acc_pct']:.2f}",
                f"{p['int8_qat_acc_pct']:.2f}",
            ]
        )

    markdown_table = tabulate(rows, headers=headers, tablefmt="github")
    report: dict[str, Any] = {
        "experiment": exp_name,
        "target": target_name,
        "round_to": int(round_to),
        "min_channels": int(min_channels),
        "baseline_fp32": baseline_fp32,
        "points": points,
        "markdown_table": markdown_table,
    }

    if plot_path is not None:
        saved_plot = plot_pareto_frontier(report, plot_path)
        report["plot_path"] = str(saved_plot)

    base_mgr.save_metrics("pareto_sweep.json", report)
    md_path = base_mgr.experiment_dir / "pareto_table.md"
    atomic_write_text(
        md_path,
        f"# Pareto Compression Sweep — `{exp_name}` ({cfg['target']['name']})\n\n"
        f"{markdown_table}\n",
        encoding="utf-8",
    )

    print(f"\n{markdown_table}\n")
    logger.info(
        "[Pareto] Saved pareto_sweep.json and pareto_table.md in %s",
        base_mgr.experiment_dir,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the Pareto pruning and quantization sweep."""
    parser = argparse.ArgumentParser(
        description="Run pruning & quantization Pareto stress-test sweep."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config (e.g., configs/imu_esp32.yaml).",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_SWEEP_RATIOS),
        help="Structured channel pruning ratios to sweep.",
    )
    parser.add_argument(
        "--round-to",
        type=int,
        default=2,
        help="Channel rounding multiple during sweep pruning (default: 2).",
    )
    parser.add_argument(
        "--min-channels",
        type=int,
        default=4,
        help="Minimum surviving output channels per Conv1d block (default: 4).",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("docs/assets/pareto_frontier.png"),
        help="Output PNG path for the 2-panel Pareto frontier plot.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    validate_config(cfg)
    run_pareto_sweep(
        cfg=cfg,
        ratios=args.ratios,
        round_to=args.round_to,
        min_channels=args.min_channels,
        plot_path=args.plot_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
