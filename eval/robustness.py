"""Deterministic sensor-noise (IMU) and radiometric (vision) robustness evaluation.

Applies physical-domain perturbations strictly to raw (unstandardized) held-out test
inputs before re-applying the frozen train-fitted standardizer, ensuring realistic
MEMS IMU disturbances and optical satellite radiometric shifts without data leakage.

Example:
    python -m eval.robustness --config configs/imu_esp32_uci_har.yaml \
        --experiment-dir artifacts/imu_esp32_uci_har_v1 \
        --plot-out docs/assets/robustness_uci_har.png
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import build_dataloaders
from eval.benchmark import compute_classification_metrics
from eval.statistics import summarize_metric
from utils.artifacts import (
    StageArtifactManager,
    atomic_output_path,
    atomic_write_json,
    atomic_write_text,
)
from utils.config import load_config, validate_config
from utils.training import load_model_from_checkpoint

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGE3_MOD = importlib.import_module("stages.3_quantize_qat")

DEFAULT_IMU_PERTURBATIONS: dict[str, list[float]] = {
    "gaussian_noise": [0.10, 0.25, 0.50],
    "bias_drift": [0.15, 0.35, 0.60],
    "axis_scale": [0.10, 0.20, 0.35],
    "mounting_rotation": [5.0, 15.0, 30.0],
    "transient_spikes": [1.0, 3.0, 6.0],
    "sample_dropout": [0.05, 0.15, 0.30],
}

DEFAULT_VISION_PERTURBATIONS: dict[str, list[float]] = {
    "brightness_shift": [0.05, 0.12, 0.22],
    "contrast_haze": [0.15, 0.35, 0.55],
    "gamma_shift": [0.70, 1.40, 1.90],
    "radiometric_noise": [0.02, 0.05, 0.10],
    "channel_gain": [0.08, 0.18, 0.30],
    "hot_pixels": [0.002, 0.010, 0.025],
}


def _random_so3_rotation(angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a right-handed 3D rotation matrix (``det = +1``) of exact angle ``angle_deg``."""
    axis = rng.normal(size=3).astype(np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        axis /= norm
    theta = math.radians(float(angle_deg))
    ux, uy, uz = axis.tolist()
    k_mat = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    rot = eye + math.sin(theta) * k_mat + (1.0 - math.cos(theta)) * (k_mat @ k_mat)
    return rot.astype(np.float32)


def apply_imu_perturbation(
    x_raw: np.ndarray,
    kind: str,
    severity: float,
    *,
    channel_std: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Apply a realistic physical MEMS IMU perturbation to raw ``(N, 6, T)`` windows.

    Args:
        x_raw: Raw (unstandardized) IMU tensor of shape ``(N, C, T)`` float32.
        kind: One of ``clean``, ``gaussian_noise``, ``bias_drift``, ``axis_scale``,
            ``mounting_rotation``, ``transient_spikes``, ``sample_dropout``.
        severity: Non-negative perturbation magnitude (units depend on ``kind``).
        channel_std: Training per-channel standard deviation of shape ``(C,)``.
        seed: Deterministic RNG seed for reproducible noise realizations.
    """
    if x_raw.ndim != 3:
        raise ValueError(f"Expected 3D IMU array (N, C, T), got {x_raw.shape}")
    out = np.array(x_raw, dtype=np.float32, copy=True)
    if kind == "clean" or severity == 0.0:
        return out

    n, c, t_len = out.shape
    ch_scale = np.maximum(np.asarray(channel_std, dtype=np.float32).reshape(1, c, 1), 1e-6)
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    if kind == "gaussian_noise":
        out += rng.normal(0.0, float(severity), size=out.shape).astype(np.float32) * ch_scale
    elif kind == "bias_drift":
        const_off = rng.normal(0.0, float(severity), size=(n, c, 1)).astype(np.float32)
        ramp_slope = rng.normal(0.0, 0.5 * float(severity), size=(n, c, 1)).astype(np.float32)
        t_ramp = np.linspace(-0.5, 0.5, t_len, dtype=np.float32).reshape(1, 1, t_len)
        out += (const_off + ramp_slope * t_ramp) * ch_scale
    elif kind == "axis_scale":
        s = float(severity)
        gains = rng.uniform(max(0.1, 1.0 - s), 1.0 + s, size=(n, c, 1)).astype(np.float32)
        out *= gains
    elif kind == "mounting_rotation":
        if c != 6:
            raise ValueError(f"mounting_rotation requires 6-axis IMU (accel+gyro), got C={c}")
        for i in range(n):
            rot = _random_so3_rotation(float(severity), rng)
            out[i, :3, :] = rot @ out[i, :3, :]
            out[i, 3:, :] = rot @ out[i, 3:, :]
    elif kind == "transient_spikes":
        n_spikes = max(1, int(round(float(severity))))
        for i in range(n):
            for _ in range(n_spikes):
                ch = int(rng.integers(0, c))
                t_idx = int(rng.integers(0, t_len))
                sign = float(rng.choice([-1.0, 1.0]))
                out[i, ch, t_idx] += sign * 5.0 * float(ch_scale[0, ch, 0])
    elif kind == "sample_dropout":
        prob = min(max(float(severity), 0.0), 0.95)
        mask = rng.random(size=(n, t_len)) < prob
        for i in range(n):
            for t_idx in range(1, t_len):
                if mask[i, t_idx]:
                    out[i, :, t_idx] = out[i, :, t_idx - 1]
            if mask[i, 0]:
                out[i, :, 0] = 0.0
    else:
        raise ValueError(f"Unsupported IMU perturbation kind: {kind!r}")

    return out


def apply_vision_perturbation(
    x_raw: np.ndarray,
    kind: str,
    severity: float,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Apply a realistic optical radiometric perturbation to ``[0, 1]`` RGB images ``(N, C, H, W)``.

    Args:
        x_raw: Raw (unstandardized) RGB images in ``[0, 1]`` of shape ``(N, C, H, W)``.
        kind: One of ``clean``, ``brightness_shift``, ``contrast_haze``, ``gamma_shift``,
            ``radiometric_noise``, ``channel_gain``, ``hot_pixels``.
        severity: Perturbation parameter (gamma factor for ``gamma_shift``, magnitude otherwise).
        seed: Deterministic RNG seed.
    """
    if x_raw.ndim != 4:
        raise ValueError(f"Expected 4D image array (N, C, H, W), got {x_raw.shape}")
    out = np.clip(np.array(x_raw, dtype=np.float32, copy=True), 0.0, 1.0)
    if kind == "clean":
        return out

    n, c, h, w = out.shape
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    if kind == "brightness_shift":
        if severity == 0.0:
            return out
        signs = rng.choice([-1.0, 1.0], size=(n, 1, 1, 1)).astype(np.float32)
        out = out + signs * float(severity)
    elif kind == "contrast_haze":
        s = min(max(float(severity), 0.0), 0.95)
        # Atmospheric scattering compresses dynamic range and adds an additive veil.
        out = (1.0 - s) * out + 0.5 * s + 0.25 * s
    elif kind == "gamma_shift":
        gamma = float(severity)
        if gamma <= 0.0:
            raise ValueError(f"gamma_shift severity must be > 0, got {gamma}")
        out = np.power(np.clip(out, 1e-6, 1.0), gamma, dtype=np.float32)
    elif kind == "radiometric_noise":
        if severity > 0.0:
            out = out + rng.normal(0.0, float(severity), size=out.shape).astype(np.float32)
    elif kind == "channel_gain":
        s = float(severity)
        gains = rng.uniform(max(0.1, 1.0 - s), 1.0 + s, size=(n, c, 1, 1)).astype(np.float32)
        out = out * gains
    elif kind == "hot_pixels":
        frac = min(max(float(severity), 0.0), 0.5)
        if frac > 0.0:
            mask = rng.random(size=(n, c, h, w)) < frac
            vals = rng.choice([0.0, 1.0], size=(n, c, h, w)).astype(np.float32)
            out = np.where(mask, vals, out)
    else:
        raise ValueError(f"Unsupported vision perturbation kind: {kind!r}")

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _unstandardize_tensor(x_norm: np.ndarray, standardizer: Any | None) -> np.ndarray:
    """Invert per-channel z-score standardization cleanly back to raw physical units."""
    arr = np.asarray(x_norm, dtype=np.float32)
    if standardizer is None:
        return arr.copy()
    mean = np.asarray(standardizer.mean, dtype=np.float32)
    std = np.asarray(standardizer.std, dtype=np.float32)
    if arr.ndim == 3:
        return (arr * std.reshape(1, -1, 1) + mean.reshape(1, -1, 1)).astype(np.float32)
    if arr.ndim == 4:
        return (arr * std.reshape(1, -1, 1, 1) + mean.reshape(1, -1, 1, 1)).astype(np.float32)
    raise ValueError(f"Unsupported tensor rank for unstandardization: {arr.shape}")


def _standardize_tensor(x_raw: np.ndarray, standardizer: Any | None) -> np.ndarray:
    """Apply frozen train-fitted standardizer to perturbed raw inputs."""
    if standardizer is None:
        return np.asarray(x_raw, dtype=np.float32)
    return standardizer.transform(np.asarray(x_raw, dtype=np.float32))


@torch.no_grad()
def _eval_pytorch_numpy(
    model: torch.nn.Module,
    x_norm: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int,
    class_names: Sequence[str],
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate a PyTorch FP32 or INT8 model on standardized NumPy arrays."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_true)),
        batch_size=batch_size,
        shuffle=False,
    )
    preds: list[int] = []
    for xb, _ in loader:
        logits = model(xb.to("cpu"))
        preds.extend(int(v) for v in logits.argmax(dim=1).tolist())
    return compute_classification_metrics(
        y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
    )


def _eval_litert_numpy(
    tflite_path: Path,
    x_norm: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int,
    class_names: Sequence[str],
) -> dict[str, Any] | None:
    """Evaluate exported INT8 TFLite FlatBuffer via ``ai-edge-litert`` when installed."""
    if not tflite_path.is_file() or importlib.util.find_spec("ai_edge_litert") is None:
        return None
    from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_s, in_zp = in_det["quantization"]

    windows = np.transpose(x_norm, (0, 2, 1))
    xq = np.clip(np.rint(windows / float(in_s)) + int(in_zp), -128, 127).astype(np.int8)
    preds: list[int] = []
    for win in xq:
        interp.set_tensor(in_det["index"], np.ascontiguousarray(win[None, None, :, :]))
        interp.invoke()
        out_q = interp.get_tensor(out_det["index"]).reshape(-1)
        preds.append(int(np.argmax(out_q)))
    return compute_classification_metrics(
        y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
    )


def _eval_ort_numpy(
    onnx_path: Path,
    x_norm: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int,
    class_names: Sequence[str],
    fp16: bool = False,
) -> dict[str, Any] | None:
    """Evaluate exported static-batch ONNX graph under ONNX Runtime CPU."""
    if not onnx_path.is_file():
        return None
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    dtype = np.float16 if fp16 else np.float32
    preds: list[int] = []
    for i in range(x_norm.shape[0]):
        arr = np.ascontiguousarray(x_norm[i : i + 1], dtype=dtype)
        logits = session.run(None, {in_name: arr})[0]
        preds.append(int(np.argmax(logits, axis=1)[0]))
    return compute_classification_metrics(
        y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
    )


def _load_models_from_dir(
    cfg: dict[str, Any],
    exp_dir: Path,
) -> dict[str, tuple[str, Any]]:
    """Load available FP32 Base, Retrained FP32, INT8 QAT, and exported runtime evaluators."""
    target = str(cfg["target"]["name"]).lower()
    evaluators: dict[str, tuple[str, Any]] = {}

    def _find_ckpt(filename: str, alt_subdir: str | None = None) -> Path | None:
        direct = exp_dir / filename
        if direct.is_file():
            return direct
        if alt_subdir is not None:
            alt = exp_dir / alt_subdir / filename
            if alt.is_file():
                return alt
        return None

    base_p = _find_ckpt("base_fp32.pth", "00_base_fp32")
    if base_p is not None:
        mgr = StageArtifactManager(base_p.parent.name, artifacts_root=base_p.parent.parent)
        ckpt = mgr.load_checkpoint(base_p.name, map_location="cpu")
        evaluators["FP32 Base"] = ("pytorch", load_model_from_checkpoint(ckpt, device="cpu"))

    retrain_p = _find_ckpt("retrained_model.pth", "03_retrain_kd")
    if retrain_p is not None:
        mgr = StageArtifactManager(retrain_p.parent.name, artifacts_root=retrain_p.parent.parent)
        ckpt = mgr.load_checkpoint(retrain_p.name, map_location="cpu")
        evaluators["Retrained (CE+KD)"] = ("pytorch", load_model_from_checkpoint(ckpt, device="cpu"))

    qat_p = _find_ckpt("quantized_qat.pth", "06_qat_int8")
    if qat_p is not None:
        mgr = StageArtifactManager(qat_p.parent.name, artifacts_root=qat_p.parent.parent)
        ckpt = mgr.load_checkpoint(qat_p.name, map_location="cpu")
        evaluators["INT8 QAT (PyTorch)"] = (
            "pytorch",
            STAGE3_MOD.load_quantized_model_from_checkpoint(ckpt),
        )

    if target == "esp32":
        tfl_p = _find_ckpt("model_int8.tflite", "06_qat_int8")
        if tfl_p is not None and importlib.util.find_spec("ai_edge_litert") is not None:
            evaluators["LiteRT INT8 (.tflite)"] = ("litert", tfl_p)
    else:
        fp16_p = _find_ckpt("model_fp16.onnx", "06_qat_int8")
        if fp16_p is not None:
            evaluators["ONNX FP16 (ORT)"] = ("ort_fp16", fp16_p)
        qdq_p = _find_ckpt("model_int8_qdq.onnx", "06_qat_int8")
        if qdq_p is not None:
            evaluators["ONNX INT8 QDQ (ORT)"] = ("ort_qdq", qdq_p)

    if not evaluators:
        raise FileNotFoundError(f"No supported checkpoints or exports found under {exp_dir}")
    return evaluators


def run_robustness_suite(
    cfg: dict[str, Any],
    *,
    experiment_dirs: Sequence[Path],
    output_dir: Path,
    perturbations: dict[str, Sequence[float]] | None = None,
    seed: int = 42,
    max_samples: int | None = None,
    data_bundle: Any | None = None,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate models across realistic sensor or radiometric perturbations (single or multi-seed)."""
    validate_config(cfg)
    target = str(cfg["target"]["name"]).lower()
    bundle = data_bundle or build_dataloaders(cfg)
    test_ds = bundle.datasets["test"]
    class_names = list(bundle.class_names)
    num_classes = len(class_names)

    x_test_norm = test_ds.x.detach().cpu().numpy()
    y_test = test_ds.y.detach().cpu().numpy()
    if max_samples is not None and max_samples < len(y_test):
        x_test_norm = x_test_norm[: int(max_samples)]
        y_test = y_test[: int(max_samples)]

    x_test_raw = _unstandardize_tensor(x_test_norm, bundle.standardizer)
    if bundle.standardizer is not None:
        ch_std = np.asarray(bundle.standardizer.std, dtype=np.float32).reshape(-1)
    else:
        axes = (0, 2) if x_test_raw.ndim == 3 else (0, 2, 3)
        ch_std = np.maximum(x_test_raw.std(axis=axes).astype(np.float32), 1e-6)

    suite = (
        dict(perturbations)
        if perturbations is not None
        else (
            dict(DEFAULT_IMU_PERTURBATIONS)
            if target == "esp32"
            else dict(DEFAULT_VISION_PERTURBATIONS)
        )
    )

    loaded_per_dir = [_load_models_from_dir(cfg, Path(d)) for d in experiment_dirs]
    model_names = list(loaded_per_dir[0].keys())
    for ev_map in loaded_per_dir[1:]:
        model_names = [m for m in model_names if m in ev_map]

    def _eval_one(kind_tag: str, obj: Any, x_eval: np.ndarray) -> dict[str, Any]:
        if kind_tag == "pytorch":
            return _eval_pytorch_numpy(
                obj, x_eval, y_test, num_classes=num_classes, class_names=class_names
            )
        if kind_tag == "litert":
            res = _eval_litert_numpy(
                obj, x_eval, y_test, num_classes=num_classes, class_names=class_names
            )
            assert res is not None
            return res
        res = _eval_ort_numpy(
            obj,
            x_eval,
            y_test,
            num_classes=num_classes,
            class_names=class_names,
            fp16=(kind_tag == "ort_fp16"),
        )
        assert res is not None
        return res

    # Build perturbation schedule starting with clean baseline
    schedule: list[tuple[str, float]] = [("clean", 0.0)]
    for p_kind, severities in suite.items():
        for sev in severities:
            schedule.append((p_kind, float(sev)))

    results: list[dict[str, Any]] = []
    clean_macro_f1_by_model: dict[str, list[float]] = {}

    for step_idx, (p_kind, sev) in enumerate(schedule):
        p_seed = int(seed) + 1009 * (step_idx + 1)
        if target == "esp32":
            x_pert_raw = apply_imu_perturbation(
                x_test_raw, p_kind, sev, channel_std=ch_std, seed=p_seed
            )
        else:
            x_pert_raw = apply_vision_perturbation(x_test_raw, p_kind, sev, seed=p_seed)
        x_pert_norm = _standardize_tensor(x_pert_raw, bundle.standardizer)

        per_model_stats: dict[str, Any] = {}
        for m_name in model_names:
            accs: list[float] = []
            f1s: list[float] = []
            for ev_map in loaded_per_dir:
                kind_tag, obj = ev_map[m_name]
                diag = _eval_one(kind_tag, obj, x_pert_norm)
                accs.append(100.0 * float(diag["accuracy"]))
                f1s.append(100.0 * float(diag["macro_f1"]))
            if p_kind == "clean":
                clean_macro_f1_by_model[m_name] = list(f1s)
            acc_stat = summarize_metric(accs)
            f1_stat = summarize_metric(f1s)
            clean_refs = clean_macro_f1_by_model[m_name]
            retention = [
                (f1_v / max(c_v, 1e-6)) * 100.0 for f1_v, c_v in zip(f1s, clean_refs)
            ]
            ret_stat = summarize_metric(retention)
            per_model_stats[m_name] = {
                "accuracy_pct": acc_stat,
                "macro_f1_pct": f1_stat,
                "macro_f1_retention_pct": ret_stat,
            }

        results.append(
            {
                "perturbation": p_kind,
                "severity": sev,
                "models": per_model_stats,
            }
        )

    # Aggregate mean Macro-F1 across all non-clean perturbations per model
    non_clean = [r for r in results if r["perturbation"] != "clean"]
    overall_perturbed: dict[str, Any] = {}
    for m_name in model_names:
        mean_f1_vals = [r["models"][m_name]["macro_f1_pct"]["mean"] for r in non_clean]
        mean_ret_vals = [r["models"][m_name]["macro_f1_retention_pct"]["mean"] for r in non_clean]
        overall_perturbed[m_name] = {
            "clean_macro_f1_pct": results[0]["models"][m_name]["macro_f1_pct"]["mean"],
            "mean_perturbed_macro_f1_pct": round(float(np.mean(mean_f1_vals)), 4) if mean_f1_vals else 0.0,
            "mean_macro_f1_retention_pct": round(float(np.mean(mean_ret_vals)), 4) if mean_ret_vals else 100.0,
        }

    report: dict[str, Any] = {
        "experiment": str(cfg["experiment"]["name"]),
        "target": target,
        "num_seeds_evaluated": len(experiment_dirs),
        "num_test_samples": int(len(y_test)),
        "perturbation_seed": int(seed),
        "models": model_names,
        "overall_summary": overall_perturbed,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    md = format_robustness_markdown(report)
    atomic_write_json(output_dir / "robustness_report.json", report)
    atomic_write_text(output_dir / "robustness_table.md", md + "\n", encoding="utf-8")

    if plot_path is not None:
        plot_robustness_results(report, Path(plot_path))

    return report


def format_robustness_markdown(report: dict[str, Any]) -> str:
    """Format robustness report into clean Markdown tables."""
    models = report["models"]
    multi = report["num_seeds_evaluated"] > 1
    lines = [
        f"# Perturbation Robustness Evaluation ({report['experiment']})",
        "",
        f"- **Target**: `{report['target']}` | **Evaluated Seeds**: `{report['num_seeds_evaluated']}` | "
        f"**Test Samples**: `{report['num_test_samples']}`",
        "",
        "| Perturbation | Severity | " + " | ".join(f"{m} Macro-F1 (%)" for m in models) + " |",
        "|---|---:|" + "|".join("---:" for _ in models) + "|",
    ]
    for row in report["results"]:
        cells = []
        for m in models:
            st = row["models"][m]["macro_f1_pct"]
            cells.append(f"{st['mean']:.2f} ± {st['std']:.2f}" if multi else f"{st['mean']:.2f}")
        lines.append(
            f"| `{row['perturbation']}` | {row['severity']:.3g} | " + " | ".join(cells) + " |"
        )

    lines.extend(
        [
            "",
            "## Mean Perturbed Robustness Summary",
            "",
            "| Model | Clean Macro-F1 (%) | Mean Perturbed Macro-F1 (%) | Mean Retention (%) |",
            "|---|---:|---:|---:|",
        ]
    )
    for m in models:
        ov = report["overall_summary"][m]
        lines.append(
            f"| {m} | {ov['clean_macro_f1_pct']:.2f} | {ov['mean_perturbed_macro_f1_pct']:.2f} | "
            f"{ov['mean_macro_f1_retention_pct']:.2f}% |"
        )
    return "\n".join(lines)


def plot_robustness_results(report: dict[str, Any], output_path: Path) -> Path:
    """Render perturbation degradation curves across families exclusively from verified results."""
    models = report["models"]
    families = sorted(
        {r["perturbation"] for r in report["results"] if r["perturbation"] != "clean"}
    )
    clean_row = next(r for r in report["results"] if r["perturbation"] == "clean")

    n_fam = len(families)
    ncols = min(3, max(1, n_fam))
    nrows = math.ceil(n_fam / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.8 * nrows), dpi=180, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    palette = ["#1d4ed8", "#059669", "#d97706", "#dc2626", "#7c3aed"]

    for ax_idx, fam in enumerate(families):
        ax = axes_flat[ax_idx]
        fam_rows = [r for r in report["results"] if r["perturbation"] == fam]
        x_labels = ["clean"] + [f"{r['severity']:.3g}" for r in fam_rows]
        x_pos = np.arange(len(x_labels))
        for m_idx, m_name in enumerate(models):
            y_vals = [clean_row["models"][m_name]["macro_f1_pct"]["mean"]] + [
                r["models"][m_name]["macro_f1_pct"]["mean"] for r in fam_rows
            ]
            y_errs = [clean_row["models"][m_name]["macro_f1_pct"]["std"]] + [
                r["models"][m_name]["macro_f1_pct"]["std"] for r in fam_rows
            ]
            color = palette[m_idx % len(palette)]
            ax.plot(x_pos, y_vals, marker="o", linewidth=1.8, color=color, label=m_name)
            if report["num_seeds_evaluated"] > 1:
                y_arr = np.asarray(y_vals, dtype=np.float64)
                e_arr = np.asarray(y_errs, dtype=np.float64)
                ax.fill_between(x_pos, y_arr - e_arr, y_arr + e_arr, color=color, alpha=0.14)
        ax.set_title(fam.replace("_", " ").title(), fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        if ax_idx % ncols == 0:
            ax.set_ylabel("Macro-F1 (%)")

    for extra_ax in axes_flat[n_fam:]:
        extra_ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle(
        f"{report['experiment']} — Perturbation Robustness ({report['num_seeds_evaluated']} seed(s))",
        y=0.995,
        fontsize=12.0,
        fontweight="semibold",
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(len(models), 4),
        fontsize=8.8,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    with atomic_output_path(output_path) as tmp_png:
        fig.savefig(tmp_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the robustness evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Run deterministic IMU sensor-noise or vision radiometric robustness evaluation."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--experiment-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more experiment or seed artifact directories containing checkpoints/exports.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for robustness_report.json and robustness_table.md.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Perturbation RNG seed.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on evaluated held-out test samples.",
    )
    parser.add_argument("--plot-out", type=Path, default=None, help="Optional PNG plot path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_robustness_suite(
        cfg,
        experiment_dirs=args.experiment_dirs,
        output_dir=args.output_dir,
        seed=args.seed,
        max_samples=args.max_samples,
        plot_path=args.plot_out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
