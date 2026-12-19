"""Deterministic sensor-noise (IMU) and radiometric (vision) robustness evaluation.

Raw-domain simulations default to validation. A final panel requires a verified validation freeze.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import build_dataloaders
from deployment.inference import ort_session
from eval.benchmark import compute_classification_metrics
from eval.statistics import adjust_comparisons, paired_comparison, summarize_metric
from utils.artifacts import (
    StageArtifactManager,
    _digest,
    atomic_output_path,
    atomic_write_json,
    atomic_write_text,
    file_sha256,
    split_digest,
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


def _severity(kind, value, *, vision, shape):
    families = (DEFAULT_VISION_PERTURBATIONS, VISION_TRAIN) if vision else (DEFAULT_IMU_PERTURBATIONS, IMU_TRAIN)
    if kind != "clean" and not any(kind in policy for policy in families):
        raise ValueError(f"Unsupported {'vision' if vision else 'IMU'} perturbation kind: {kind!r}")
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int,float,np.integer,np.floating))
            or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid severity")
    s = float(value)
    if ((kind == "clean" and s != 0)
        or (kind in {"sample_dropout","hot_pixels","contrast_haze","brightness_shift"} and s > 1)
        or (kind in {"timing_jitter","axis_scale","contrast","channel_gain"} and s >= 1)
        or (kind == "timing_jitter" and shape[-1] < 2)
        or (kind == "mounting_rotation" and (s > 180 or shape[-2] != 6))
        or (kind == "gamma_shift" and s == 0)
        or (kind == "translation" and (not s.is_integer() or s >= min(shape[-2:])))
        or (kind == "transient_spikes" and (not s.is_integer() or s > math.prod(shape[-2:])))):
        raise ValueError(f"Invalid severity or dimensions for {kind}")
    return s


def _validate_draw(x, seed):
    if (type(seed) is not int or seed < 0 or not x.size or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or np.max(np.abs(x)) > np.finfo(np.float32).max):
        raise ValueError("Invalid perturbation seed or samples")


def stratified_indices(labels, limit, seed, subjects=None):
    """Allocate proportional class quotas, then spread each quota over subjects."""
    labels = np.asarray(labels)
    if (
        labels.ndim != 1
        or not labels.size
        or labels.dtype.kind not in 'iu' or labels.min() < 0
        or type(seed) is not int or seed < 0
        or (limit is not None and (type(limit) is not int or limit < 1))
    ):
        raise ValueError("Invalid sample limit or labels")
    if subjects is not None and (np.shape(subjects) != labels.shape
                                  or np.asarray(subjects).dtype.kind not in "iu"):
        raise ValueError("Unaligned subject IDs")
    if limit is None or limit >= labels.size:
        return np.arange(labels.size)
    rng = np.random.default_rng(seed)
    classes, sizes = np.unique(labels, return_counts=True)
    if limit < len(classes):
        raise ValueError("Sample limit must cover every class")
    targets = sizes * (limit / len(labels))
    quotas = np.maximum(1, targets.astype(int))
    while quotas.sum() != limit:
        direction = 1 if quotas.sum() < limit else -1
        allowed = quotas < sizes if direction > 0 else quotas > 1
        quotas[np.argmax(np.where(allowed, direction * (targets - quotas), -np.inf))] += direction
    ids = []
    for label, count in zip(classes, quotas, strict=True):
        group = np.flatnonzero(labels == label)
        if subjects is None:
            ids.extend(rng.choice(group, count, replace=False))
        else:
            sub = np.asarray(subjects)[group]
            pools = [rng.permutation(group[sub == v]).tolist() for v in np.unique(sub)]
            while count:
                rng.shuffle(pools)
                for pool in pools:
                    if pool and count:
                        ids.append(pool.pop())
                        count -= 1
    return rng.permutation(ids)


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
    _validate_draw(x_raw, seed)
    severity = _severity(kind, severity, vision=False, shape=x_raw.shape)
    out = np.array(x_raw, dtype=np.float32, copy=True)
    n, c, t_len = out.shape
    scale = np.asarray(channel_std)
    if (scale.shape not in ((c,), (c,1)) or scale.dtype.kind not in "iuf"
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid training channel standard deviations")
    ch_scale = scale.reshape(1,c,1)
    if kind == "clean" or severity == 0.0:
        return out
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
        gains = rng.uniform(1.0 - s, 1.0 + s, size=(n, c, 1)).astype(np.float32)
        out *= gains
    elif kind == "mounting_rotation":
        if c != 6:
            raise ValueError(f"mounting_rotation requires 6-axis IMU (accel+gyro), got C={c}")
        for i in range(n):
            rot = _random_so3_rotation(float(severity), rng)
            out[i, :3, :] = rot @ out[i, :3, :]
            out[i, 3:, :] = rot @ out[i, 3:, :]
    elif kind == "transient_spikes":
        # Always draw the full permutation and signs. Higher counts extend a
        # prefix without moving another window's RNG or cancelling a prior hit.
        for i in range(n):
            order = rng.permutation(c * t_len)
            signs = rng.choice([-1.0, 1.0], size=c * t_len)
            hits = order[:int(severity)]
            channels, times = np.divmod(hits, t_len)
            out[i, channels, times] += signs[hits] * 5 * ch_scale[0, channels, 0]
    elif kind == "timing_jitter":
        if not 0 <= severity < 1:
            raise ValueError("Fractional interval jitter must be in [0,1)")
        grid = np.arange(t_len)
        for i in range(n):
            steps = rng.uniform(1 - severity, 1 + severity, t_len - 1)
            times = np.r_[0, steps.cumsum()]
            times *= (t_len - 1) / times[-1]
            for j in range(c):
                out[i, j] = np.interp(times, grid, x_raw[i, j])
    elif kind == "sample_dropout":
        mask = rng.random(size=(n, t_len)) < severity
        out[mask[:, 0], :, 0] = 0.0
        for t_idx in range(1, t_len):
            missing = mask[:, t_idx]
            out[missing, :, t_idx] = out[missing, :, t_idx - 1]
    else:
        raise ValueError(f"Unsupported IMU perturbation kind: {kind!r}")

    if not np.isfinite(out).all():
        raise ValueError("Nonfinite IMU perturbation")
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
    _validate_draw(x_raw, seed)
    severity = _severity(kind, severity, vision=True, shape=x_raw.shape)
    if x_raw.shape[1] != 3:
        raise ValueError("Expected RGB images")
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
    elif kind == "translation":
        pixels = int(severity)
        if not 0 <= pixels < min(h, w):
            raise ValueError("Invalid spatial shift")
        padded = np.pad(out, ((0, 0), (0, 0), (pixels, pixels), (pixels, pixels)), mode="reflect")
        for i, (dy, dx) in enumerate(np.floor(rng.random((n, 2)) * (2 * pixels + 1)).astype(int)):
            out[i] = padded[i, :, dy : dy + h, dx : dx + w]
    elif kind == "contrast":
        center = out.mean((2, 3), keepdims=True)
        out = center + (out - center) * rng.uniform(1 - severity, 1 + severity, (n, 1, 1, 1))
    elif kind == "contrast_haze":
        s = severity
        # Atmospheric scattering compresses dynamic range and adds an additive veil.
        out = (1.0 - s) * out + 0.5 * s + 0.25 * s
    elif kind == "gamma_shift":
        gamma = float(severity)
        if gamma <= 0.0:
            raise ValueError(f"gamma_shift severity must be > 0, got {gamma}")
        out = np.power(out, gamma, dtype=np.float32)
    elif kind == "radiometric_noise":
        if severity > 0.0:
            out = out + rng.normal(0.0, float(severity), size=out.shape).astype(np.float32)
    elif kind == "channel_gain":
        s = float(severity)
        gains = rng.uniform(1.0 - s, 1.0 + s, size=(n, c, 1, 1)).astype(np.float32)
        out = out * gains
    elif kind == "hot_pixels":
        frac = severity
        if frac > 0.0:
            mask = rng.random(size=(n, c, h, w)) < frac
            vals = rng.choice([0.0, 1.0], size=(n, c, h, w)).astype(np.float32)
            out = np.where(mask, vals, out)
    else:
        raise ValueError(f"Unsupported vision perturbation kind: {kind!r}")

    if not np.isfinite(out).all():
        raise ValueError("Nonfinite vision perturbation")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# Mild, single-transform policies. No flips or rotations that exchange synthetic labels.
VISION_TRAIN = {
    "brightness_shift": 0.04,
    "contrast": 0.12,
    "radiometric_noise": 0.015,
    "channel_gain": 0.08,
    "translation": 1,
}
IMU_TRAIN = {
    "bias_drift": 0.1,
    "mounting_rotation": 5,
    "gaussian_noise": 0.08,
    "transient_spikes": 1,
    "axis_scale": 0.08,
    "sample_dropout": 0.03,
    "timing_jitter": 0.1,
}


def perturb_normalized(x, standardizer, kind, severity, seed):
    raw = _unstandardize_tensor(x, standardizer)
    if raw.ndim == 3:
        if standardizer is None:
            raise ValueError("IMU augmentation requires training-fitted channel statistics")
        changed = apply_imu_perturbation(
            raw, kind, severity, channel_std=standardizer.std, seed=seed
        )
    else:
        changed = apply_vision_perturbation(raw, kind, severity, seed=seed)
    return _standardize_tensor(changed, standardizer)


def augment_training_batch(x, standardizer, seed):
    """Use one mild perturbation or identity per training sample."""
    rng = np.random.default_rng(seed)
    policy = IMU_TRAIN if x.ndim == 3 else VISION_TRAIN
    choice = rng.integers(0, len(policy) + 1, len(x))
    output = x.clone()
    for i, (kind, severity) in enumerate(policy.items()):
        selected = np.flatnonzero(choice == i)
        if selected.size:
            values = perturb_normalized(
                x[selected].numpy(), standardizer, kind, severity, int(rng.integers(2**32))
            )
            output[selected] = torch.from_numpy(values)
    return output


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
        if logits.shape != (len(xb), num_classes) or not torch.isfinite(logits).all():
            raise ValueError("Invalid PyTorch classification logits")
        preds.extend(int(v) for v in logits.argmax(dim=1).tolist())
    return dict(
        predictions=preds,
        **compute_classification_metrics(
            y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
        ),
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

    if not math.isfinite(in_s) or in_s <= 0:
        raise ValueError("Invalid LiteRT input scale")
    windows = np.transpose(x_norm, (0, 2, 1))
    xq = np.clip(np.rint(windows / float(in_s)) + int(in_zp), -128, 127).astype(np.int8)
    preds: list[int] = []
    for win in xq:
        interp.set_tensor(in_det["index"], np.ascontiguousarray(win[None, None, :, :]))
        interp.invoke()
        out_q = interp.get_tensor(out_det["index"]).reshape(-1)
        preds.append(int(np.argmax(out_q)))
    return dict(
        predictions=preds,
        **compute_classification_metrics(
            y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
        ),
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
    session = ort_session(str(onnx_path))
    in_name = session.get_inputs()[0].name
    dtype = np.float16 if fp16 else np.float32
    preds: list[int] = []
    for i in range(x_norm.shape[0]):
        arr = np.ascontiguousarray(x_norm[i : i + 1], dtype=dtype)
        logits = session.run(None, {in_name: arr})[0]
        if logits.shape != (1,num_classes) or not np.isfinite(logits).all():
            raise ValueError("Invalid ORT classification logits")
        preds.append(int(np.argmax(logits, axis=1)[0]))
    return dict(
        predictions=preds,
        **compute_classification_metrics(
            y_true=y_true, y_pred=preds, num_classes=num_classes, class_names=class_names
        ),
    )


def _load_models_from_dir(cfg, exp_dir, bundle, eager_only, study, split):
    """Require one complete deployment and its matching training parents."""
    from stages.export.integrity import verify_export_artifacts

    settings = copy.deepcopy(cfg)
    base_dir = retrain_dir = quant_dir = exp_dir
    from eval.study import single_panel
    from utils.hardware import deployment_name

    winner = None
    if study is not None:
        from eval.run_ablation import _configure_stage2_kd, _configure_stage3_quant

        base_dir = exp_dir / "00_base_fp32"
        retrain_dir = exp_dir / "03_retrain_kd"
        key = exp_dir.name.removeprefix("seed_")
        entry = study["panel"][key]
        winner = entry["winner"]
        quant_dir = exp_dir / entry["arms"][winner]["folder"]
        settings["dataset"].setdefault("split_seed", cfg["experiment"]["seed"])
        settings["experiment"]["seed"] = int(key)
        settings["stages"]["prune"]["target_ratio"] = study["plan"]["pruning_ratio"]
        qat_enabled = winner == "+ QAT INT8"
        settings = _configure_stage3_quant(
            _configure_stage2_kd(settings, kd_enabled=True),
            observer=None if qat_enabled else quant_dir.name.split("_")[-1], run_qat=qat_enabled
        )
    else:
        settings["experiment"]["seed"] = int(cfg["experiment"]["seed"])
    manager = StageArtifactManager(quant_dir.name, quant_dir.parent)
    stage = settings["stages"]["export_edge"]
    meta = manager.load_metrics(stage["metrics_name"])
    run = meta["provenance"]["run"]
    if settings["experiment"]["seed"] != run["seed"]:
        raise ValueError("Unexpected deployment seed")
    export = verify_export_artifacts(settings, manager, bundle)
    if study is None and split == "test":
        single_panel(cfg,manager,bundle,export)
    hashes = dict(export["artifact_sha256"])
    filename = deployment_name(settings)
    if study is not None and hashes[filename] != entry["arms"][winner]["sha256"]:
        raise ValueError("Stale deployment winner")

    def load(folder, key):
        mgr = StageArtifactManager(folder.name, folder.parent)
        mgr.bind_run(settings, bundle)
        name = settings["stages"][key]["checkpoint_name"]
        hashes[name] = file_sha256(folder / name)
        return mgr.load_checkpoint(name, map_location="cpu")

    base = load(base_dir, "train_base")
    retrained = load(retrain_dir, "retrain")
    qat = load(quant_dir, "quantize_qat")
    for folder, key in ((retrain_dir, "train_base"), (quant_dir, "retrain")):
        name = settings["stages"][key]["checkpoint_name"]
        if file_sha256(folder / name) != hashes[name]:
            raise ValueError("Mixed robustness checkpoints")
    quant_label = "INT8 QAT" if qat["extra"]["qat_enabled"] else "INT8 PTQ"
    evaluators = {
        "FP32 Base": ("pytorch", load_model_from_checkpoint(base, device="cpu")),
        "Retrained (CE+KD)": ("pytorch", load_model_from_checkpoint(retrained, device="cpu")),
        ("Selected INT8 (PyTorch)" if study else f"{quant_label} (PyTorch)"):
        ("pytorch", STAGE3_MOD.load_quantized_model_from_checkpoint(qat)),
    }
    if not eager_only:
        if cfg["target"]["name"] == "esp32":
            if importlib.util.find_spec("ai_edge_litert") is None:
                raise RuntimeError(
                    "LiteRT unavailable. Use --eager-only for a separate eager study."
                )
            evaluators["LiteRT INT8 (.tflite)"] = ("litert", quant_dir / "model_int8.tflite")
        else:
            if settings["stages"]["export_edge"].get("export_onnx_fp16", True):
                evaluators["ONNX FP16 (ORT)"] = ("ort_fp16", quant_dir / "model_fp16.onnx")
            evaluators["ONNX INT8 QDQ (ORT)"] = ("ort", quant_dir / filename)
        for kind, path in evaluators.values():
            if kind != "pytorch" and path.name not in hashes:
                raise ValueError(f"Incomplete runtime comparison: {path.name}")
    return evaluators, dict(training_seed=run["seed"], artifact_sha256=hashes,
                            deployment=filename,winner=winner,run=run)


def _stress_summary(rows, name):
    """Equal severity-cell weights after averaging draws within training seed."""
    def aggregate(cells):
        def f1(row):
            return row["models"][name]["macro_f1_pct"]["mean"]

        worst = min(cells, key=f1)
        retention = [r["models"][name]["macro_f1_retention_pct"] for r in cells]
        return dict(
            cells=len(cells),
            mean_perturbed_macro_f1_pct=float(np.mean([f1(r) for r in cells])),
            mean_macro_f1_retention_pct=float(np.mean([s["mean"] for s in retention]))
            if all(retention) else None,
            worst_macro_f1_pct=f1(worst),
            worst_perturbation=worst["perturbation"],
            worst_severity=worst["severity"],
            worst_retention_pct=min(s["mean"] for s in retention) if all(retention) else None,
        )

    stressed = rows[1:]
    return dict(
        clean_macro_f1_pct=rows[0]["models"][name]["macro_f1_pct"]["mean"],
        **aggregate(stressed),
        families={k: aggregate([r for r in stressed if r["perturbation"] == k])
                  for k in sorted({r["perturbation"] for r in stressed})},
    )


def run_robustness_suite(
    cfg: dict[str, Any],
    *,
    experiment_dirs: Sequence[Path],
    output_dir: Path,
    perturbations: dict[str, Sequence[float]] | None = None,
    seed: int = 42,
    max_samples: int | None = None,
    perturbation_seeds: Sequence[int] | None = None,
    confirmation_seeds: Sequence[int] | None = None,
    sampling_seed: int = 1729,
    eager_only: bool = False,
    split: str = "val",
    data_bundle: Any | None = None,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate models across realistic sensor or radiometric perturbations (single or multi-seed)."""
    validate_config(cfg)
    target = str(cfg["target"]["name"]).lower()
    bundle = data_bundle or build_dataloaders(cfg)
    if split not in ("val", "test") or not experiment_dirs:
        raise ValueError("Expected validation or final test and at least one experiment")
    from eval.study import bind, replay_study

    folders = [Path(d) for d in experiment_dirs]
    if len(set(folders)) != len(folders):
        raise ValueError("Repeated training seed")
    if split == "test" and eager_only:
        raise ValueError("Final robustness requires deployment runtimes")
    nested = any(d.parent.name == "ablation_runs" or (d/"seed_result.json").exists() for d in folders)
    study = replay_study(cfg,bundle,folders) if nested else None
    loaded = [_load_models_from_dir(cfg, d, bundle, eager_only,study,split) for d in folders]
    loaded_per_dir, provenance = zip(*loaded, strict=True)
    model_names = list(loaded_per_dir[0])
    if len({r["training_seed"] for r in provenance}) != len(provenance):
        raise ValueError("Repeated training seed")
    if any(list(panel) != model_names for panel in loaded_per_dir):
        raise ValueError("Incomplete runtime comparison")
    suite = (
        dict(perturbations)
        if perturbations is not None
        else (
            dict(DEFAULT_IMU_PERTURBATIONS)
            if target == "esp32"
            else dict(DEFAULT_VISION_PERTURBATIONS)
        )
    )

    # Build perturbation schedule starting with clean baseline
    schedule: list[tuple[str, float]] = [("clean", 0.0)]
    for p_kind, severities in suite.items():
        if p_kind == "clean" or not isinstance(severities, Sequence) or not severities:
            raise ValueError("Empty or invalid perturbation family")
        for sev in severities:
            value = _severity(p_kind, sev, vision=target != "esp32", shape=bundle.input_shape)
            if value == (1 if p_kind == "gamma_shift" else 0):
                raise ValueError("Identity severity duplicates clean")
            schedule.append((p_kind, value))

    if len(schedule) < 2 or len(set(schedule)) != len(schedule):
        raise ValueError("Require distinct nonempty perturbations")
    seeds = [seed] if perturbation_seeds is None else list(perturbation_seeds)
    confirmation = list(confirmation_seeds) if confirmation_seeds is not None else []
    draws = seeds + confirmation
    if (not seeds or (confirmation_seeds is not None and not confirmation)
            or any(type(v) is not int or v < 0 for v in draws)
            or len(set(draws)) != len(draws)):
        raise ValueError("Expected distinct nonnegative perturbation seeds")
    if type(sampling_seed) is not int or sampling_seed < 0:
        raise ValueError("Invalid sampling seed")
    if any((output_dir/name).exists() for name in ("robustness_report.json","robustness_table.md")) or (
        plot_path and Path(plot_path).exists()
    ):
        raise FileExistsError("Use a fresh robustness output directory and plot path")
    output_dir.mkdir(parents=True,exist_ok=True)
    alpha = cfg.get("research", {}).get("alpha", 0.05)
    plan = dict(alpha=alpha, protocol="paired-stress-v2", split=split, sampling_seed=sampling_seed,
                perturbation_seeds=seeds, confirmation_seeds=confirmation, eager_only=eager_only,
                weighting="equal sampled windows, equal draws within seed, equal seeds, equal stress cells",
                inference="exploratory Holm over model by cell within each draw panel",
                claim_scope="simulation_only",
                schedule=[list(pair) for pair in schedule], max_samples=max_samples,
                models=model_names, provenance=list(provenance),study_sha256=_digest(study))
    plan_sha = bind(output_dir/"robustness_plan.json",plan,create=True)
    test_ds = bundle.datasets[split]
    class_names = list(bundle.class_names)
    num_classes = len(class_names)

    x_test_norm = test_ds.x.detach().cpu().numpy()
    y_test = test_ds.y.detach().cpu().numpy()
    subjects = getattr(test_ds, "subject_ids", None)
    indices = stratified_indices(y_test, max_samples, sampling_seed, subjects)
    x_test_norm, y_test = x_test_norm[indices], y_test[indices]

    x_test_raw = _unstandardize_tensor(x_test_norm, bundle.standardizer)
    if not np.allclose(
        _standardize_tensor(x_test_raw, bundle.standardizer), x_test_norm, atol=1e-5
    ):
        raise ValueError("Invalid preprocessing round trip")
    if (
        target == "gpu_sbc"
        and cfg.get("data", {}).get("source") == "file"
        and (x_test_raw.min() < -1e-5 or x_test_raw.max() > 1 + 1e-5)
    ):
        raise ValueError("Expected unstandardized RGB in [0,1]")
    if bundle.standardizer is not None:
        ch_std = np.asarray(bundle.standardizer.std, dtype=np.float32).reshape(-1)
    else:
        axes = (0, 2) if x_test_raw.ndim == 3 else (0, 2, 3)
        ch_std = np.maximum(bundle.datasets["train"].x.numpy().std(axis=axes), 1e-6)

    def _eval_one(kind_tag: str, obj: Any, x_eval: np.ndarray) -> dict[str, Any]:
        if kind_tag == "pytorch":
            return _eval_pytorch_numpy(
                obj, x_eval, y_test, num_classes=num_classes, class_names=class_names
            )
        if kind_tag == "litert":
            res = _eval_litert_numpy(
                obj, x_eval, y_test, num_classes=num_classes, class_names=class_names
            )
            if res is None:
                raise ValueError(f"Missing LiteRT artifact {obj}")
            return res
        res = _eval_ort_numpy(
            obj,
            x_eval,
            y_test,
            num_classes=num_classes,
            class_names=class_names,
            fp16=(kind_tag == "ort_fp16"),
        )
        if res is None:
            raise ValueError(f"Missing ONNX artifact {obj}")
        return res

    def run_panel(panel_seeds):
        results, paired, clean = [], [], {}
        for p_kind, sev in schedule:
            observations = {name: [[] for _ in loaded_per_dir] for name in model_names}
            if not math.isfinite(sev) or sev < 0:
                raise ValueError("Invalid severity")
            for draw in panel_seeds[:1] if p_kind == "clean" else panel_seeds:
                # Common random numbers across severities. Adding another family
                # never changes existing draws.
                p_seed = int(_digest([draw, p_kind])[:16], 16)
                if p_kind == "clean":
                    x = x_test_norm
                elif target == "esp32":
                    raw = apply_imu_perturbation(
                        x_test_raw, p_kind, sev, channel_std=ch_std, seed=p_seed
                    )
                    x = _standardize_tensor(raw, bundle.standardizer)
                else:
                    raw = apply_vision_perturbation(x_test_raw, p_kind, sev, seed=p_seed)
                    x = _standardize_tensor(raw, bundle.standardizer)
                for i, ev_map in enumerate(loaded_per_dir):
                    predictions = {}
                    for name in model_names:
                        diag = _eval_one(*ev_map[name], x)
                        predictions[name] = np.asarray(diag.pop("predictions"))
                        if ev_map[name][0] != "pytorch":
                            ref = (
                                "Retrained (CE+KD)"
                                if ev_map[name][0] == "ort_fp16"
                                else model_names[2]
                            )
                            diag.update(
                                reference=ref,
                                agreement_pct=float(
                                    100 * np.mean(predictions[name] == predictions[ref])
                                ),
                            )
                        observations[name][i].append(dict(draw=draw, **diag))

            per_model_stats = {}
            for name, panel in observations.items():
                f1 = [float(100 * np.mean([d["macro_f1"] for d in runs])) for runs in panel]
                acc = [float(100 * np.mean([d["accuracy"] for d in runs])) for runs in panel]
                if p_kind == "clean":
                    clean[name] = f1
                retention = [
                    100 * value / ref for value, ref in zip(f1, clean[name], strict=True) if ref
                ]
                entry = dict(
                    accuracy_pct=summarize_metric(acc),
                    macro_f1_pct=summarize_metric(f1),
                    macro_f1_retention_pct=summarize_metric(retention)
                    if len(retention) == len(f1)
                    else None,
                    observations=panel,
                )
                if p_kind != "clean":
                    entry["paired_vs_clean_pp"] = paired_comparison(f1, clean[name], alpha=alpha)
                    paired.append(entry["paired_vs_clean_pp"])
                per_model_stats[name] = entry
            results.append(dict(perturbation=p_kind, severity=sev, models=per_model_stats))
        adjust_comparisons(paired)

        return results

    results = run_panel(seeds)
    overall_perturbed = {name: _stress_summary(results, name) for name in model_names}
    confirmation_panel = None
    if confirmation:
        second = run_panel(confirmation)
        confirmation_panel = dict(
            perturbation_seeds=confirmation, results=second,
            overall_summary={name: _stress_summary(second, name) for name in model_names},
            scope="independent simulation draws on the same samples",
        )
    bind(output_dir/"robustness_plan.json",plan)

    report: dict[str, Any] = {
        "experiment": str(cfg["experiment"]["name"]),
        "target": target,
        "num_seeds_evaluated": len(experiment_dirs),
        "num_test_samples": len(y_test) if split == "test" else None,
        "samples": len(y_test),
        "sample_indices": indices.tolist(),
        "source_indices": test_ds.source_indices[indices].tolist(),
        "plan_sha256": plan_sha,
        "split": split,
        "sampling_seed": sampling_seed,
        "split_sha256": split_digest(test_ds),
        "class_counts": np.bincount(y_test, minlength=num_classes).tolist(),
        "class_names": class_names,
        "subject_window_counts": (None if subjects is None else {
            str(k): int(count) for k,count in zip(*np.unique(np.asarray(subjects)[indices], return_counts=True), strict=True)
        }),
        "weighting": plan["weighting"],
        "confirmation": confirmation_panel,
        "subjects": None if subjects is None else int(len(np.unique(subjects[indices]))),
        "standardizer": bundle.standardizer.to_dict() if bundle.standardizer else None,
        "evidence": "simulated",
        "provenance": list(provenance),
        "perturbation_seeds": seeds,
        "eager_only": eager_only,
        "perturbation_seed": seeds[0] if len(seeds) == 1 else None,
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
        f"**Simulated** on {report['split']} ({report['samples']} samples)",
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
        retention = ov["mean_macro_f1_retention_pct"]
        value = f"{retention:.2f}%" if retention is not None else "n/a"
        lines.append(
            f"| {m} | {ov['clean_macro_f1_pct']:.2f} | {ov['mean_perturbed_macro_f1_pct']:.2f} | "
            f"{value} |"
        )
    lines.extend(["", "## Family and worst-case robustness", "",
                  report["weighting"] + ". Worst case is the lowest mean over the scheduled cells.",
                  "Simulation confirmation reuses samples and cannot establish generalization.", "",
                  "| Draw panel | Model | Family | Mean retention % | Worst F1 % | Stress | Severity |",
                  "|---|---|---|---:|---:|---|---:|"])
    for label, panel in (("Main", report), ("Confirmation", report.get("confirmation"))):
        if not panel:
            continue
        for model, summary in panel["overall_summary"].items():
            for family, stats in [("All",summary), *summary["families"].items()]:
                retention = stats["mean_macro_f1_retention_pct"]
                mean = "n/a" if retention is None else f"{retention:.2f}"
                lines.append(f"| {label} | {model} | {family} | {mean} | "
                             f"{stats['worst_macro_f1_pct']:.2f} | {stats['worst_perturbation']} | "
                             f"{stats['worst_severity']:.3g} |")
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
            y_errs = [clean_row["models"][m_name]["macro_f1_pct"]["ci_half_width"]] + [
                r["models"][m_name]["macro_f1_pct"]["ci_half_width"] for r in fam_rows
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
        f"{report['experiment']} — Simulated {report['split']} robustness "
        f"({report['num_seeds_evaluated']} seed(s), 95% seed CI where defined)",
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
    parser.add_argument("--sampling-seed", type=int, default=1729)
    parser.add_argument("--perturbation-seeds", type=int, nargs="+")
    parser.add_argument("--confirmation-seeds", type=int, nargs="+")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Perturbation RNG seed.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional stratified cap on the selected split.",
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
        split=args.split,
        sampling_seed=args.sampling_seed,
        perturbation_seeds=args.perturbation_seeds,
        confirmation_seeds=args.confirmation_seeds,
        eager_only=args.eager_only,
        max_samples=args.max_samples,
        plot_path=args.plot_out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
