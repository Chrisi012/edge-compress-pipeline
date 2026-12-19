"""Stage 3: Conv+BN folding, spike-resilient PTQ calibration, and INT8 QAT.

Affine INT8 Quantization & IMU Spike Sensitivity:
    - Real tensor values ``r`` map to quantized integers ``q in [q_min, q_max]`` via:
      ``q = clip(round(r / S) + Z, q_min, q_max)``, where scale
      ``S = (r_max - r_min) / (q_max - q_min)`` and zero-point
      ``Z = round(q_min - r_min / S)``.
    - Standard ``MinMax`` observers track absolute extremes ``(min(r), max(r))``;
      rare transient MEMS IMU spikes inflate ``S``, compressing normal motion
      waveforms into a small fraction of the 256 INT8 levels.
    - ``Histogram`` (KL-minimization) and ``Percentile`` observers bound
      ``[r_min, r_max]`` to high-density regions so ``S`` stays tight.
    - Quantization-Aware Training (QAT) inserts ``FakeQuantize`` nodes with the
      Straight-Through Estimator (STE) after folding ``Conv1d + BatchNorm1d``
      statistics, fine-tuning weights to tolerate 8-bit rounding noise.

MCU Memory Impact:
    - INT8 activations cut peak adjacent SRAM buffers by 4x compared to FP32.
    - INT8 weights + INT32 folded biases cut Flash footprint by ~3.8x-4.0x.
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Sequence
from itertools import islice
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.nn.intrinsic.qat import freeze_bn_stats
from torch.ao.quantization import (
    FakeQuantize,
    HistogramObserver,
    MinMaxObserver,
    MovingAverageMinMaxObserver,
    QConfig,
    convert,
    disable_observer,
    enable_observer,
    fuse_modules_qat,
    prepare,
    prepare_qat,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from data import build_dataloaders
from models import build_model, profile_model
from models.quant_diagnostics import layer_errors
from utils.artifacts import StageArtifactManager, file_sha256, validate_checkpoint_contract
from utils.reproducibility import reset_training_rng, set_deterministic_seed
from utils.training import (
    evaluate_classifier,
    load_model_from_checkpoint,
)

logger = logging.getLogger("edge_compress.stage3_quantize_qat")


class PercentileObserver(HistogramObserver):
    """Histogram-based affine observer clipping outlier tails by CDF percentiles.

    Prevents isolated transient spikes from expanding ``[r_min, r_max]``
    and inflating the affine quantization scale ``S``.
    """

    def __init__(
        self,
        lower_percentile: float = 0.001,
        upper_percentile: float = 0.999,
        bins: int = 2048,
        dtype: torch.dtype = torch.quint8,
        qscheme: torch.qscheme = torch.per_tensor_affine,
        reduce_range: bool = False,
        quant_min: int | None = None,
        quant_max: int | None = None,
        factory_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            bins=bins,
            dtype=dtype,
            qscheme=qscheme,
            reduce_range=reduce_range,
            quant_min=quant_min,
            quant_max=quant_max,
            factory_kwargs=factory_kwargs,
            **kwargs,
        )
        if not (0.0 <= lower_percentile < upper_percentile <= 1.0):
            raise ValueError("Percentile bounds must satisfy 0 <= lower < upper <= 1")
        self.lower_percentile = float(lower_percentile)
        self.upper_percentile = float(upper_percentile)

    @torch.jit.export
    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute scale and zero-point from empirical histogram percentile bounds."""
        is_uninitialized = self.min_val == float("inf") and self.max_val == float("-inf")
        if is_uninitialized:
            return torch.tensor([1.0], device=self.min_val.device), torch.tensor(
                [0], device=self.min_val.device
            )

        total = self.histogram.sum()
        if float(total.item()) <= 0.0 or self.max_val <= self.min_val:
            return self._calculate_qparams(self.min_val, self.max_val)

        cdf = torch.cumsum(self.histogram, dim=0) / total
        bin_width = (self.max_val - self.min_val) / float(self.bins)
        low_idx = int(torch.searchsorted(cdf, self.lower_percentile).clamp(0, self.bins - 1))
        high_idx = int(
            torch.searchsorted(cdf, self.upper_percentile).clamp(low_idx, self.bins - 1)
        )
        new_min = self.min_val + float(low_idx) * bin_width
        new_max = self.min_val + float(high_idx + 1) * bin_width
        return self._calculate_qparams(new_min, new_max)


def _activation_observer_cls(observer_type: str) -> Any:
    """Resolve PyTorch observer class from config string."""
    obs_key = str(observer_type).lower()
    if obs_key == "minmax":
        return MinMaxObserver
    if obs_key == "histogram":
        return HistogramObserver
    if obs_key == "percentile":
        return PercentileObserver
    raise ValueError(f"Unsupported PTQ/QAT observer '{observer_type}'")


def _weight_bounds(backend: str) -> tuple[int, int]:
    # Pairwise unsigned x signed products saturate INT16 accumulators on x86/fbgemm/onednn.
    return (-64, 63) if backend in {"fbgemm", "x86", "onednn"} else (-127, 127)


def _reset_loader_generator(loader: DataLoader[Any]) -> None:
    """Reset DataLoader generator when present so calibration passes replay identically."""
    generator = getattr(loader, "generator", None)
    if generator is not None:
        generator.manual_seed(generator.initial_seed())


def build_quantization_provenance(
    *,
    requested_backend: str,
    resolved_backend: str,
    fold_bn: bool,
    observer_type: str,
    calibration_batches: int,
    qat_enabled: bool,
    qat_weight_decay: float,
) -> dict[str, Any]:
    """Capture complete backend, QConfig, code-range, and environment quantization provenance."""
    supported = [
        str(eng)
        for eng in getattr(torch.backends.quantized, "supported_engines", ())
        if str(eng).lower() != "none"
    ]
    w_min, w_max = _weight_bounds(resolved_backend)
    return {
        "requested_backend": str(requested_backend),
        "resolved_backend": str(resolved_backend),
        "fallback_occurred": str(requested_backend) != str(resolved_backend),
        "supported_engines": supported,
        "torch_version": str(torch.__version__),
        "fold_bn": bool(fold_bn),
        "observer": str(observer_type),
        "calibration_batches": int(calibration_batches),
        "activation_dtype": "quint8",
        "activation_qscheme": "per_tensor_affine",
        "activation_code_range": [0, 255],
        "weight_dtype": "qint8",
        "weight_qscheme": "per_tensor_symmetric",
        "weight_code_range": [int(w_min), int(w_max)],
        "qat_enabled": bool(qat_enabled),
        "qat_weight_decay": float(qat_weight_decay),
    }


def build_ptq_qconfig(observer_type: str = "histogram", backend: str = "qnnpack") -> QConfig:
    """Construct eager-mode PTQ ``QConfig`` for INT8 deployment."""
    act_obs_cls = _activation_observer_cls(observer_type)
    return QConfig(
        activation=act_obs_cls.with_args(
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=False,
        ),
        weight=MinMaxObserver.with_args(
            quant_min=_weight_bounds(backend)[0],
            quant_max=_weight_bounds(backend)[1],
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        ),
    )


def build_qat_qconfig(observer_type: str = "histogram", backend: str = "qnnpack") -> QConfig:
    """Construct STE ``FakeQuantize`` ``QConfig`` for INT8 QAT."""
    obs_key = str(observer_type).lower()
    if obs_key == "minmax":
        act_obs_cls: Any = MovingAverageMinMaxObserver
    elif obs_key == "histogram":
        act_obs_cls = HistogramObserver
    elif obs_key == "percentile":
        act_obs_cls = PercentileObserver
    else:
        raise ValueError(f"Unsupported QAT observer '{observer_type}'")

    return QConfig(
        activation=FakeQuantize.with_args(
            observer=act_obs_cls,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=False,
        ),
        weight=FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,
            quant_min=_weight_bounds(backend)[0],
            quant_max=_weight_bounds(backend)[1],
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        ),
    )


def resolve_quantization_backend(
    requested_backend: str,
    supported_engines: Sequence[str] | None = None,
    *,
    warn: bool = True,
) -> str:
    """Resolve an available PyTorch quantized backend with explicit fallback warning."""
    engines = (
        list(torch.backends.quantized.supported_engines)
        if supported_engines is None
        else list(supported_engines)
    )
    available = [eng for eng in engines if str(eng).lower() != "none"]
    if not available:
        raise RuntimeError(
            f"No usable PyTorch quantized backend found in supported_engines={engines}."
        )
    requested = str(requested_backend or "").strip()
    if requested in available:
        return requested
    fallback_order = ("qnnpack", "x86", "fbgemm", "onednn")
    chosen = next((eng for eng in fallback_order if eng in available), available[0])
    if warn:
        logger.warning(
            "[Stage 3] Requested quantized backend '%s' unavailable on this host "
            "(supported=%s); falling back cleanly to '%s'.",
            requested,
            available,
            chosen,
        )
    return chosen


def calibrate_ptq(
    fp32_model: nn.Module,
    calibration_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    observer_type: str = "histogram",
    calibration_batches: int = 4,
    backend: str = "qnnpack",
    fold_bn: bool = True,
    coverage: dict[str, Any] | None = None,
    per_channel: bool = False,
) -> nn.Module:
    """Fold Conv+BN, observe calibration activations, and convert to INT8 PTQ."""
    if fold_bn is not True:
        raise ValueError("PTQ requires Conv+BN folding (fold_bn=True).")
    resolved_backend = resolve_quantization_backend(backend)
    torch.backends.quantized.engine = resolved_backend
    ptq_model = copy.deepcopy(fp32_model).cpu().eval()
    ptq_model.fuse_model()
    ptq_model.qconfig = build_ptq_qconfig(observer_type, resolved_backend)
    if per_channel:
        lo, hi = _weight_bounds(resolved_backend)
        weights = torch.ao.quantization.PerChannelMinMaxObserver.with_args(
            dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
            quant_min=lo, quant_max=hi, ch_axis=0,
        )
        for block in ptq_model.blocks:
            block.conv.qconfig = QConfig(activation=ptq_model.qconfig.activation, weight=weights)

    _reset_loader_generator(calibration_loader)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        prepare(ptq_model, inplace=True)
        with torch.no_grad():
            samples = batches = 0
            counts: dict[int, int] = {}
            for x_batch, labels in islice(calibration_loader, calibration_batches or None):
                if not x_batch.isfinite().all():
                    raise ValueError("Non-finite PTQ calibration input")
                _ = ptq_model(x_batch.cpu())
                samples += len(x_batch)
                batches += 1
                if coverage is not None and labels is not None:
                    for label in labels.tolist():
                        counts[label] = counts.get(label, 0) + 1
            if not samples:
                raise ValueError("Empty PTQ calibration split")
            if coverage is not None:
                coverage.update(samples=samples, batches=batches, class_counts=counts)
                dataset = calibration_loader.dataset
                coverage["available"] = len(dataset)
                ids = getattr(dataset, "subject_ids", None)
                if ids is not None and isinstance(
                    calibration_loader.sampler, torch.utils.data.SequentialSampler
                ):
                    coverage["subjects"] = sorted(set(ids[:samples].tolist()))
        return convert(ptq_model.eval(), inplace=False)


def _assert_folded_blocks(model: nn.Module) -> None:
    """Verify Conv+BN blocks have no active unfolded BatchNorm layers remaining."""
    for idx, block in enumerate(getattr(model, "blocks", [])):
        if isinstance(getattr(block, "bn", None), (nn.BatchNorm1d, nn.BatchNorm2d)):
            raise ValueError(
                f"Block {idx} still contains an unfolded BatchNorm module; Conv+BN folding is required."
            )


def extract_quant_params(int8_model: nn.Module) -> dict[str, Any]:
    """Extract per-layer quantization scales, zero-points, and metadata (1D & 2D)."""
    _assert_folded_blocks(int8_model)
    blocks_meta: list[dict[str, Any]] = []
    for block in int8_model.blocks:
        conv = block.conv
        w_q = conv.weight()
        bias = conv.bias()
        is_2d = w_q.ndim == 4
        blocks_meta.append(
            {
                "conv_dim": 2 if is_2d else 1,
                "in_channels": int(conv.in_channels),
                "out_channels": int(conv.out_channels),
                "kernel_size": int(conv.kernel_size[0]),
                "stride": int(conv.stride[0]),
                "padding": int(conv.padding[0]),
                "weight_scale": float(w_q.q_scale()),
                "weight_zero_point": int(w_q.q_zero_point()),
                "output_scale": float(conv.scale),
                "output_zero_point": int(conv.zero_point),
                "has_bias": bias is not None,
            }
        )

    cls = int8_model.classifier
    cls_wq = cls.weight()
    return {
        "input_scale": float(int8_model.quant.scale.item()),
        "input_zero_point": int(int8_model.quant.zero_point.item()),
        "blocks": blocks_meta,
        "classifier": {
            "in_features": int(cls.in_features),
            "out_features": int(cls.out_features),
            "weight_scale": float(cls_wq.q_scale()),
            "weight_zero_point": int(cls_wq.q_zero_point()),
            "output_scale": float(cls.scale),
            "output_zero_point": int(cls.zero_point),
        },
    }


def extract_folded_fp32_state_dict(int8_model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract dequantized BN-folded weights and FP32 biases from converted INT8 model."""
    _assert_folded_blocks(int8_model)
    folded: dict[str, torch.Tensor] = {}
    for idx, block in enumerate(int8_model.blocks):
        conv = block.conv
        folded[f"blocks.{idx}.conv.weight"] = conv.weight().dequantize().detach().cpu().clone()
        bias = conv.bias()
        if bias is not None:
            folded[f"blocks.{idx}.conv.bias"] = bias.detach().cpu().clone()
        else:
            folded[f"blocks.{idx}.conv.bias"] = torch.zeros(
                conv.out_channels, dtype=torch.float32
            )

    cls = int8_model.classifier
    folded["classifier.weight"] = cls.weight().dequantize().detach().cpu().clone()
    cls_bias = cls.bias()
    folded["classifier.bias"] = (
        cls_bias.detach().cpu().clone()
        if cls_bias is not None
        else torch.zeros(cls.out_features, dtype=torch.float32)
    )
    return folded


def load_quantized_model_from_checkpoint(checkpoint: dict[str, Any]) -> nn.Module:
    """Reconstruct a converted INT8 model (1D or 2D) from ``quantized_qat.pth``.

    Applies the exact pruned ``arch_config`` after schema, BN-folding, and
    packed backend provenance verification, converts the eager quantized graph
    under that exact backend, and loads quantized weights with ``strict=True``.
    """
    arch_config = validate_checkpoint_contract(checkpoint)
    extra = checkpoint.get("extra", {}) or {}
    if extra.get("fold_bn", True) is not True:
        raise ValueError(
            "Cannot load quantized checkpoint with fold_bn=False; Conv+BN folding is required."
        )

    q_prov = extra.get("quantization_provenance")
    if not isinstance(q_prov, dict) or not isinstance(q_prov.get("resolved_backend"), str):
        raise ValueError("Missing quantization provenance")
    saved_backend = q_prov["resolved_backend"]
    available = [
        str(eng)
        for eng in getattr(torch.backends.quantized, "supported_engines", ())
        if str(eng).lower() != "none"
    ]
    if saved_backend not in available:
        raise RuntimeError(
            f"Cannot load INT8 checkpoint packed for quantization backend '{saved_backend}'; "
            f"supported backends on this host are {available}."
        )

    observer = q_prov.get("observer")
    if (extra.get("backend") != saved_backend or not isinstance(observer, str)
            or extra.get("observer") != observer or q_prov.get("fold_bn") is not True
            or q_prov.get("activation_dtype") != "quint8"
            or q_prov.get("activation_qscheme") != "per_tensor_affine"
            or q_prov.get("weight_dtype") != "qint8"
            or q_prov.get("weight_qscheme") != "per_tensor_symmetric"):
        raise ValueError("Invalid quantization provenance")
    for field, bounds in (("weight_code_range", _weight_bounds(saved_backend)),
                          ("activation_code_range", (0, 255))):
        codes = q_prov.get(field)
        if (not isinstance(codes, list) or not all(type(v) is int for v in codes)
                or codes != list(bounds)):
            raise ValueError(f"Incompatible quantization provenance: {field}")

    torch.backends.quantized.engine = saved_backend
    model = build_model(arch_config).cpu().eval()
    model.fuse_model()
    model.qconfig = build_ptq_qconfig(observer, saved_backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        prepare(model, inplace=True)
        # Initialize disposable observers before conversion. Strict loading below
        # replaces every scale and zero point with the checkpoint values.
        spatial = ((arch_config["window_length"],) if "window_length" in arch_config
                   else (arch_config["image_size"],) * 2)
        with torch.no_grad():
            model(torch.zeros((1, arch_config["in_channels"], *spatial)))
        int8_model = convert(model, inplace=False)
        try:
            int8_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Incompatible quantized checkpoint state_dict: {exc}") from exc

    expected_range = extra.get("weight_code_range")
    if (not isinstance(expected_range, list) or len(expected_range) != 2
            or any(type(v) is not int for v in expected_range)):
        raise ValueError("Malformed weight_code_range")
    lo, hi = expected_range
    layers = [(f"block {i}", b.conv) for i,b in enumerate(int8_model.blocks)]
    for name, layer in [*layers, ("classifier", int8_model.classifier)]:
        codes = layer.weight().int_repr()
        if int(codes.min()) < lo or int(codes.max()) > hi:
            raise ValueError(f"Quantized {name} weights exceed recorded weight_code_range [{lo}, {hi}].")

    if expected_range != q_prov["weight_code_range"]:
        raise ValueError("Inconsistent weight_code_range in quantization provenance")
    if extra["quant_params"] != extract_quant_params(int8_model):
        raise ValueError("Quantization metadata disagrees with packed checkpoint")
    folded = extract_folded_fp32_state_dict(int8_model)
    saved = extra.get("folded_fp32_state_dict")
    if (not isinstance(saved, dict) or saved.keys() != folded.keys()
            or any(not isinstance(saved[k], torch.Tensor)
                   or not torch.equal(saved[k].cpu(), v) for k,v in folded.items())):
        raise ValueError("Folded weights disagree with packed checkpoint")
    return int8_model.eval()


# Backwards-compatible alias for earlier Milestone 2 callers
load_quantized_imunet_from_checkpoint = load_quantized_model_from_checkpoint


def run(
    cfg: dict[str, Any],
    artifact_mgr: StageArtifactManager,
    data_bundle: Any | None = None,
    *,
    validation_only: bool = True,
) -> dict[str, Any]:
    """Execute Stage 3 Conv+BN folding, PTQ comparison, and INT8 QAT."""
    if not validation_only:
        raise ValueError("Final scoring requires a frozen study, not a training stage")
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))

    stage_cfg = cfg["stages"]["quantize_qat"]
    ckpt_name = str(stage_cfg["checkpoint_name"])
    metrics_name = str(stage_cfg["metrics_name"])
    enabled = bool(stage_cfg.get("enabled", True))

    if not enabled:
        if not artifact_mgr.checkpoint_exists(ckpt_name):
            raise FileNotFoundError(
                f"Stage 'quantize_qat' is disabled, but checkpoint '{ckpt_name}' "
                f"does not exist in {artifact_mgr.experiment_dir}"
            )
        split = "val"
        bundle = data_bundle or build_dataloaders(cfg)
        artifact_mgr.bind_run(cfg, bundle)
        ckpt = artifact_mgr.load_checkpoint(ckpt_name, map_location="cpu")
        if artifact_mgr.metrics_exists(metrics_name):
            metrics = artifact_mgr.load_verified_stage_metrics(
                metrics_name,
                stage="quantize_qat",
                checkpoint_filename=ckpt_name,
                checkpoint_payload=ckpt,
            )
        else:
            int8_model = load_quantized_model_from_checkpoint(ckpt)
            restored = evaluate_classifier(int8_model, bundle.loaders[split], device="cpu")
            arch_cfg = ckpt.get("arch_config") or ckpt["model_config"]
            profile = profile_model(build_model(arch_cfg), input_shape=bundle.input_shape)
            metrics = {
                "stage": "quantize_qat",
                "arch_config": arch_cfg,
                f"{split}_accuracy": float(restored["accuracy"]),
                f"{split}_loss": float(restored["loss"]),
                "total_params": profile.total_params,
                "total_macs": profile.total_macs,
                "peak_sram_kb_int8": profile.peak_sram_kb_int8,
                "checkpoint_sha256": file_sha256(artifact_mgr.checkpoint_path(ckpt_name)),
                "provenance": ckpt.get("provenance"),
                "checkpoint_path": str(artifact_mgr.checkpoint_path(ckpt_name)),
            }
        logger.info(
            "[Stage 3] Loaded existing quantized checkpoint '%s' (val_acc=%.2f%%)",
            ckpt_name,
            100.0 * float(metrics.get("val_accuracy", 0.0)),
        )
        return metrics

    set_deterministic_seed(seed=seed, deterministic=deterministic)
    score_split = "val"
    bundle = data_bundle or build_dataloaders(cfg)
    artifact_mgr.bind_run(cfg, bundle)

    requested_backend = str(stage_cfg.get("backend", "qnnpack"))
    backend = resolve_quantization_backend(requested_backend)
    torch.backends.quantized.engine = backend

    fold_bn = stage_cfg.get("fold_bn", True)
    if fold_bn is not True:
        raise ValueError("stages.quantize_qat.fold_bn must be true.")
    ptq_cfg = stage_cfg.get("ptq", {})
    observer_type = str(ptq_cfg.get("observer", "histogram"))
    calibration_batches = int(ptq_cfg.get("calibration_batches", 4))

    upstream_path = artifact_mgr.resolve_previous_checkpoint("quantize_qat", cfg)
    if upstream_path is None:
        raise FileNotFoundError(
            f"No upstream checkpoint found prior to 'quantize_qat' in {artifact_mgr.experiment_dir}"
        )
    upstream_ckpt = artifact_mgr.load_checkpoint(upstream_path.name, map_location="cpu")
    fp32_model = load_model_from_checkpoint(upstream_ckpt, device="cpu")
    arch_config = fp32_model.export_architecture_config()
    profile = profile_model(build_model(arch_config), input_shape=bundle.input_shape)

    # Diagnostic PTQ comparison: MinMax (spike-sensitive) vs configured observer
    coverage: dict[str, Any] = {}
    ptq_minmax = calibrate_ptq(
        coverage=coverage,
        fp32_model=fp32_model,
        calibration_loader=bundle.calibration_loader,
        observer_type="minmax",
        calibration_batches=calibration_batches,
        backend=backend,
        fold_bn=fold_bn,
    )
    ptq_minmax_eval = evaluate_classifier(ptq_minmax, bundle.val_loader, device="cpu")
    minmax_input_scale = float(ptq_minmax.quant.scale.item())

    if observer_type == "minmax":
        ptq_configured = ptq_minmax
        ptq_conf_eval = ptq_minmax_eval
    else:
        ptq_configured = calibrate_ptq(
            fp32_model=fp32_model,
            calibration_loader=bundle.calibration_loader,
            observer_type=observer_type,
            calibration_batches=calibration_batches,
            backend=backend,
            fold_bn=fold_bn,
        )
        ptq_conf_eval = evaluate_classifier(ptq_configured, bundle.val_loader, device="cpu")
    conf_input_scale = float(ptq_configured.quant.scale.item())

    if not all(0 < scale < float("inf") for scale in (minmax_input_scale, conf_input_scale)):
        raise ValueError("Invalid PTQ diagnostic scale")
    ptq_comparison = {
        "minmax_input_scale": minmax_input_scale,
        "minmax_val_accuracy": float(ptq_minmax_eval["accuracy"]),
        "configured_observer": observer_type,
        "configured_input_scale": conf_input_scale,
        "configured_val_accuracy": float(ptq_conf_eval["accuracy"]),
        "scale_inflation_ratio": minmax_input_scale / conf_input_scale,
    }

    qat_cfg = stage_cfg.get("qat", {})
    qat_enabled = bool(qat_cfg.get("enabled", True))
    qat_weight_decay = float(qat_cfg.get("weight_decay", 1e-4))
    qat_history: list[dict[str, float | int]] = []
    best_epoch = 0

    if qat_enabled:
        qat_model = copy.deepcopy(fp32_model).cpu().train()
        for block in qat_model.blocks:
            fuse_modules_qat(block, ["conv", "bn"], inplace=True)
        qat_model.qconfig = build_qat_qconfig(observer_type, backend)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            prepare_qat(qat_model, inplace=True)

        # Observe calibration samples only. Fake quantization remains active
        # during gradient steps, but training batches must not update ranges.
        def observe_calibration():
            _reset_loader_generator(bundle.calibration_loader)
            qat_model.eval()
            qat_model.apply(enable_observer)
            with torch.no_grad():
                for x_batch, _ in islice(bundle.calibration_loader, calibration_batches or None):
                    if not x_batch.isfinite().all():
                        raise ValueError("Non-finite QAT calibration input")
                    qat_model(x_batch.cpu())
            qat_model.apply(disable_observer)

        observe_calibration()
        qat_epochs = int(qat_cfg.get("epochs", 12))
        qat_lr = float(qat_cfg.get("lr", 2e-4))
        freeze_bn_after = int(qat_cfg.get("freeze_bn_after_epoch", 6))
        freeze_obs_after = int(qat_cfg.get("freeze_observer_after_epoch", 8))

        optimizer = AdamW(qat_model.parameters(), lr=qat_lr, weight_decay=qat_weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(qat_epochs, 1))

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_int8_model: nn.Module | None = None

        reset_training_rng(bundle.train_loader, seed)
        for epoch in range(1, qat_epochs + 1):
            qat_model.train()
            # Optimizer updates change folded weights on every step. Only
            # parameter observers may track them outside the calibration pass.
            if epoch <= freeze_obs_after:
                for layer in qat_model.modules():
                    if hasattr(layer, "weight_fake_quant"):
                        layer.weight_fake_quant.enable_observer()
            if epoch > freeze_bn_after:
                qat_model.apply(freeze_bn_stats)

            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for x_batch, y_batch in bundle.train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = qat_model(x_batch.cpu())
                loss = F.cross_entropy(logits, y_batch.cpu())
                loss.backward()
                optimizer.step()

                bsz = int(y_batch.shape[0])
                running_loss += float(loss.item()) * bsz
                running_correct += int((logits.argmax(dim=1) == y_batch.cpu()).sum().item())
                running_total += bsz

            scheduler.step()
            if epoch <= freeze_obs_after:
                observe_calibration()

            qat_model.apply(disable_observer)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                candidate_int8 = convert(copy.deepcopy(qat_model).eval(), inplace=False)
            val_eval = evaluate_classifier(candidate_int8, bundle.val_loader, device="cpu")
            val_acc = float(val_eval["accuracy"])
            val_loss = float(val_eval["loss"])

            qat_history.append(
                {
                    "epoch": epoch,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": running_loss / max(running_total, 1),
                    "train_accuracy": running_correct / max(running_total, 1),
                    "int8_val_loss": val_loss,
                    "int8_val_accuracy": val_acc,
                }
            )

            is_better = (val_acc > best_val_acc) or (
                val_acc == best_val_acc and val_loss < best_val_loss
            )
            if is_better:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                best_int8_model = candidate_int8

        assert best_int8_model is not None
        final_int8_model = best_int8_model
    else:
        final_int8_model = ptq_configured

    val_final = evaluate_classifier(final_int8_model, bundle.val_loader, device="cpu")
    quant_params = extract_quant_params(final_int8_model)
    folded_fp32_sd = extract_folded_fp32_state_dict(final_int8_model)

    ckpt_metrics = {
        "best_epoch": best_epoch,
        "val_accuracy": float(val_final["accuracy"]),
        "val_loss": float(val_final["loss"]),
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
    }

    upstream_extra = upstream_ckpt.get("extra", {})
    bundle_std = getattr(bundle, "standardizer", None)
    standardizer_meta = (
        upstream_extra["standardizer"]
        if "standardizer" in upstream_extra
        else (bundle_std.to_dict() if bundle_std is not None else None)
    )

    q_provenance = build_quantization_provenance(
        requested_backend=requested_backend,
        resolved_backend=backend,
        fold_bn=fold_bn,
        observer_type=observer_type,
        calibration_batches=calibration_batches,
        qat_enabled=qat_enabled,
        qat_weight_decay=qat_weight_decay,
    )

    extra_payload: dict[str, Any] = {
        "source_checkpoint": str(upstream_path),
        "backend": backend,
        "requested_backend": requested_backend,
        "fold_bn": fold_bn,
        "quantization_provenance": q_provenance,
        "weight_code_range": list(_weight_bounds(backend)),
        "observer": observer_type,
        "qat_enabled": qat_enabled,
        "best_epoch": best_epoch,
        "ptq_comparison": ptq_comparison,
        "calibration_coverage": coverage,
        "quant_params": quant_params,
        "folded_fp32_state_dict": folded_fp32_sd,
        "history": qat_history,
        "standardizer": standardizer_meta,
    }

    ckpt_path = artifact_mgr.save_checkpoint(
        filename=ckpt_name,
        model_state_dict=final_int8_model.state_dict(),
        model_config=arch_config,
        stage="quantize_qat",
        metrics=ckpt_metrics,
        seed=seed,
        extra=extra_payload,
    )
    disk_size_kb = ckpt_path.stat().st_size / 1024.0

    full_metrics: dict[str, Any] = {
        "stage": "quantize_qat",
        "arch_config": arch_config,
        "backend": backend,
        "requested_backend": requested_backend,
        "fold_bn": fold_bn,
        "quantization_provenance": q_provenance,
        "weight_code_range": list(_weight_bounds(backend)),
        "observer": observer_type,
        "qat_enabled": qat_enabled,
        "best_epoch": best_epoch,
        "ptq_comparison": ptq_comparison,
        "calibration_coverage": coverage,
        "val_accuracy": float(val_final["accuracy"]),
        "val_loss": float(val_final["loss"]),
        "total_params": profile.total_params,
        "total_macs": profile.total_macs,
        "weight_kb_int8_est": profile.weight_kb_int8_est,
        "peak_sram_kb_int8": profile.peak_sram_kb_int8,
        "disk_size_kb": disk_size_kb,
        "quant_params": quant_params,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "provenance": artifact_mgr.last_saved_provenance,
        "checkpoint_path": str(ckpt_path),
    }
    if cfg.get("optimization", {}).get("diagnostics", validation_only):
        diagnostics = {
            "split": "val",
            "final_vs_retrained": layer_errors(fp32_model, final_int8_model, bundle.val_loader),
            "per_tensor_ptq": evaluate_classifier(ptq_configured, bundle.val_loader, device="cpu"),
        }
        try:
            channel_model = calibrate_ptq(
                fp32_model, bundle.calibration_loader, observer_type, calibration_batches,
                backend, fold_bn, per_channel=True,
            )
            result = evaluate_classifier(channel_model, bundle.val_loader, device="cpu")
            result["scales_per_conv"] = [
                len(block.conv.weight().q_per_channel_scales()) for block in channel_model.blocks
            ]
            diagnostics["per_channel_ptq"] = dict(status="supported", **result)
        except (RuntimeError, NotImplementedError) as exc:
            if "channel" not in str(exc).lower() and "qscheme" not in str(exc).lower():
                raise
            diagnostics["per_channel_ptq"] = dict(status="unsupported", reason=str(exc))
        full_metrics["diagnostics"] = diagnostics
    artifact_mgr.save_metrics(metrics_name, full_metrics)

    logger.info(
        "[Stage 3] PTQ(minmax=%.2f%%, S=%.4f | %s=%.2f%%, S=%.4f, inflation=%.2fx) | Final INT8%s %s_acc=%.2f%% | SRAM=%.2f KB",
        100.0 * ptq_comparison["minmax_val_accuracy"],
        minmax_input_scale,
        observer_type,
        100.0 * ptq_comparison["configured_val_accuracy"],
        conf_input_scale,
        ptq_comparison["scale_inflation_ratio"],
        "+QAT" if qat_enabled else "",
        score_split,
        100.0 * float(val_final["accuracy"]),
        profile.peak_sram_kb_int8,
    )
    return full_metrics
