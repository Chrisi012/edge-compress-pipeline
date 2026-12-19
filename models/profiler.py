"""Target-agnostic analytical MAC, parameter, and peak activation SRAM profiler.

Supports both 1D temporal networks (``(B, C_in, T)``) and 2D spatial vision
networks (``(B, C_in, H, W)``).

Analytical Formulas:
    - Exact MACs:
      * ``Conv1d``: ``B * C_out * L_out * (C_in // groups) * K``
      * ``Conv2d``: ``B * C_out * H_out * W_out * (C_in // groups) * K_h * K_w``
      * ``Linear``: ``B * F_in * F_out``
    - Peak Activation SRAM (ping-pong adjacent-buffer model):
      ``Peak_SRAM_bytes = max_l (numel(x_l) + numel(y_l)) * dtype_bytes``
      across structural operators that materialize distinct input/output buffers
      (ignoring in-place or folded BN, ReLU/ReLU6, Dropout, and Flatten views).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

# Structural operators that materialize distinct input/output tensor buffers in edge runtimes.
_BUFFER_ALLOCATING_OPS = (
    nn.Conv1d,
    nn.Conv2d,
    nn.AvgPool1d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool2d,
    nn.MaxPool1d,
    nn.MaxPool2d,
    nn.Linear,
)


@dataclass
class LayerProfile:
    """Per-layer compute and activation buffer footprint entry."""

    name: str
    op_type: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    params: int
    macs: int
    activation_elements: int
    sram_bytes_fp32: int
    sram_bytes_int8: int


@dataclass
class ModelProfile:
    """Summary of model parameters, MACs, Flash footprint, and Peak SRAM arena."""

    total_params: int
    trainable_params: int
    total_macs: int
    weight_bytes_fp32: int
    weight_kb_fp32: float
    weight_bytes_int8_est: int
    weight_kb_int8_est: float
    peak_activation_elements: int
    peak_sram_bytes_fp32: int
    peak_sram_kb_fp32: float
    peak_sram_bytes_int8: int
    peak_sram_kb_int8: float
    peak_sram_layer: str
    layer_breakdown: list[LayerProfile]

    @property
    def folded_params(self) -> int:
        """One bias per convolution output after folding BatchNorm."""
        biases = sum(layer.output_shape[1] for layer in self.layer_breakdown
                     if layer.op_type in {"Conv1d", "Conv2d", "Linear"})
        return self.weight_bytes_int8_est - 3 * biases

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-friendly dictionary."""
        return asdict(self)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def _estimate_folded_int8_weight_bytes(model: nn.Module) -> int:
    """Estimate INT8 Flash weight + INT32 folded bias bytes for Conv1d, Conv2d, Linear."""
    total_bytes = 0
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            total_bytes += int(mod.weight.numel())  # 1 byte per INT8 weight
            total_bytes += int(mod.out_channels) * 4  # INT32 folded bias
        elif isinstance(mod, nn.Linear):
            total_bytes += int(mod.weight.numel())  # 1 byte per INT8 weight
            total_bytes += int(mod.out_features) * 4  # INT32 bias
    return total_bytes


def profile_model(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 6, 128),
) -> ModelProfile:
    """Measure exact MACs, parameters, Flash sizes, and peak adjacent activation memory.

    Supports both 1D ``(B, C, T)`` and 2D ``(B, C, H, W)`` models while
    preserving the caller's ``model.training`` mode.
    """
    was_training = model.training
    total_params, trainable_params = count_parameters(model)
    weight_bytes_fp32 = total_params * 4
    weight_bytes_int8_est = _estimate_folded_int8_weight_bytes(model)

    layer_breakdown: list[LayerProfile] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_name: str):
        def _hook(
            module: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            x_in = inputs[0]
            in_shape = tuple(int(d) for d in x_in.shape)
            out_shape = tuple(int(d) for d in output.shape)
            act_elems = int(x_in.numel() + output.numel())

            mod_params = sum(p.numel() for p in module.parameters(recurse=False))
            macs = 0
            if isinstance(module, nn.Conv1d):
                # MACs = B * C_out * L_out * (C_in / groups) * K
                c_out = int(output.shape[1])
                l_out = int(output.shape[2])
                c_in_per_group = int(module.in_channels // module.groups)
                k = int(module.kernel_size[0])
                macs = c_out * l_out * c_in_per_group * k * int(output.shape[0])
            elif isinstance(module, nn.Conv2d):
                # MACs = B * C_out * H_out * W_out * (C_in / groups) * K_h * K_w
                c_out = int(output.shape[1])
                h_out = int(output.shape[2])
                w_out = int(output.shape[3])
                c_in_per_group = int(module.in_channels // module.groups)
                kh, kw = int(module.kernel_size[0]), int(module.kernel_size[1])
                macs = c_out * h_out * w_out * c_in_per_group * kh * kw * int(output.shape[0])
            elif isinstance(module, nn.Linear):
                macs = int(module.in_features * module.out_features * output.shape[0])

            layer_breakdown.append(
                LayerProfile(
                    name=layer_name,
                    op_type=type(module).__name__,
                    input_shape=in_shape,
                    output_shape=out_shape,
                    params=int(mod_params),
                    macs=int(macs),
                    activation_elements=act_elems,
                    sram_bytes_fp32=act_elems * 4,
                    sram_bytes_int8=act_elems * 1,
                )
            )

        return _hook

    try:
        model.eval()
        for name, mod in model.named_modules():
            if isinstance(mod, _BUFFER_ALLOCATING_OPS):
                handles.append(mod.register_forward_hook(_make_hook(name)))

        device = next(model.parameters()).device if total_params > 0 else torch.device("cpu")
        dummy = torch.zeros(input_shape, dtype=torch.float32, device=device)
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    total_macs = sum(entry.macs for entry in layer_breakdown)
    if layer_breakdown:
        peak_entry = max(layer_breakdown, key=lambda e: e.activation_elements)
        peak_elems = peak_entry.activation_elements
        peak_layer = peak_entry.name
    else:
        peak_elems = 0
        peak_layer = ""

    return ModelProfile(
        total_params=total_params,
        trainable_params=trainable_params,
        total_macs=total_macs,
        weight_bytes_fp32=weight_bytes_fp32,
        weight_kb_fp32=weight_bytes_fp32 / 1024.0,
        weight_bytes_int8_est=weight_bytes_int8_est,
        weight_kb_int8_est=weight_bytes_int8_est / 1024.0,
        peak_activation_elements=peak_elems,
        peak_sram_bytes_fp32=peak_elems * 4,
        peak_sram_kb_fp32=(peak_elems * 4) / 1024.0,
        peak_sram_bytes_int8=peak_elems,
        peak_sram_kb_int8=peak_elems / 1024.0,
        peak_sram_layer=peak_layer,
        layer_breakdown=layer_breakdown,
    )


def compute_macs(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 6, 128),
) -> int:
    """Compute exact total Multiply-Accumulate operations for ``input_shape``."""
    return profile_model(model, input_shape=input_shape).total_macs


def estimate_peak_sram_bytes(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 6, 128),
    dtype_bytes: int = 4,
) -> tuple[int, str]:
    """Estimate peak activation SRAM in bytes under ping-pong buffering.

    Returns:
        Tuple ``(peak_bytes, bottleneck_layer_name)``.
    """
    if dtype_bytes <= 0:
        raise ValueError(f"dtype_bytes must be positive, got {dtype_bytes}")
    profile = profile_model(model, input_shape=input_shape)
    return profile.peak_activation_elements * dtype_bytes, profile.peak_sram_layer
