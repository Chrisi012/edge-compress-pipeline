"""MCU-compatible 1D-CNN and analytical MAC / Peak SRAM estimator for ESP32 / TFLM.

Design Constraints (TFLM & ESP-DL Compatibility):
    - Only static-shape operators supported cleanly across PyTorch QAT, ONNX,
      TFLite Micro, and ESP-DL: ``Conv1d``, ``BatchNorm1d``, ``ReLU6`` / ``ReLU``,
      static ``AvgPool1d``, ``Flatten``, ``Dropout``, and ``Linear``.
    - Strictly avoids dynamic pooling (``AdaptiveAvgPool1d``), recurrent layers,
      LayerNorm, GELU, or runtime shape inference.
    - Input tensor shape: ``(B, C_in, T)`` = ``(B, 6, 128)``; output logits ``(B, K)``.

Analytical Formulas:
    - Conv1d output temporal length:
      ``L_out = floor((L_in + 2 * pad - (K - 1) - 1) / stride) + 1``.
    - Exact MACs:
      * ``Conv1d``: ``C_out * L_out * (C_in // groups) * K``
      * ``Linear``: ``F_in * F_out``
    - Peak Activation SRAM (TFLM ping-pong adjacent-buffer model):
      In embedded static arena scheduling without multi-branch residual skips,
      an operator ``l`` requires its input tensor buffer and output tensor buffer
      to coexist in SRAM simultaneously (ignoring foldable/in-place BN, ReLU6,
      Dropout, and Flatten views):
      ``Peak_SRAM_bytes = max_l (numel(x_l) + numel(y_l)) * dtype_bytes``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules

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


def compute_conv1d_output_length(
    length_in: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> int:
    """Compute exact 1D convolution output length analytically.

    Formula:
        ``L_out = floor((L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1``
    """
    return (length_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


class ConvBNActBlock(nn.Module):
    """Fusable ``Conv1d -> BatchNorm1d -> ReLU6/ReLU`` building block.

    Submodules are explicitly named ``conv``, ``bn``, and ``act`` so
    ``torch.ao.quantization.fuse_modules(block, ["conv", "bn"])`` folds
    BatchNorm running statistics into Conv1d weights/biases before QAT/PTQ.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        use_relu6: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        # ReLU6 clamps activations to [0, 6], preventing unbounded tails under INT8 PTQ.
        self.act: nn.Module = (
            nn.ReLU6(inplace=False) if use_relu6 else nn.ReLU(inplace=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass transforming ``(B, C_in, L_in)`` to ``(B, C_out, L_out)``."""
        return self.act(self.bn(self.conv(x)))


class IMUNet(nn.Module):
    """TFLM/ESP-DL compatible 1D-CNN for multi-axis IMU classification.

    Tensor progression for default ESP32 config (``in_channels=6, T=128``,
    ``conv_channels=[32, 64, 96], kernels=[7, 5, 3], strides=[2, 2, 2]``):
        * Input:        ``(B, 6, 128)``
        * Block 0:      ``(B, 32, 64)``
        * Block 1:      ``(B, 64, 32)``
        * Block 2:      ``(B, 96, 16)``
        * GlobalPool:   ``(B, 96, 1)`` via static ``AvgPool1d(kernel_size=16)``
        * Classifier:   ``(B, 5)``
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 5,
        window_length: int = 128,
        conv_channels: Sequence[int] = (32, 64, 96),
        kernel_sizes: Sequence[int] = (7, 5, 3),
        strides: Sequence[int] = (2, 2, 2),
        dropout: float = 0.15,
        use_relu6: bool = True,
    ) -> None:
        super().__init__()
        if not (len(conv_channels) == len(kernel_sizes) == len(strides) > 0):
            raise ValueError(
                "conv_channels, kernel_sizes, and strides must be non-empty and equal length"
            )
        if window_length <= 0 or in_channels <= 0 or num_classes < 2:
            raise ValueError("Invalid in_channels, num_classes, or window_length")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.window_length = int(window_length)
        self.use_relu6 = bool(use_relu6)
        self._is_fused = False

        self.quant = QuantStub()
        blocks: list[ConvBNActBlock] = []
        cur_channels = self.in_channels
        cur_length = self.window_length

        for c_out, k_size, stride in zip(conv_channels, kernel_sizes, strides):
            c_out_int = int(c_out)
            k_int = int(k_size)
            s_int = int(stride)
            pad = k_int // 2
            cur_length = compute_conv1d_output_length(
                length_in=cur_length,
                kernel_size=k_int,
                stride=s_int,
                padding=pad,
            )
            if cur_length < 1:
                raise ValueError(
                    f"Temporal dimension collapsed (<1) at Conv1d(k={k_int}, s={s_int}) "
                    f"for window_length={window_length}"
                )
            blocks.append(
                ConvBNActBlock(
                    in_channels=cur_channels,
                    out_channels=c_out_int,
                    kernel_size=k_int,
                    stride=s_int,
                    use_relu6=self.use_relu6,
                )
            )
            cur_channels = c_out_int

        self.blocks = nn.ModuleList(blocks)
        self.final_temporal_length = cur_length
        # Static AvgPool1d replaces AdaptiveAvgPool1d for strict ONNX/TFLM lowering.
        self.global_pool = nn.AvgPool1d(kernel_size=self.final_temporal_length, stride=1)
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(cur_channels, self.num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits of shape ``(B, num_classes)`` from ``(B, C, T)``."""
        x = self.quant(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> "IMUNet":
        """Fold ``Conv1d + BatchNorm1d`` in every block in-place for PTQ/QAT.

        Note:
            PyTorch ``fuse_modules`` does not fuse ``ReLU6`` into ``Conv+BN``;
            only ``["conv", "bn"]`` is folded while ``ReLU6`` remains separate.
        """
        if self.training:
            raise RuntimeError("fuse_model() must be called while model is in eval() mode.")
        if self._is_fused:
            return self

        for block in self.blocks:
            fuse_modules(block, ["conv", "bn"], inplace=True)
        self._is_fused = True
        return self

    def export_architecture_config(self) -> dict[str, Any]:
        """Inspect live layer widths so pruned checkpoints reconstruct identically."""
        conv_channels = [int(block.conv.out_channels) for block in self.blocks]
        kernel_sizes = [int(block.conv.kernel_size[0]) for block in self.blocks]
        strides = [int(block.conv.stride[0]) for block in self.blocks]
        return {
            "architecture": "imu_1d_cnn",
            "in_channels": int(self.blocks[0].conv.in_channels),
            "num_classes": int(self.classifier.out_features),
            "window_length": int(self.window_length),
            "conv_channels": conv_channels,
            "kernel_sizes": kernel_sizes,
            "strides": strides,
            "dropout": float(self.dropout.p),
            "use_relu6": self.use_relu6,
        }


def build_imu_net(cfg: dict[str, Any]) -> IMUNet:
    """Construct an ``IMUNet`` instance from a validated YAML or model dict."""
    model_cfg = cfg["model"] if "model" in cfg else cfg
    arch = model_cfg.get("architecture", "imu_1d_cnn")
    if arch != "imu_1d_cnn":
        raise ValueError(f"Unsupported architecture for IMUNet builder: '{arch}'")

    return IMUNet(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        window_length=int(model_cfg["window_length"]),
        conv_channels=model_cfg["conv_channels"],
        kernel_sizes=model_cfg["kernel_sizes"],
        strides=model_cfg["strides"],
        dropout=float(model_cfg.get("dropout", 0.15)),
        use_relu6=bool(model_cfg.get("use_relu6", True)),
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-friendly dictionary."""
        payload = asdict(self)
        return payload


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
                # MACs = C_out * L_out * (C_in / groups) * K
                c_out = int(output.shape[1])
                l_out = int(output.shape[2])
                c_in_per_group = int(module.in_channels // module.groups)
                k = int(module.kernel_size[0])
                macs = c_out * l_out * c_in_per_group * k * int(output.shape[0])
            elif isinstance(module, nn.Conv2d):
                # MACs = C_out * H_out * W_out * (C_in / groups) * K_h * K_w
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


def _print_baseline_summary() -> None:
    """Print layer-by-layer and aggregate footprint summary for default IMUNet."""
    model = IMUNet()
    profile = profile_model(model, input_shape=(1, 6, 128))
    print("=== IMUNet Baseline Profile (input=(1, 6, 128)) ===")
    print(f"Total Params        : {profile.total_params:,}")
    print(f"FP32 Weight Size    : {profile.weight_kb_fp32:.2f} KB ({profile.weight_bytes_fp32:,} B)")
    print(f"Est. INT8 Flash Size: {profile.weight_kb_int8_est:.2f} KB ({profile.weight_bytes_int8_est:,} B)")
    print(f"Total MACs          : {profile.total_macs:,}")
    print(
        f"Peak Activation SRAM: {profile.peak_sram_kb_fp32:.2f} KB FP32 / "
        f"{profile.peak_sram_kb_int8:.2f} KB INT8 "
        f"({profile.peak_activation_elements:,} elems @ {profile.peak_sram_layer})"
    )
    print("\nLayer Breakdown:")
    for layer in profile.layer_breakdown:
        print(
            f"  - {layer.name:<14} {layer.op_type:<10} "
            f"{str(layer.input_shape):<14} -> {str(layer.output_shape):<14} | "
            f"MACs={layer.macs:>7,} | SRAM_FP32={layer.sram_bytes_fp32 / 1024:>5.2f} KB"
        )


if __name__ == "__main__":
    _print_baseline_summary()
