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

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules

from models.profiler import (  # noqa: F401
    _BUFFER_ALLOCATING_OPS,
    LayerProfile,
    ModelProfile,
    _estimate_folded_int8_weight_bytes,
    compute_macs,
    count_parameters,
    estimate_peak_sram_bytes,
    profile_model,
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

    def fuse_model(self) -> IMUNet:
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
