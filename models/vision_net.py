"""TensorRT / ONNX-friendly 2D-CNN for Edge GPU / SBC vision workloads.

Tensor Shapes & Operator Design:
    - Input batch ``x``: ``(B, C_in, H, W)`` float32 (default ``(B, 3, 32, 32)``).
    - Output logits ``z``: ``(B, K)`` float32 (default ``(B, 10)``).
    - Strictly uses operators lowered cleanly by TensorRT and ONNX Runtime:
      ``Conv2d``, ``BatchNorm2d``, ``ReLU6``/``ReLU``, ``AdaptiveAvgPool2d((1, 1))``,
      ``Flatten``, ``Dropout`` (training-only), and ``Linear``.

Analytical Baseline Footprint (``[32, 64, 128]``, ``k=[3,3,3]``, ``s=[2,2,2]``, ``32x32``, ``10`` classes):
    - Block 0 (``3->32, 32->16``):   ``864 + 64 = 928`` params,   ``221,184`` MACs
    - Block 1 (``32->64, 16->8``):   ``18,432 + 128 = 18,560`` params, ``1,179,648`` MACs
    - Block 2 (``64->128, 8->4``):   ``73,728 + 256 = 73,984`` params, ``1,179,648`` MACs
    - Classifier (``128->10``):      ``1,280 + 10 = 1,290`` params,  ``1,280`` MACs
    - Total: ``94,762`` params, ``2,581,760`` MACs, peak adjacent buffer at
      ``blocks.1.conv`` (``32*16*16 + 64*8*8 = 12,288`` elements = ``48.00 KB`` FP32 / ``12.00 KB`` INT8).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules


class Conv2dBNActBlock(nn.Module):
    """Fusable ``Conv2d -> BatchNorm2d -> ReLU6/ReLU`` building block.

    Submodules are named ``conv``, ``bn``, and ``act`` so eager quantization
    ``fuse_modules(block, ["conv", "bn"])`` and ``fuse_modules_qat`` fold
    BatchNorm statistics into ``Conv2d`` weights and biases cleanly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 2,
        use_relu6: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act: nn.Module = (
            nn.ReLU6(inplace=False) if use_relu6 else nn.ReLU(inplace=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, C_in, H_in, W_in)`` to ``(B, C_out, H_out, W_out)``."""
        return self.act(self.bn(self.conv(x)))


class EdgeVisionNet(nn.Module):
    """Lightweight 2D-CNN for Edge GPU / SBC deployment (TensorRT & ONNX Runtime)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        image_size: int = 32,
        conv_channels: Sequence[int] = (32, 64, 128),
        kernel_sizes: Sequence[int] = (3, 3, 3),
        strides: Sequence[int] = (2, 2, 2),
        dropout: float = 0.10,
        use_relu6: bool = True,
    ) -> None:
        super().__init__()
        if not (len(conv_channels) == len(kernel_sizes) == len(strides) > 0):
            raise ValueError(
                "conv_channels, kernel_sizes, and strides must be non-empty and equal length"
            )
        if image_size <= 0 or in_channels <= 0 or num_classes < 2:
            raise ValueError("Invalid in_channels, num_classes, or image_size")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.use_relu6 = bool(use_relu6)
        self._is_fused = False

        self.quant = QuantStub()
        blocks: list[Conv2dBNActBlock] = []
        cur_channels = self.in_channels
        cur_hw = self.image_size

        for c_out, k_size, stride in zip(conv_channels, kernel_sizes, strides):
            c_out_int = int(c_out)
            k_int = int(k_size)
            s_int = int(stride)
            pad = k_int // 2
            cur_hw = (cur_hw + 2 * pad - (k_int - 1) - 1) // s_int + 1
            if cur_hw < 1:
                raise ValueError(
                    f"Spatial dimension collapsed (<1) at Conv2d(k={k_int}, s={s_int}) "
                    f"for image_size={image_size}"
                )
            blocks.append(
                Conv2dBNActBlock(
                    in_channels=cur_channels,
                    out_channels=c_out_int,
                    kernel_size=k_int,
                    stride=s_int,
                    use_relu6=self.use_relu6,
                )
            )
            cur_channels = c_out_int

        self.blocks = nn.ModuleList(blocks)
        self.final_spatial_size = cur_hw
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(cur_channels, self.num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits ``(B, num_classes)`` from ``(B, C, H, W)`` images."""
        x = self.quant(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> EdgeVisionNet:
        """Fold ``Conv2d + BatchNorm2d`` in every block in-place for PTQ/QAT."""
        if self.training:
            raise RuntimeError("fuse_model() must be called while model is in eval() mode.")
        if self._is_fused:
            return self

        for block in self.blocks:
            fuse_modules(block, ["conv", "bn"], inplace=True)
        self._is_fused = True
        return self

    def export_architecture_config(self) -> dict[str, Any]:
        """Inspect live Conv2d channel widths so pruned checkpoints rebuild cleanly."""
        conv_channels = [int(block.conv.out_channels) for block in self.blocks]
        kernel_sizes = [int(block.conv.kernel_size[0]) for block in self.blocks]
        strides = [int(block.conv.stride[0]) for block in self.blocks]
        return {
            "architecture": "edge_vision_2d_cnn",
            "in_channels": int(self.blocks[0].conv.in_channels),
            "num_classes": int(self.classifier.out_features),
            "image_size": int(self.image_size),
            "conv_channels": conv_channels,
            "kernel_sizes": kernel_sizes,
            "strides": strides,
            "dropout": float(self.dropout.p),
            "use_relu6": self.use_relu6,
        }


def build_vision_net(cfg: dict[str, Any]) -> EdgeVisionNet:
    """Construct an ``EdgeVisionNet`` instance from a YAML or architecture config dict."""
    model_cfg = cfg["model"] if "model" in cfg else cfg
    arch = model_cfg.get("architecture", "edge_vision_2d_cnn")
    if arch != "edge_vision_2d_cnn":
        raise ValueError(f"Unsupported architecture for EdgeVisionNet builder: '{arch}'")

    return EdgeVisionNet(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        image_size=int(model_cfg["image_size"]),
        conv_channels=model_cfg["conv_channels"],
        kernel_sizes=model_cfg["kernel_sizes"],
        strides=model_cfg["strides"],
        dropout=float(model_cfg.get("dropout", 0.10)),
        use_relu6=bool(model_cfg.get("use_relu6", True)),
    )


if __name__ == "__main__":
    from models.profiler import profile_model

    net = EdgeVisionNet()
    prof = profile_model(net, input_shape=(1, 3, 32, 32))
    print("=== EdgeVisionNet Baseline Profile (input=(1, 3, 32, 32)) ===")
    print(f"Total Params        : {prof.total_params:,}")
    print(f"FP32 Weight Size    : {prof.weight_kb_fp32:.2f} KB")
    print(f"Est. INT8 Flash Size: {prof.weight_kb_int8_est:.2f} KB")
    print(f"Total MACs          : {prof.total_macs:,}")
    print(
        f"Peak Activation Mem : {prof.peak_sram_kb_fp32:.2f} KB FP32 / "
        f"{prof.peak_sram_kb_int8:.2f} KB INT8 (@ {prof.peak_sram_layer})"
    )
