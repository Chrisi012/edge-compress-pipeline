"""Streaming validation diagnostics at quantized operator boundaries."""

import copy
import math

import torch
import torch.nn.functional as F


@torch.inference_mode()
def layer_errors(reference, quantized, loader):
    """Compare QAT/PTQ activations with the retrained FP32 network.

    Endpoint occupancy includes natural zeros. Saturation counts values whose
    rounded pre-requantization code would be outside the representable range.
    """
    quantized.cpu().eval()
    stats = {}
    handles = []
    baseline = {}

    def record(name):
        def hook(module, inputs, output):
            baseline[name] = output.detach().clone()

        return hook

    def compare(name):
        def hook(module, inputs, output):
            x = inputs[0]
            if name == "input":
                raw = x
            elif name == "classifier":
                raw = F.linear(x.dequantize(), module.weight().dequantize(), module.bias())
            else:
                conv = F.conv1d if x.ndim == 3 else F.conv2d
                raw = conv(
                    x.dequantize(),
                    module.weight().dequantize(),
                    module.bias(),
                    module.stride,
                    module.padding,
                    module.dilation,
                    module.groups,
                )
            if not torch.isfinite(raw).all() or not torch.isfinite(baseline[name]).all():
                raise ValueError(f"Non-finite diagnostic inputs at {name}")
            if not math.isfinite(output.q_scale()) or output.q_scale() <= 0:
                raise ValueError(f"Invalid scale at {name}")
            codes = torch.round(raw.double() / output.q_scale()) + output.q_zero_point()
            q = output.int_repr()
            limits = torch.iinfo(q.dtype)
            error = (output.dequantize().double() - baseline[name]).abs()
            if not torch.isfinite(error).all() or not torch.isfinite(codes).all():
                raise ValueError(f"Invalid quantization diagnostics at {name}")
            item = stats.setdefault(
                name,
                dict(
                    elements=0,
                    abs_sum=0.0,
                    max_abs=0.0,
                    endpoints=0,
                    saturated=0,
                    ref_sum=0.0,
                    ref_sq_sum=0.0,
                ),
            )
            item["elements"] += q.numel()
            item["ref_sum"] += baseline[name].double().sum().item()
            item["ref_sq_sum"] += baseline[name].double().square().sum().item()
            item["abs_sum"] += error.sum().item()
            item["max_abs"] = max(error.max().item(), item["max_abs"])
            item["endpoints"] += int(((q == limits.min) | (q == limits.max)).sum())
            item["saturated"] += int(((codes < limits.min) | (codes > limits.max)).sum())

        return hook

    folded = copy.deepcopy(reference).cpu().eval()
    folded.fuse_model()
    pairs = [("input", folded.quant, quantized.quant)]
    pairs.extend(
        (f"conv_{i}", ref.conv, q.conv)
        for i, (ref, q) in enumerate(zip(folded.blocks, quantized.blocks, strict=True))
    )
    pairs.append(("classifier", folded.classifier, quantized.classifier))
    try:
        for name, ref, q in pairs:
            handles.append(ref.register_forward_hook(record(name)))
            handles.append(q.register_forward_hook(compare(name)))
        for x, _ in loader:
            folded(x.cpu())
            quantized(x.cpu())
    finally:
        for handle in handles:
            handle.remove()
    if len(stats) != len(pairs):
        raise ValueError("Missing quantization observations")
    for item in stats.values():
        n = item["elements"]
        item["reference_mean"] = item.pop("ref_sum") / n
        item["reference_sd"] = (
            max(0, item.pop("ref_sq_sum") / n - item["reference_mean"] ** 2) ** 0.5
        )
        item["mae"] = item.pop("abs_sum") / n
        item["saturation_rate"] = item["saturated"] / n
        item["endpoint_rate"] = item["endpoints"] / n
    return stats
