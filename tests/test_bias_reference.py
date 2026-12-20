"""Fixed arithmetic fixtures independent of the eager, ORT and LiteRT exporters."""

import numpy as np
import pytest
import torch

from deployment.inference import ort_session
from stages.export.onnx_export import (
    FoldedQDQIMUNet,
    FoldedQDQVisionNet,
    _accumulator_bias,
    use_signed_activations,
)


def test_bias_rounds_half_even_in_accumulator_units_per_output():
    bias = torch.tensor([0.125, -0.375, 0.625, -0.875])
    assert _accumulator_bias(bias, 0.5, 0.5).tolist() == [0, -0.5, 0.5, -1]
    assert _accumulator_bias(bias, 0.5, [0.5, 0.25, 0.125, 1]).tolist() == [0, -0.375, 0.625, -1]


@pytest.mark.parametrize("scale", [0, -1, 1e-50, float("nan"), float("inf"), [1], [1, 0]])
def test_invalid_bias_grid(scale):
    with pytest.raises(ValueError):
        _accumulator_bias(torch.ones(2), 1.0, scale)


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, float("inf"), float("nan")])
def test_accumulator_overflow_rejected(value):
    with pytest.raises(ValueError, match="overflow"):
        _accumulator_bias(torch.tensor([value], dtype=torch.float64), 1, 1)


def test_bias_at_int32_boundary_must_survive_float_serialization():
    with pytest.raises(ValueError, match="round-trip"):
        _accumulator_bias(torch.tensor([2**31 - 1], dtype=torch.float64), 1, 1)
    assert _accumulator_bias(torch.tensor([-2**31], dtype=torch.float64), 1, 1).item() == -(2**31)


def tiny_wrapper(vision=False):
    dim = 2 if vision else 1
    arch = dict(in_channels=1, conv_channels=[2], kernel_sizes=[1], strides=[1], num_classes=2)
    arch["image_size" if vision else "window_length"] = 2
    params = dict(
        input_scale=0.5,
        input_zero_point=128,
        blocks=[
            dict(
                conv_dim=dim,
                in_channels=1,
                out_channels=2,
                kernel_size=1,
                stride=1,
                padding=0,
                has_bias=True,
                weight_scale=[0.5, 0.25],
                weight_zero_point=0,
                output_scale=0.5,
                output_zero_point=128,
            )
        ],
        classifier=dict(
            in_features=2,
            out_features=2,
            weight_scale=0.25,
            weight_zero_point=0,
            output_scale=0.5,
            output_zero_point=128,
        ),
    )
    state = {
        "blocks.0.conv.weight": torch.ones(2, 1, *([1] * dim)),
        "blocks.0.conv.bias": torch.tensor([0.24, 0.188]),
        "classifier.weight": torch.eye(2),
        "classifier.bias": torch.zeros(2),
    }
    cls = FoldedQDQVisionNet if vision else FoldedQDQIMUNet
    return cls(arch, state, params).eval()


def test_requantization_and_pool_ties():
    model = tiny_wrapper()
    # Both biases round to 0.25. At the output grid, 0.75 rounds to 1.0, 0.25 to 0.
    block = model.blocks[0]
    assert block.conv.bias.tolist() == [0.25, 0.25]
    assert block(torch.tensor([[[0.0, 0.5]]])).tolist() == [[[0, 1], [0, 1]]]
    # Two distinct half steps must round to the adjacent even codes, not always up.
    pooled = model.global_pool(torch.tensor([[[0.0, 0.5], [0.5, 1.0]]]))
    assert block.act_fq(pooled).flatten().tolist() == [0, 1]


def test_signed_vision_reprojects_original_bias():
    model = tiny_wrapper(vision=True)
    use_signed_activations(model)
    # 0.188 rounds to one signed step, but two affine steps.
    assert model.blocks[0].conv.bias.tolist() == pytest.approx([32 / 127, 16 / 127])


def test_channelwise_grid_survives_onnx_serialization(tmp_path):
    model = tiny_wrapper()
    dest = tmp_path / "channelwise.onnx"
    sample = torch.tensor([[[0.0, 0.5]]])
    torch.onnx.export(
        model, sample, str(dest), input_names=["window"], opset_version=17, dynamo=False
    )
    result = ort_session(str(dest)).run(None, {"window": sample.numpy()})[0]
    np.testing.assert_array_equal(result, [[0.5, 0.5]])
