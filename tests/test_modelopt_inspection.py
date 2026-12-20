"""Synthetic detailed inspector records. No CUDA or physical qualification."""

import copy

import pytest

from deployment.modelopt_inspection import inspect_projection

ARCH = dict(
    in_channels=3,
    image_size=8,
    conv_channels=[8],
    strides=[2],
    kernel_sizes=[3],
    num_classes=2,
    use_relu6=True,
)
BLOCK = "/blocks.0/conv/Conv"
CLIP = "/blocks.0/act/Clip"
POOL = "/global_pool/GlobalAveragePool"
HEAD = "/classifier/Conv"
FLAT = "/flatten/Flatten"
OPS = {
    BLOCK: "Conv",
    BLOCK + "/BiasAdd": "Add",
    CLIP: "Clip",
    POOL: "GlobalAveragePool",
    HEAD: "Conv",
    HEAD + "/BiasAdd": "Add",
    FLAT: "Flatten",
}


def layer(kind, names, before, after, *, x="Int8", y="Int8", **kwargs):
    return dict(
        Name=names[0],
        LayerType=kind,
        Metadata="".join(f"[ONNX Layer: {n}]" for n in names),
        Inputs=[{"Dimensions": before, "Format/Datatype": x}],
        Outputs=[{"Dimensions": after, "Format/Datatype": y}],
        **kwargs,
    )


@pytest.fixture
def layers():
    common = dict(
        HasBias=1,
        HasResidual=0,
        Groups=1,
        HasDynamicBias=0,
        HasDynamicFilter=0,
        Dilation=[1, 1],
        ParameterType="Convolution",
    )
    return [
        layer(
            "CaskConvolution",
            [BLOCK, BLOCK + "/BiasAdd", CLIP, "/a/QuantizeLinear"],
            [1, 3, 8, 8],
            [1, 8, 4, 4],
            Kernel=[3, 3],
            Stride=[2, 2],
            PrePadding=[1, 1],
            PostPadding=[1, 1],
            Activation="CLIPPED_RELU",
            Weights=dict(Count=216, Type="Int8"),
            Bias=dict(Count=8, Type="Float"),
            OutMaps=8,
            **common,
        ),
        layer(
            "CaskPooling",
            [POOL],
            [1, 8, 4, 4],
            [1, 8, 1, 1],
            PoolingType="AVERAGE",
            WindowSize=[4, 4],
            Stride=[1, 1],
            PrePadding=[0, 0],
            PostPadding=[0, 0],
        ),
        layer(
            "CaskConvolution",
            [HEAD, HEAD + "/BiasAdd"],
            [1, 8, 1, 1],
            [1, 2, 1, 1],
            y="Float",
            Kernel=[1, 1],
            Stride=[1, 1],
            PrePadding=[0, 0],
            PostPadding=[0, 0],
            Activation="NONE",
            Weights=dict(Count=16, Type="Int8"),
            Bias=dict(Count=2, Type="Float"),
            OutMaps=2,
            **common,
        ),
        layer("NoOp", [FLAT], [1, 2, 1, 1], [1, 2], x="Float", y="Float"),
    ]


def test_reconciliation_does_not_promote_mixed_precision(layers):
    report = inspect_projection(layers, OPS, ARCH)
    assert not report["unreconciled"] and not report["deployment_qualified"]
    assert not report["verified_formats"] and HEAD in report["fallback"]
    assert report["layers"][2]["operands"] == dict(
        inputs=["int8"], weights="int8", bias="fp32", outputs=["fp32"]
    )
    assert report["layers"][1]["status"] == "matched"
    assert not report["unresolved_operand_types"]
    layers[2]["Bias"]["Type"] = "Unknown"
    assert HEAD in inspect_projection(layers, OPS, ARCH)["unresolved_operand_types"]
    layers[1]["Inputs"][0]["Format/Datatype"] = "Float"
    assert POOL in inspect_projection(layers, OPS, ARCH)["fallback"]


@pytest.mark.parametrize(
    ("index", "fields"),
    [
        (0, dict(Activation="NONE")),
        (0, dict(HasResidual=1)),
        (1, dict(PoolingType="MAX")),
        (1, dict(WindowSize=[3, 3])),
        (2, dict(Bias=dict(Type="Float", Count=1))),
        (2, dict(Weights=dict(Type="Int8", Count=8))),
        (2, dict(Weights=dict(Type="Int8", Count=16, Role="residual"))),
        (2, dict(HasDynamicFilter=1)),
        (2, dict(Activation="CLIPPED_RELU")),
        (3, dict(LayerType="kgen")),
    ],
)
def test_unresolved_fusion_even_when_float_fallback_masks_it(layers, index, fields):
    layers[index].update(fields)
    assert layers[index]["Name"] in inspect_projection(layers, OPS, ARCH)["unreconciled"]


def test_reject_duplicate_missing_and_foreign_owners(layers):
    duplicate = copy.deepcopy(layers[2])
    duplicate["Name"] = "second"
    assert HEAD in inspect_projection(layers + [duplicate], OPS, ARCH)["unreconciled"]
    assert POOL in inspect_projection(layers[:1] + layers[2:], OPS, ARCH)["unreconciled"]
    layers[2]["Metadata"] += "[ONNX Layer: /hidden/Add]"
    assert HEAD in inspect_projection(layers, OPS, ARCH)["unreconciled"]
