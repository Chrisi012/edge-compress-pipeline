"""Opt-in NVIDIA symmetric Max PTQ from a pinned Stage 2 checkpoint. Validation only."""

import argparse
import copy
import importlib.metadata
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch

from data import build_dataloaders
from deployment.inference import ort_session
from deployment.modelopt_graph import inspect_qdq, separate_conv_bias
from deployment.modelopt_layout import LAYOUT, export_layout
from models import profile_model
from models.graph_geometry import verify_geometry
from stages.export.integrity import probe_identity, resolve_parity_thresholds
from stages.export.onnx_export import _accumulator_bias, _build_probe_batch
from stages.export.quality import ExportQualityError, ParityAudit, paired_quality, validation_probes
from utils.artifacts import (
    _digest,
    _normalized_stage_cfg,
    _run_manifest,
    atomic_write_json,
    file_sha256,
    safe_load_checkpoint_payload,
)
from utils.config import load_config, validate_config
from utils.reproducibility import set_deterministic_seed
from utils.training import load_model_from_checkpoint

PROFILE = "nvidia-modelopt-max"
GRAPH = "modelopt_max_qdq.onnx"
ROOT = Path(__file__).resolve().parents[1]


def verify_parent(cfg, checkpoint, bundle):
    """Allow a pinned earlier producer, never borrow its runtime or change its split."""
    provenance = checkpoint["provenance"]
    original = provenance["run"]
    subset = SimpleNamespace(
        datasets={k: bundle.datasets[k] for k in ("calibration", "val")},
        class_names=bundle.class_names,
        standardizer=bundle.standardizer,
    )
    current = _run_manifest(cfg, subset)
    for field, value in current.items():
        if field == "implementation":
            continue
        if field in {"ordered_indices_sha256", "splits", "samplers"}:
            if all(original[field][k] == v for k, v in value.items()):
                continue
        elif original.get(field) == value:
            continue
        raise ValueError(f"FP32 checkpoint provenance mismatch: {field}")
    if checkpoint["extra"]["standardizer"] != current["standardizer"]:
        raise ValueError("Inconsistent checkpoint standardizer")
    parent = provenance["direct_parent"]
    if (
        not isinstance(parent, dict)
        or parent["stage"] != "prune"
        or len(parent["sha256"]) != 64
        or provenance["parents"].get(parent["filename"]) != parent["sha256"]
    ):
        raise ValueError("Missing physical pruning lineage")
    for stage in ("train_base", "prune", "retrain"):
        stored = (
            provenance["stage_sha256"]
            if stage == "retrain"
            else provenance["ancestor_stage_hashes"][stage]
        )
        if stored != _digest(_normalized_stage_cfg(stage, cfg["stages"][stage], cfg)):
            raise ValueError(f"FP32 checkpoint provenance mismatch: {stage}")
    return current


def _calibrate(model, images, batch_size, device):
    # Lazy import keeps ModelOpt plugins out of ordinary Torch quantization.
    import modelopt.torch.quantization as mtq

    recipe = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    if recipe["algorithm"] != "max":
        raise ValueError("Expected ModelOpt Max calibration")
    recipe_id = _digest(recipe)
    seen = 0

    def observe(candidate):
        nonlocal seen
        candidate.eval()
        for x in images.split(batch_size):
            if not torch.isfinite(candidate(x.to(device))).all():
                raise ValueError("Nonfinite calibration output")
            seen += len(x)

    native = mtq.quantize(copy.deepcopy(model).eval().fuse_model(), recipe, observe)
    if not seen or seen != len(images):
        raise ValueError("Expected one full calibration pass")
    return native.eval(), recipe_id


def _export_cpu(model, sample, path, arch):
    # Never trace CUDA tensors. Keep the independent native model on its original device.
    cpu = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(
        cpu,
        sample.cpu(),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["logits"],
        do_constant_folding=True,
    )
    graph = onnx.load(path, load_external_data=False)
    separate_conv_bias(graph)
    scales = inspect_qdq(graph, arch)
    params = dict(cpu.named_parameters())
    # PR #19's grid is diagnostic here. ModelOpt adds the full bias in FP32.
    bias_errors = {}
    for i, block in enumerate(cpu.blocks):
        key = f"blocks.{i}.conv"
        bias = block.conv.bias.detach()
        projected = _accumulator_bias(bias, scales[key + ".input"], scales[key + ".weight"])
        bias_errors[key] = float((projected - bias).abs().max())
    for tensor in graph.graph.initializer:
        if tensor.name not in params:
            raise ValueError(f"Unexpected serialized parameter {tensor.name}")
        expected = params[tensor.name].detach().numpy()
        if tensor.name.endswith(".conv.bias"):
            expected = expected.reshape(1, -1, 1, 1)
        if not np.array_equal(onnx.numpy_helper.to_array(tensor), expected):
            raise ValueError(f"Changed serialized parameter {tensor.name}")
    for key, scale in scales.items():
        quantizer = cpu.get_submodule(key + "_quantizer")
        expected = quantizer.amax.detach().reshape(-1).numpy() / 127
        if not np.array_equal(expected, np.asarray(scale).reshape(-1)):
            raise ValueError(f"Serialized scale differs from Max calibration at {key}")
    onnx.save(graph, path)
    return scales, bias_errors


def _compare(reference, native, graph, labels, gates):
    # Floating logits have no output quantization step. The affine conversion contract
    # cannot authorize this profile. Apply existing classification guards independently.
    audit = ParityAudit()
    for leg, left, right in (
        ("fp32_to_native", reference, native),
        ("fp32_to_graph", reference, graph),
        ("native_to_graph", native, graph),
    ):
        if (
            left.shape != right.shape
            or len(left) != len(labels) + 2
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise ValueError(f"Invalid validation or edge logits for {leg}")
        result = paired_quality(left[:-2], right[:-2], labels)
        result["edge_max_abs_diff"] = float(np.abs(left[-2:].astype(float) - right[-2:]).max())
        audit.compare(GRAPH, leg, result, gates, floating=leg == "native_to_graph")
    audit.finish_artifact()
    return audit.comparisons[GRAPH]


def verify_inventory(directory, expected_sha256):
    manifest = directory / "manifest.json"
    if file_sha256(manifest) != expected_sha256:
        raise ValueError("Native inventory digest mismatch")
    evidence = json.loads(manifest.read_bytes())
    if (
        evidence["profile"] != PROFILE
        or evidence["deployment_qualified"] is not False
        or file_sha256(directory / GRAPH) != evidence["graph_sha256"]
    ):
        raise ValueError("Native graph inventory mismatch")
    if "tensorrt_layout" in evidence:
        layout = evidence["tensorrt_layout"]
        if (
            layout["canonical_sha256"] != evidence["graph_sha256"]
            or layout["graph_sha256"] != file_sha256(directory / LAYOUT)
            or layout["deployment_qualified"] is not False
        ):
            raise ValueError("TensorRT graph inventory mismatch")
    return evidence


def _cuda_extension_loaded():
    from modelopt.torch.quantization.extensions import get_cuda_ext

    return getattr(get_cuda_ext, "extension", None) is not None


@torch.no_grad()
def run(
    cfg, checkpoint_path, checkpoint_sha256, output, *, device, bundle=None, tensorrt_layout=False
):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    cfg = copy.deepcopy(cfg)
    validate_config(cfg)
    if cfg["target"]["name"] != "gpu_sbc" or cfg["model"]["architecture"] != "edge_vision_2d_cnn":
        raise ValueError("ModelOpt requires gpu_sbc EdgeVisionNet")
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested ModelOpt device unavailable")
    if file_sha256(checkpoint_path) != checkpoint_sha256:
        raise ValueError("FP32 checkpoint digest mismatch")
    checkpoint = safe_load_checkpoint_payload(checkpoint_path)
    if checkpoint["stage"] != "retrain" or file_sha256(checkpoint_path) != checkpoint_sha256:
        raise ValueError("Expected pinned Stage 2 FP32 checkpoint")
    if checkpoint["arch_config"]["architecture"] != "edge_vision_2d_cnn" or any(
        t.is_floating_point() and t.dtype != torch.float32
        for t in checkpoint["model_state_dict"].values()
    ):
        raise ValueError("Expected FP32 EdgeVisionNet parameters")
    seed = checkpoint["seed"]
    cfg["experiment"]["seed"] = seed
    set_deterministic_seed(seed, True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    gates = resolve_parity_thresholds(cfg)
    fp = load_model_from_checkpoint(checkpoint, device).eval()
    if bundle is None:
        bundle = build_dataloaders(cfg)
    current = verify_parent(cfg, checkpoint, bundle)
    images = bundle.datasets["calibration"].x
    if not len(images) or not torch.isfinite(images).all():
        raise ValueError("Invalid calibration split")
    x, y, indices = validation_probes(bundle, gates.eval_samples)
    probes = _build_probe_batch(tuple(x[:1].shape), eval_inputs=x, seed=seed, max_samples=len(x))
    batch = current["samplers"]["calibration"]["batch_size"]
    native, recipe = _calibrate(fp, images, batch, device)
    samples = probes.to(device).split(1)
    reference = torch.cat([fp(b) for b in samples]).cpu().numpy()
    simulated = torch.cat([native(b) for b in samples]).cpu().numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".tmp_export_") as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        path = stage / GRAPH
        scales, bias_errors = _export_cpu(native, probes[:1], path, checkpoint["arch_config"])
        shape = tuple(probes[:1].shape)
        profile = profile_model(fp, shape)
        verify_geometry(path, checkpoint["arch_config"], shape, profile)
        session = ort_session(str(path))
        graph = np.concatenate(
            [session.run(None, {"image": b.numpy()})[0] for b in probes.split(1)]
        )
        comparisons = _compare(reference, simulated, graph, y, gates)
        lock = ROOT / "locks/modelopt" / ("cu132.txt" if torch.version.cuda else "cpu.txt")
        evidence = dict(
            schema_version=1,
            profile=PROFILE,
            seed=seed,
            deployment_qualified=False,
            floating_output_contract="pending",
            affine_conversion="not_applicable",
            checkpoint_sha256=checkpoint_sha256,
            producer=checkpoint["provenance"],
            arch_config=checkpoint["arch_config"],
            data=current,
            recipe_sha256=recipe,
            profile_lock=lock.name,
            profile_lock_sha256=file_sha256(lock),
            source_sha256=_digest(
                {
                    name: file_sha256(ROOT / "deployment" / name)
                    for name in ("modelopt_ptq.py", "modelopt_graph.py", "modelopt_layout.py")
                }
            ),
            calibration="max",
            device=device,
            tf32=False,
            modelopt_cuda_extension_loaded=device == "cuda" and _cuda_extension_loaded(),
            torch_version=str(torch.__version__),
            gpu=torch.cuda.get_device_name() if device == "cuda" else None,
            packages={
                k: importlib.metadata.version(k)
                for k in ("nvidia-modelopt", "onnx", "onnxruntime", "numpy")
            },
            export_device="cpu",
            opset=17,
            ort="CPUExecutionProvider/ORT_ENABLE_BASIC/1",
            graph_sha256=file_sha256(path),
            graph_bytes=path.stat().st_size,
            macs=profile.total_macs,
            signed_zero_point=0,
            scales=scales,
            conv_bias="fp32_add_before_activation",
            int32_bias_projection_max_abs_by_layer=bias_errors,
            probe_sha256=probe_identity(x, y, indices, seed),
            validation_indices=indices,
            gates=gates.to_dict(),
            comparisons=comparisons,
        )
        if tensorrt_layout:
            evidence["tensorrt_layout"] = export_layout(
                path, checkpoint["arch_config"], probes.numpy(), graph
            )
        manifest = atomic_write_json(stage / "manifest.json", evidence)
        digest = file_sha256(manifest)
        verify_inventory(stage, digest)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=[PROFILE])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument(
        "--tensorrt-layout",
        action="store_true",
        help="Also export the ORT-checked 1x1 classifier layout for inspection",
    )
    args = parser.parse_args()
    try:
        digest = run(
            load_config(args.config),
            args.checkpoint,
            args.checkpoint_sha256,
            args.output,
            device=args.device,
            tensorrt_layout=args.tensorrt_layout,
        )
    except ExportQualityError as exc:
        print(
            json.dumps(
                dict(
                    status="rejected",
                    checkpoint_sha256=args.checkpoint_sha256,
                    diagnostics=exc.diagnostics,
                ),
                allow_nan=False,
            )
        )
        raise SystemExit(2) from exc
    evidence = verify_inventory(args.output, digest)
    print(
        json.dumps(
            dict(
                manifest_sha256=digest,
                seed=evidence["seed"],
                deployment_qualified=False,
                comparisons=evidence["comparisons"],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
