"""Read-only EuroSAT validation diagnostic for the historical seed-42 snapshot."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import build_dataloaders
from deployment.inference import predict
from eval.benchmark import compute_classification_metrics
from eval.robustness import (
    STAGE3_MOD,
    _standardize_tensor,
    _unstandardize_tensor,
    apply_vision_perturbation,
    stratified_indices,
)
from models.quant_diagnostics import layer_errors
from utils.artifacts import _run_manifest, file_sha256, safe_load_checkpoint_payload
from utils.config import load_config
from utils.training import load_model_from_checkpoint


@torch.inference_mode()
def diagnose(root, cfg, n=300, seed=1729):
    meta = json.loads((root / "export_metrics.json").read_text())
    graph = "model_int8_qdq.onnx"
    parent = root / cfg["stages"]["retrain"]["checkpoint_name"]
    checkpoint = root / cfg["stages"]["quantize_qat"]["checkpoint_name"]
    if (
        file_sha256(root / graph) != meta["artifact_sha256"][graph]
        or file_sha256(checkpoint) != meta["source_sha256"]
    ):
        raise ValueError("Historical graph or checkpoint hash mismatch")
    state = safe_load_checkpoint_payload(checkpoint)
    if file_sha256(parent) != state["provenance"]["parents"][parent.name]:
        raise ValueError("Retrained parent mismatch")
    bundle = build_dataloaders(cfg)
    run = _run_manifest(cfg, bundle)
    for field in ("splits", "standardizer", "class_names"):
        if (
            run[field] != meta["provenance"]["run"][field]
            or run[field] != state["provenance"]["run"][field]
        ):
            raise ValueError("Historical input provenance mismatch")
    fp = load_model_from_checkpoint(safe_load_checkpoint_payload(parent), device="cpu").eval()
    qat = STAGE3_MOD.load_quantized_model_from_checkpoint(state).eval()
    val = bundle.datasets["val"]
    ids = stratified_indices(val.y, n, seed)
    x, y = val.x[ids].numpy(), val.y[ids].numpy()
    raw = _unstandardize_tensor(x, bundle.standardizer)
    report = dict(
        split="val",
        samples=len(ids),
        seed=seed,
        validation_sha256=run["splits"]["val"]["sha256"],
        model_sha256=meta["artifact_sha256"][graph],
        standardizer=run["standardizer"],
        roundtrip_max=float(np.abs(_standardize_tensor(raw, bundle.standardizer) - x).max()),
        raw_range=[float(raw.min()), float(raw.max())],
        calibration=layer_errors(fp, qat, bundle.calibration_loader),
        cases={},
    )
    for sigma in (0, 0.02, 0.05, 0.10):
        unbounded = raw + np.random.default_rng(seed).normal(0, sigma, raw.shape).astype(np.float32)
        clipped = apply_vision_perturbation(raw, "radiometric_noise", sigma, seed=seed)
        for key, images in [(str(sigma), clipped)] + (
            [("unclipped_control", unbounded)] if sigma == 0.10 else []
        ):
            z = _standardize_tensor(images, bundle.standardizer)
            tensor = torch.from_numpy(z)
            loader = DataLoader(TensorDataset(tensor, torch.from_numpy(y)), batch_size=16)

            def classify(model, batches=loader):
                return torch.cat([model(b).argmax(1) for b, _ in batches]).numpy()

            eager = classify(qat)
            ort = np.stack(list(predict(root, {"models": {"affine": graph}}, "affine", z))).argmax(
                1
            )
            scores = {
                name: compute_classification_metrics(
                    y, pred, num_classes=len(bundle.class_names), class_names=bundle.class_names
                )
                for name, pred in (("fp32", classify(fp)), ("int8", eager), ("ort", ort))
            }
            report["cases"][key] = dict(
                metrics=scores,
                agreement=float(np.mean(eager == ort)),
                outside_fraction=float(np.mean((unbounded < 0) | (unbounded > 1))),
                layers=layer_errors(fp, qat, loader),
            )
    return report


def plot_diagnostic(report, path):
    import matplotlib.pyplot as plt

    xs = [0, 0.02, 0.05, 0.10]
    cases = [report["cases"][str(s)] for s in xs]
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "eurosat-validation"}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        fig.suptitle(
            f"EuroSAT RGB  ·  simulated noise  ·  {report['samples']} validation images",
            weight="bold",
        )
        colors = ["#075985", "#c2410c", "#0f766e"]
        for i, (name, label) in enumerate(
            (("fp32", "Retrained FP32"), ("int8", "QAT INT8"), ("ort", "ORT QDQ"))
        ):
            values = [100 * c["metrics"][name]["macro_f1"] for c in cases]
            axes[0].plot(
                xs, values, color=colors[i], marker="o", ms=9 - 3 * i, lw=3 - i, label=label
            )
        for i, (name, label) in enumerate(
            (("input", "Input"), ("conv_3", "Last convolution"), ("classifier", "Classifier"))
        ):
            axes[1].plot(
                xs,
                [100 * c["layers"][name]["saturation_rate"] for c in cases],
                marker="o",
                color=colors[i],
                label=label,
            )
        for ax, title in zip(axes, ("Macro-F1 (%)", "Saturation (%)"), strict=True):
            ax.set(xticks=xs, xlabel="Gaussian σ in [0, 1] RGB units", ylabel=title, ylim=(0, None))
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    cfg = load_config("configs/research/gpu_sbc_eurosat_research.yaml")
    root = Path("artifacts/gpu_sbc_eurosat_research_v1/ablation_runs/seed_42/06_qat_int8")
    result = diagnose(root, cfg)
    if args.plot:
        plot_diagnostic(result, args.plot)
    print(json.dumps(result, allow_nan=False))
