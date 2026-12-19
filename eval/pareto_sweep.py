"""Validation-only, constrained multi-objective search over structured pruning."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate

from data import build_dataloaders
from eval.runtime import runtime_score, score_export
from models.liveness import deployment_memory
from models.profiler import profile_model
from stages.export.integrity import resolve_parity_thresholds
from stages.export.quality import ExportQualityError
from utils.artifacts import StageArtifactManager, _run_manifest, file_sha256, split_digest
from utils.config import load_config, validate_config
from utils.hardware import (
    BUDGETS,
    deployment_name,
    measurement_context,
    rank_candidates,
    read_measurements,
)
from utils.reproducibility import set_deterministic_seed
from utils.training import evaluate_classifier, load_model_from_checkpoint

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")
stage2 = importlib.import_module("stages.2_retrain")
stage3 = importlib.import_module("stages.3_quantize_qat")
stage4 = importlib.import_module("stages.4_export_edge")
DEFAULT_SWEEP_RATIOS = (0.50, 0.70, 0.80, 0.85)


def _baseline(cfg, manager, bundle, root):
    name = cfg["stages"]["train_base"]["checkpoint_name"]
    if not manager.checkpoint_exists(name):
        # A cold sweep owns its baseline. Concurrent jobs never share a writer.
        if not cfg["stages"]["train_base"]["enabled"]:
            raise FileNotFoundError(manager.checkpoint_path(name))
        manager = StageArtifactManager("baseline", root)
        stage0.run(cfg, manager, bundle, validation_only=True)
    manager.bind_run(cfg, bundle)
    checkpoint = manager.load_checkpoint(name)
    model = load_model_from_checkpoint(checkpoint, device="cpu")
    profile = profile_model(model, bundle.input_shape)
    val = evaluate_classifier(model, bundle.val_loader, device="cpu")
    path = manager.checkpoint_path(name)
    return path, dict(
        channels=list(checkpoint["arch_config"]["conv_channels"]),
        params=profile.total_params,
        macs=profile.total_macs,
        validation_accuracy_pct=100 * val["accuracy"],
        sha256=file_sha256(path),
    )


def _candidate(cfg, bundle, root, baseline, ratio, round_to, min_channels):
    # repr is round-trip unique, including ratios mapping to identical channel widths.
    key = f"ratio_{ratio!r}"
    manager = StageArtifactManager(key, root)
    run = copy.deepcopy(cfg)
    stages = run["stages"]
    for name, stage in stages.items():
        stage["enabled"] = name != "train_base"
    stages["prune"].update(target_ratio=ratio, round_to=round_to, min_channels=min_channels)
    run["experiment"].update(name=key, artifacts_dir=str(root))
    manager.save_metrics("candidate_config.json", run)
    shutil.copy2(baseline, manager.checkpoint_path(stages["train_base"]["checkpoint_name"]))
    pruned, trained, quant, export = [
        stage.run(run, manager, bundle, validation_only=True)
        for stage in (stage1, stage2, stage3, stage4)
    ]
    resources = export["hardware"]["resources"]
    path = manager.experiment_dir / resources["filename"]
    point = dict(
        id=key,
        run_dir=key,
        target_ratio=ratio,
        channels=pruned["after_channels"],
        validation=score_export(cfg, bundle, path, split="val", manager=manager),
        resources=resources,
        params=quant["total_params"],
        macs=resources["macs"],
        peak_sram_int8_kb=quant["peak_sram_kb_int8"],
        deployed_size_kb=resources["artifact_bytes"] / 1024,
        pruned_only_acc_pct=100 * pruned["val_accuracy"],
        retrained_fp32_acc_pct=100 * trained["best_val_accuracy"],
        int8_qat_acc_pct=100 * quant["val_accuracy"],
        diagnostics=quant.get("diagnostics"),
        order_seed=cfg["experiment"].get("order_seed", cfg["experiment"]["seed"]),
    )
    if path.suffix == ".onnx":
        point["onnx_int8_qdq_kb"] = point["deployed_size_kb"]
        point["compact_exports"] = {
            k: {
                field: v[field] for field in ("original_bytes", "onnx_size_bytes", "folded_weights")
            }
            for k, v in export.items()
            if k.startswith("onnx_compact_")
        }
    else:
        point["int8_tflite_flash_kb"] = point["deployed_size_kb"]
    manager.save_metrics("candidate.json", dict(
        point, inventory_sha256=file_sha256(manager.metrics_path("export_inventory.json"))
    ))
    return point


def plot_pareto_frontier(report: dict[str, Any], output_path: str | Path) -> Path:
    """Project the full constrained fronts without connecting unrelated points."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    points = report["points"]
    if not points:
        raise ValueError("Cannot plot empty sweep")
    metric = report["selection"]["metric"]
    dims = [
        ("macs", "Compute · kMAC", 1000),
        ("model_bytes", "Model storage · KiB", 1024),
        ("sram_bytes", "SRAM · KiB", 1024),
    ]
    for name, label in (("latency_ms", "Latency · ms"), ("energy_mj", "Energy · mJ")):
        if any(p["compliance"]["checks"][name]["value"] is not None for p in points):
            dims.append((name, label, 1))
    fig, axes = plt.subplots(1, len(dims), figsize=(4.35 * len(dims), 4.7), sharey=True)
    styles = {
        "Selected": ("*", "#0b766b", 190),
        "Front 1": ("o", "#2563ba", 64),
        "Dominated": ("o", "#94a3b8", 54),
        "Infeasible": ("X", "#c84337", 82),
        "Unverified": ("s", "#c67d14", 56),
    }
    for ax, (field, label, divisor) in zip(axes, dims):
        ax.grid(color="#e2e8f0", linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel(label, labelpad=9)
        seen = {}
        for p in sorted(points, key=lambda x: x["target_ratio"]):
            check = p["compliance"]["checks"][field]
            if check["value"] is None:
                continue
            x, y = check["value"] / divisor, p["validation"][metric] * 100
            kind = (
                "Selected"
                if p["id"] == report["selection"]["selected_id"]
                else "Front 1"
                if p["rank"] == 1
                else "Dominated"
                if p["rank"]
                else p["compliance"]["status"].capitalize()
            )
            marker, color, size = styles[kind]
            ax.scatter(
                x, y, marker=marker, color=color, s=size, zorder=4 if kind == "Selected" else 3
            )
            offset = seen.get((x, y), 0)
            seen[x, y] = offset + 1
            ax.annotate(
                f"{p['target_ratio']:.4%}".rstrip("%").rstrip("0").rstrip(".") + "%",
                (x, y),
                xytext=(0, 11 + 12 * offset),
                ha="center",
                textcoords="offset points",
                fontsize=8,
                color="#334155",
            )
        ax.margins(x=0.18, y=0.28)
        cap = points[0]["compliance"]["checks"][field]["limit"]
        if cap is not None and ax.get_xlim()[0] < cap / divisor < ax.get_xlim()[1]:
            ax.axvline(cap / divisor, color="#c84337", ls="--", lw=1)
            ax.text(
                cap / divisor,
                0.03,
                f" Limit {cap / divisor:g}",
                color="#a92d22",
                transform=ax.get_xaxis_transform(),
                fontsize=8,
            )
    axes[0].set_ylabel(f"Validation {metric.replace('_', ' ')} (%)")
    handles = [
        axes[0].scatter([], [], marker=m, color=c, s=s, label=k) for k, (m, c, s) in styles.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(
        f"{report['target'].upper()}    /    Constrained pruning search",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.88,
        "Labels show requested pruning · " + report["evidence_label"],
        ha="center",
        color="#475569",
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.80, wspace=0.14)
    fig.savefig(out, dpi=165)
    plt.close(fig)
    return out


def _finish(cfg, report, root, manager, plot_path):
    points = report["points"]
    campaign = read_measurements(cfg)
    selection = rank_candidates(points, cfg, campaign)
    if not selection["selected_id"]:
        selection["status"] = "no_feasible_solution"
    report["unmatched_measurements"] = sorted(
        set(campaign) - {p["resources"]["sha256"] for p in points}
    )
    template = dict(
        target=cfg["target"]["name"],
        runtime=cfg["target"]["runtime"],
        device_id=cfg.get("optimization", {}).get("device_id", ""),
        batch_size=1,
        context=measurement_context(cfg) if "measurement_context" in cfg.get("optimization", {}) else None,
        records=[
            dict(artifact_sha256=key) for key in sorted({p["resources"]["sha256"] for p in points})
        ],
    )
    (root / "measurement_template.json").write_text(
        json.dumps(template, indent=2), encoding="utf-8"
    )
    selected = next((p for p in points if p["id"] == selection["selected_id"]), None)
    if selected:
        selection["artifact"] = str(
            Path(report["candidate_root"]) / selected["run_dir"] / selected["resources"]["filename"]
        )
        selection["sha256"] = selected["resources"]["sha256"]
        selection["status"] = selected["compliance"]["status"]
        selection["runtime"] = selected["validation"]["runtime"]
        selection["provisional"] = selected["validation"]["provisional"]
    evidence = (
        "Includes device measurements"
        if any(p["compliance"]["measured"] for p in points)
        else "File sizes and estimates only"
    )
    report.update(
        selection=selection,
        evidence_label=evidence,
        report_dir=str(root),
        optimization=cfg.get("optimization", {}),
        limits=cfg["target"],
    )
    headers = [
        "Prune",
        "Channels",
        "Val acc %",
        "Val F1 %",
        "MACs",
        "ONNX INT8 (KB)" if report["target"] == "gpu_sbc" else "TFLite model (KiB)",
        "Firmware (KiB)" if report["target"] == "esp32" else "Engine (KiB)",
        "SRAM KiB",
        "Arena KiB",
        "ms",
        "mJ",
        "Compliance",
        "Front",
        "Blocked by",
    ]
    rows = []
    for p in points:
        checks = p["compliance"]["checks"]

        def cell(key, unit=1, checks=checks):
            item = checks[key]
            if item["value"] is None:
                return "—"
            return f"{item['value'] / unit:.4g} ({item['source']})"

        rows.append(
            [
                f"{p['target_ratio'] * 100:g}%",
                str(p["channels"]),
                100 * p["validation"]["accuracy"],
                100 * p["validation"]["macro_f1"],
                p["macs"],
                cell("model_bytes", 1024),
                cell("firmware_flash_bytes" if cfg["target"]["name"] == "esp32" else "flash_bytes", 1024)
                if p["compliance"].get("firmware_flash_bytes") or p["compliance"].get("engine_plan_bytes")
                else "—",
                cell("sram_bytes", 1024),
                cell("arena_bytes", 1024),
                cell("latency_ms"),
                cell("energy_mj"),
                p["compliance"]["status"],
                p["rank"],
                ", ".join(k for k, v in checks.items() if v["verdict"] in ("fail", "unknown")),
            ]
        )
    table = tabulate(rows, headers=headers, tablefmt="github", floatfmt=".3f")
    selected_label = selection["selected_id"] or "none eligible"
    runtime = ", ".join(sorted({p["validation"]["runtime"] for p in points})) or "none"
    md = (
        f"# {report['target']} optimization\n\nSelected **{selected_label}** by validation "
        f"{selection['metric']} with costs {', '.join(selection['minimize'])}. "
        f"{evidence}. KB denotes 1024 bytes.\n\n"
        f"0% (FP32 Base) validation accuracy {report['baseline_fp32']['validation_accuracy_pct']:.2f}%. "
        f"Candidate runtime {runtime}. Provisional selection: {selection.get('provisional', 'n/a')}.\n\n{table}\n"
    )
    for rejected in report.get("rejected_exports", []):
        md += f"\nRejected ratio {rejected['target_ratio']} — {rejected['reason']}\n"
    report["markdown_table"] = table
    report["plot_path"] = str(plot_pareto_frontier(report, root / "frontier.png")) if points else None
    if plot_path and points:
        dest = Path(plot_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.resolve() != Path(report["plot_path"]).resolve():
            shutil.copyfile(report["plot_path"], dest)
    for folder in (root, manager.experiment_dir):
        # Publish latest aliases atomically. Re-scored reports reference the source binaries.
        for name, data in [
            ("pareto_sweep.json", json.dumps(report, indent=2, allow_nan=False)),
            ("pareto_table.md", md),
        ]:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=folder, delete=False, encoding="utf-8"
            ) as f:
                f.write(data)
            Path(f.name).replace(folder / name)
    print(md, root)
    return report


def run_pareto_sweep(
    cfg: dict,
    ratios: Sequence[float] = DEFAULT_SWEEP_RATIOS,
    round_to: int | None = None,
    min_channels: int | None = None,
    plot_path: str | Path | None = None,
    *,
    rescore: Path | None = None,
) -> dict:
    target = cfg["target"]["name"]
    if target not in {"esp32", "gpu_sbc"}:
        raise ValueError(f"Unsupported Pareto sweep target '{target}'")
    validate_config(cfg, search=True)
    read_measurements(cfg)
    exp = cfg["experiment"]
    manager = StageArtifactManager(exp["name"], exp.get("artifacts_dir", "artifacts"))
    base = manager.experiment_dir / "pareto_runs"
    base.mkdir(exist_ok=True)
    if rescore:
        report = json.loads(Path(rescore).read_text(encoding="utf-8"))
        if (
            report["target"] != target
            or report["limits"]["runtime"] != cfg["target"]["runtime"]
            or report["experiment"] != exp["name"]
            or report["split"] != "val"
        ):
            raise ValueError("Incompatible sweep identity")
        if report["seed"] != exp["seed"]:
            raise ValueError("Incompatible sweep seed")
        bundle = build_dataloaders(cfg)
        if report.get("reproducibility") != _run_manifest(cfg, bundle):
            raise ValueError("Incompatible sweep dataset or implementation")
        if report.get("validation_sha256") != split_digest(bundle.datasets["val"]):
            raise ValueError("Incompatible sweep validation split")
        # Reports and candidate folders can move together between hosts.
        adjacent = Path(rescore).parent
        if all((adjacent / p["run_dir"] / "candidate.json").is_file() for p in report["points"]):
            report["candidate_root"] = str(adjacent)
        for p in report["points"]:
            resource = p["resources"]
            folder = Path(report["candidate_root"]) / p["run_dir"]
            saved = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
            config = json.loads((folder / "candidate_config.json").read_text(encoding="utf-8"))
            if resolve_parity_thresholds(config) != resolve_parity_thresholds(cfg):
                raise ValueError("Export parity gates changed. Re-export before rescoring.")
            if config["experiment"].get("order_seed", exp["seed"]) != exp.get(
                "order_seed", exp["seed"]
            ) or any(config[key] != cfg[key] for key in ("dataset", "model")):
                raise ValueError("Incompatible sweep dataset or model")
            if (
                p["validation"].get("host", p["validation"]) != saved["validation"].get("host", saved["validation"])
                or p["id"] != saved["id"]
                or any(v != resource[k] for k, v in saved["resources"].items() if k != "memory")
            ):
                raise ValueError("Candidate evidence changed")
            path = folder / resource["filename"]
            if (
                resource["filename"] != deployment_name(cfg)
                or file_sha256(path) != resource["sha256"]
            ):
                raise ValueError("Deployment binary or profile changed")
            manager = StageArtifactManager(folder.name, folder.parent)
            verified = stage4.verify_export_artifacts(config, manager, bundle)
            inventory = file_sha256(manager.metrics_path("export_inventory.json"))
            actual = verified["hardware"]["resources"]
            if (inventory != saved["inventory_sha256"]
                    or p["macs"] != actual["macs"]
                    or p["channels"] != verified["arch_config"]["conv_channels"]
                    or any(resource.get(k) != v for k,v in actual.items() if k != "memory")):
                raise ValueError("Changed deployment evidence")
            host = saved["validation"].get("host", saved["validation"]).copy()
            host.pop("missing_target_evidence", None)
            p["validation"] = runtime_score(cfg, bundle, resource["sha256"], host)
            resource["memory"] = deployment_memory(
                path, cfg.get("optimization", {}).get("workspace_bytes")
            )
        root = base / Path(tempfile.mkdtemp(dir=base, prefix="rescore_")).name
        return _finish(cfg, report, root, manager, plot_path)
    pruning = cfg["stages"]["prune"]
    round_to = pruning.get("round_to", 2) if round_to is None else round_to
    min_channels = pruning.get("min_channels", 4) if min_channels is None else min_channels
    if any(type(n) is not int or n < 1 for n in (round_to, min_channels)):
        raise ValueError("round_to and min_channels must be positive integers")
    ratios = tuple(float(r) for r in ratios)
    if not ratios or len(set(ratios)) != len(ratios) or not all(0 < r < 0.95 for r in ratios):
        raise ValueError("Expected distinct pruning ratios in (0, 0.95)")
    root = base / Path(tempfile.mkdtemp(dir=base, prefix="sweep_")).name
    set_deterministic_seed(exp["seed"], exp.get("deterministic", True))
    bundle = build_dataloaders(cfg)
    baseline, info = _baseline(cfg, manager, bundle, root)
    points, failures = [], []
    for ratio in ratios:
        try:
            points.append(_candidate(cfg, bundle, root, baseline, ratio, round_to, min_channels))
        except ExportQualityError as exc:
            failures.append(dict(target_ratio=ratio, status="infeasible", reason=str(exc)))
    report = dict(
        experiment=exp["name"],
        target=target,
        split="val",
        validation_sha256=split_digest(bundle.datasets["val"]),
        reproducibility=_run_manifest(cfg, bundle),
        round_to=round_to,
        min_channels=min_channels,
        candidate_root=str(root),
        rejected_exports=failures,
        baseline_fp32=info,
        points=points,
        seed=exp["seed"],
    )
    return _finish(cfg, report, root, manager, plot_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ratios", type=float, nargs="+", default=DEFAULT_SWEEP_RATIOS)
    parser.add_argument("--round-to", type=int)
    parser.add_argument("--min-channels", type=int)
    parser.add_argument("--plot-path", type=Path)
    parser.add_argument(
        "--rescore", type=Path, help="Re-evaluate an existing sweep without training"
    )
    parser.add_argument("--runtime-validation")
    parser.add_argument("--measurements", help="Target performance JSON file")
    parser.add_argument("--device-id")
    parser.add_argument("--experiment-name")
    parser.add_argument("--artifacts-dir")
    parser.add_argument("--require-measured", action="store_true")
    for key, _ in BUDGETS.values():
        parser.add_argument("--" + key.replace("_", "-"), type=float)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    if args.experiment_name:
        cfg["experiment"]["name"] = args.experiment_name
    if args.artifacts_dir:
        cfg["experiment"]["artifacts_dir"] = args.artifacts_dir
    if args.require_measured:
        cfg.setdefault("optimization", {})["require_measured"] = True
    for key, _ in BUDGETS.values():
        if getattr(args, key) is not None:
            cfg["target"][key] = getattr(args, key)
    for key in ("measurements", "runtime_validation", "device_id"):
        if getattr(args, key):
            cfg.setdefault("optimization", {})[key] = getattr(args, key)
    report = run_pareto_sweep(
        cfg, args.ratios, args.round_to, args.min_channels, args.plot_path, rescore=args.rescore
    )
    return 0 if report["selection"]["selected_id"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
