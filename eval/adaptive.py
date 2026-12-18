"""Bounded single-seed validation screen. Deployment still requires target qualification."""

import argparse
import copy
import importlib.util
import shutil
import time
from pathlib import Path

import numpy as np

from data import build_dataloaders
from eval.pareto_sweep import stage0, stage1, stage2, stage3, stage4
from eval.robustness import (
    IMU_TRAIN,
    VISION_TRAIN,
    _eval_litert_numpy,
    _eval_ort_numpy,
    _eval_pytorch_numpy,
    perturb_normalized,
    stratified_indices,
)
from eval.run_ablation import _configure_stage3_quant, _estimate_train_gflops
from models import profile_model
from stages.export.quality import ExportQualityError
from utils.artifacts import StageArtifactManager, atomic_write_json, split_digest
from utils.config import load_config, validate_config
from utils.training import load_model_from_checkpoint


def select(rows, baseline, limit):
    """Reject clean regressions on either metric. Break exact ties by complexity and cost."""
    if not 0 <= limit <= 100:
        raise ValueError("Invalid clean degradation limit in pp")
    eligible = []
    for row in rows:
        row["clean_drop_pp"] = max(
            baseline["clean"][m] - row["clean"][m] for m in ("accuracy", "macro_f1")
        )
        if row["clean_drop_pp"] <= limit and row.get("eligible", True):
            eligible.append(row)
    return min(
        eligible,
        key=lambda r: (-r["stress_f1_pct"], r["complexity"], r["train_gflops"], r["name"]),
        default=None,
    )


def run_screen(cfg, root, limit, *, cap=128):
    validate_config(cfg)
    if not 0 <= limit <= 100 or not all(s["enabled"] for s in cfg["stages"].values()):
        raise ValueError("Provide a clean limit and enable all stages for a fresh screen")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    bundle = build_dataloaders(cfg)
    val = bundle.datasets["val"]
    esp = cfg["target"]["name"] == "esp32"
    policy = IMU_TRAIN if esp else VISION_TRAIN
    ids = stratified_indices(val.y, cap, 1729, getattr(val, "subject_ids", None))
    probe = val.x[ids].numpy()
    stresses = {
        k: perturb_normalized(probe, bundle.standardizer, k, v, 7937 + i)
        for i, (k, v) in enumerate(policy.items())
    }
    opts = dict(num_classes=len(bundle.class_names), class_names=bundle.class_names)
    stages = cfg["stages"]
    train_count = len(bundle.datasets["train"])
    grid = [(0.0, 1.0), (0.25, 2.0), (0.25, 4.0), (0.5, 2.0), (0.5, 4.0)]
    plan = dict(
        seed=cfg["experiment"]["seed"],
        split="val",
        validation_sha256=split_digest(val),
        stress_indices=ids.tolist(),
        stress_policy=policy,
        kd_grid=grid,
        clean_limit_pp=limit,
    )
    atomic_write_json(root / "plan.json", plan)

    def evaluate(name, model, complexity, cost, runtime="eager"):
        def metrics(x, y):
            if runtime == "eager":
                d = _eval_pytorch_numpy(model, x, y, **opts)
            elif runtime == "litert":
                d = _eval_litert_numpy(model, x, y, **opts)
            else:
                d = _eval_ort_numpy(model, x, y, fp16=runtime == "ort_fp16", **opts)
            if d is None:
                raise ValueError(f"Missing requested runtime for {name}")
            return {k: 100 * d[k] for k in ("accuracy", "macro_f1")}

        clean = metrics(val.x.numpy(), val.y.numpy())
        scores = {k: metrics(x, val.y[ids].numpy())["macro_f1"] for k, x in stresses.items()}
        return dict(
            name=name,
            clean=clean,
            stress=scores,
            stress_f1_pct=float(np.mean(list(scores.values()))),
            complexity=complexity,
            train_gflops=cost,
            runtime=runtime,
        )

    def checkpoint(manager, key):
        return manager.load_checkpoint(stages[key]["checkpoint_name"])

    def fork(name, source, keys, settings):
        mgr = StageArtifactManager(name, root)
        for key in keys:
            f = stages[key]["checkpoint_name"]
            shutil.copy2(source.checkpoint_path(f), mgr.checkpoint_path(f))
        settings["experiment"].update(name=name, artifacts_dir=str(root))
        mgr.save_metrics("candidate_config.json", settings)
        return mgr

    base = StageArtifactManager("reference", root)
    t = time.perf_counter()
    stage0.run(cfg, base, bundle, validation_only=True)
    base_time = time.perf_counter() - t
    model = load_model_from_checkpoint(checkpoint(base, "train_base"), device="cpu")
    full = profile_model(model, bundle.input_shape).total_macs
    base_cost = _estimate_train_gflops(full, train_count, stages["train_base"]["epochs"])
    baseline = evaluate("baseline", model, 0, base_cost)
    baseline["fit_seconds"] = base_time
    stage1.run(cfg, base, bundle, validation_only=True)
    student = load_model_from_checkpoint(checkpoint(base, "prune"), device="cpu")
    compact = profile_model(student, bundle.input_shape).total_macs
    pruned = evaluate("pruned", student, 1, base_cost)
    candidates = []
    configs = {}
    epochs = stages["retrain"]["epochs"]
    for scratch in (False, True):
        for augment in (False, True):
            for alpha, temp in grid:
                name = f"{'scratch' if scratch else 'prune'}_aug{int(augment)}_a{alpha}_t{temp}"
                current = copy.deepcopy(cfg)
                retrain = current["stages"]["retrain"]
                retrain.update(
                    compact_scratch=scratch,
                    robust_augmentation=augment,
                    distillation=dict(enabled=alpha > 0, alpha=alpha, temperature=temp),
                )
                mgr = fork(name, base, ["train_base", "prune"], current)
                t = time.perf_counter()
                stage2.run(current, mgr, bundle, validation_only=True)
                elapsed = time.perf_counter() - t
                fp = load_model_from_checkpoint(checkpoint(mgr, "retrain"), device="cpu")
                requires_base = not scratch or bool(alpha)
                cost = _estimate_train_gflops(
                    compact, train_count, epochs, teacher_macs=full if alpha else 0
                )
                row = evaluate(
                    name,
                    fp,
                    int(not scratch) + int(augment) + int(bool(alpha)),
                    cost + base_cost * requires_base,
                )
                row.update(
                    fit_seconds=elapsed,
                    requires_teacher=bool(alpha),
                    epochs=epochs,
                    standalone_fit_seconds=elapsed + requires_base * base_time,
                )
                candidates.append(row)
                configs[name] = (current, mgr)
    best = select(candidates, baseline, limit)
    # Screen compression on the strongest recovery even if none cleared the clean gate.
    parent = best or max(candidates, key=lambda r: r["stress_f1_pct"])
    selected, source = configs[parent["name"]]
    fp = load_model_from_checkpoint(checkpoint(source, "retrain"), device="cpu")
    quant = stages["quantize_qat"]
    variants = []
    exports = []
    failures = {}
    for method in ("minmax", "histogram", "percentile", "qat"):
        qat = method == "qat"
        settings = _configure_stage3_quant(selected, observer=None if qat else method, run_qat=qat)
        mgr = fork(method, source, ["retrain"], settings)
        t = time.perf_counter()
        stage3.run(settings, mgr, bundle, validation_only=True)
        elapsed = time.perf_counter() - t
        model = stage3.load_quantized_model_from_checkpoint(checkpoint(mgr, "quantize_qat"))
        rounds = quant["qat"]["epochs"] if qat else 0
        cost = parent["train_gflops"] + _estimate_train_gflops(compact, train_count, rounds)
        entry = evaluate(method, model, int(qat), cost)
        entry.update(stage_seconds=elapsed, additional_epochs=rounds)
        variants.append(entry)
        try:
            export = stage4.run(settings, mgr, bundle, validation_only=True)
        except ExportQualityError as exc:
            failures[method] = str(exc)
            continue
        hw = export["hardware"]
        if (
            not esp
            and not any(r["name"] == "fp16" for r in variants)
            and "model_fp16.onnx" in export["artifact_sha256"]
        ):
            variants.append(
                evaluate(
                    "fp16",
                    mgr.experiment_dir / "model_fp16.onnx",
                    0,
                    parent["train_gflops"],
                    "ort_fp16",
                )
            )
        if esp and importlib.util.find_spec("ai_edge_litert") is None:
            failures[method] = "LiteRT unavailable"
            continue
        row = evaluate(
            method,
            mgr.experiment_dir / hw["resources"]["filename"],
            int(qat),
            cost,
            "litert" if esp else "ort",
        )
        row.update(
            eligible=hw["compliance"]["feasible"] and best is not None,
            feasibility=hw["compliance"]["status"],
            sha256=hw["resources"]["sha256"],
        )
        exports.append(row)
    try:
        channel = stage3.calibrate_ptq(
            fp,
            bundle.calibration_loader,
            "histogram",
            quant["ptq"]["calibration_batches"],
            quant["backend"],
            per_channel=True,
        )
        variants.append(evaluate("per_channel_histogram", channel, 1, parent["train_gflops"]))
    except (RuntimeError, NotImplementedError) as exc:
        if "channel" not in str(exc).lower() and "qscheme" not in str(exc).lower():
            raise
        failures["per_channel_histogram"] = str(exc)
    winner = select(exports, baseline, limit)
    result = dict(
        plan=plan,
        baseline=baseline,
        pruned=pruned,
        recovery=candidates,
        compression_parent=parent["name"],
        comparisons=variants,
        exports=exports,
        failures=failures,
        provisional=True,
        selected=winner["name"] if winner else None,
        outcome="selected" if winner else "no_feasible_solution",
        elapsed_seconds=time.perf_counter() - start,
    )
    atomic_write_json(root / "screen.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--clean-limit-pp", type=float, required=True)
    args = parser.parse_args()
    report = run_screen(load_config(args.config), args.output, args.clean_limit_pp)
    print(report["outcome"], report["selected"])
    raise SystemExit(0 if report["selected"] else 2)
