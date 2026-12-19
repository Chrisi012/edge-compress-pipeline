"""Bounded single-seed validation screen. Deployment still requires target qualification."""

import argparse
import copy
import importlib.util
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from data import build_dataloaders
from eval.ablation_cache import cache_identity
from eval.pareto_sweep import stage0, stage1, stage2, stage3, stage4
from eval.robustness import (
    DEFAULT_IMU_PERTURBATIONS,
    DEFAULT_VISION_PERTURBATIONS,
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
from utils.artifacts import (
    StageArtifactManager,
    _digest,
    atomic_write_json,
    file_sha256,
    split_digest,
)
from utils.config import load_config, validate_config
from utils.hardware import deployment_name
from utils.training import load_model_from_checkpoint


def select(rows, baseline, limit):
    """Reject clean regressions on either metric. Break exact ties by complexity and cost."""
    if type(limit) not in (int, float) or not 0 <= limit <= 100:
        raise ValueError("Invalid clean degradation limit in pp")
    eligible = []
    for row in rows:
        scores = [r["clean"][m] for r in (baseline, row) for m in ("accuracy", "macro_f1")]
        if not all(0 <= v <= 100 for v in [*scores, row["stress_f1_pct"]]):
            raise ValueError("Invalid screen metrics")
        row["clean_drop_pp"] = max(
            baseline["clean"][m] - row["clean"][m] for m in ("accuracy", "macro_f1")
        )
        row["clean_pass"] = row["clean_drop_pp"] <= limit
        if row["clean_pass"] and row.get("eligible", True):
            eligible.append(row)
    return min(
        eligible,
        key=lambda r: (-r["stress_f1_pct"], r["complexity"], r["train_gflops"], r["name"]),
        default=None,
    )


def _rejections(recovered, compliance):
    reasons = [] if recovered else ["recovery_failed"]
    if compliance["status"] == "infeasible":
        reasons.append("budget_violation")
    elif not compliance["feasible"] or compliance["status"] not in {
        "estimated_feasible",
        "measured_feasible",
    }:
        reasons.append("budget_unverified")
    return reasons


def _fp16_diagnostic(cfg, mgr, ckpt, bundle, evaluate, cost):
    """Test the shared FP parent once, outside the selected INT8 inventory."""
    gates = stage4.resolve_parity_thresholds(cfg)
    inputs, labels, _ = stage4._validation_probes(bundle, gates.eval_samples)
    with tempfile.TemporaryDirectory(dir=mgr.experiment_dir) as tmp:
        path = Path(tmp) / "model_fp16.onnx"
        stage4.export_vision_fp_onnx(
            arch_config=ckpt["arch_config"],
            folded_state=stage4._resolve_fp32_folded_state(cfg, mgr, ckpt),
            onnx_path=path,
            fp16=True,
            opset_version=int(cfg["stages"]["export_edge"].get("onnx_opset", 17)),
            eval_inputs=inputs,
            eval_labels=labels,
            seed=cfg["experiment"]["seed"],
            thresholds=gates,
        )
        return evaluate("fp16", path, 0, cost, "ort_fp16")


def _matched_controls(rows):
    by_key = {(r["scratch"], r["alpha"], r["temperature"], r["augmented"]): r for r in rows}
    pairs = []
    for (scratch, alpha, temp, aug), treated in by_key.items():
        if not aug:
            continue
        control = by_key[scratch, alpha, temp, False]
        if any(treated[k] != control[k] for k in ("train_gflops", "epochs", "incremental_gflops")):
            raise ValueError("Unmatched augmentation control")
        pairs.append(
            dict(
                augmented=treated["name"],
                control=control["name"],
                incremental_gflops=treated["incremental_gflops"],
                wall_delta_sec=treated["fit_seconds"] - control["fit_seconds"],
                clean_f1_delta_pp=treated["clean"]["macro_f1"] - control["clean"]["macro_f1"],
                selection_delta_pp=treated["stress_f1_pct"] - control["stress_f1_pct"],
                confirmation_delta_pp=treated["confirmation_f1_pct"]
                - control["confirmation_f1_pct"],
                shifted_delta_pp=treated["shifted_f1_pct"] - control["shifted_f1_pct"],
            )
        )
    return pairs


def run_screen(cfg, root, limit, *, cap=128):
    validate_config(cfg)
    if (
        type(limit) not in (int, float)
        or not 0 <= limit <= 100
        or not all(s["enabled"] for s in cfg["stages"].values())
    ):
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
    # Keep the original ranking panel. Reserve new RNG streams and a distinct
    # severity panel exclusively for post-selection bias diagnostics.
    extended = DEFAULT_IMU_PERTURBATIONS if esp else DEFAULT_VISION_PERTURBATIONS
    panels = {
        "selection": (policy, 7937),
        "confirmation": (policy, 17937),
        "shifted": ({k: levels[1] for k, levels in extended.items()}, 27937),
    }
    draws = {
        panel: {k: dict(severity=v, seed=offset + i) for i, (k, v) in enumerate(levels.items())}
        for panel, (levels, offset) in panels.items()
    }

    def realize(panel):
        return {
            k: perturb_normalized(probe, bundle.standardizer, k, s["severity"], s["seed"])
            for k, s in draws[panel].items()
        }

    stresses = realize("selection")
    opts = dict(num_classes=len(bundle.class_names), class_names=bundle.class_names)
    stages = cfg["stages"]
    train_count = len(bundle.datasets["train"])
    grid = [(0.0, 1.0), (0.25, 2.0), (0.25, 4.0), (0.5, 2.0), (0.5, 4.0)]
    methods = ("minmax", "histogram", "percentile", "qat")

    def inputs():
        return cache_identity(cfg, bundle, stages["prune"]["target_ratio"], True)

    identity = inputs()
    plan = dict(
        protocol="adaptive-v2",
        inputs_sha256=_digest(identity),
        configuration_sha256=identity["configuration_sha256"],
        backend=identity["quantization_backend"],
        order_seed=identity["run"]["order_seed"],
        stages=stages,
        recovery_grid=dict(scratch=[False, True], augmented=[False, True]),
        compression=list(methods),
        selected_artifact=deployment_name(cfg),
        diagnostics=["per_channel_histogram"]
        + (["fp16"] if not esp and stages["export_edge"].get("export_onnx_fp16", True) else []),
        ranking=[
            "clean_accuracy_and_f1_gate",
            "mean_selection_macro_f1",
            "simpler",
            "lower_training_cost",
            "name",
        ],
        draw_plan=draws,
        sampling_seed=1729,
        claim_eligible=False,
        seed=cfg["experiment"]["seed"],
        split="val",
        validation_sha256=split_digest(val),
        stress_indices=ids.tolist(),
        stress_policy=policy,
        kd_grid=[list(item) for item in grid],
        clean_limit_pp=limit,
    )
    atomic_write_json(root / "plan.json", plan)

    def evaluate(name, model, complexity, cost, runtime="eager", *, panel=None):
        def metrics(x, y):
            if runtime == "eager":
                d = _eval_pytorch_numpy(model, x, y, **opts)
            elif runtime == "litert":
                d = _eval_litert_numpy(model, x, y, **opts)
            else:
                d = _eval_ort_numpy(model, x, y, fp16=runtime == "ort_fp16", **opts)
            if d is None:
                raise ImportError(f"Missing requested runtime for {name}")
            return {k: 100 * d[k] for k in ("accuracy", "macro_f1")}

        if panel is not None:
            return {k: metrics(x, val.y[ids].numpy())["macro_f1"] for k, x in panel.items()}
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
    reference = model
    baseline = evaluate("baseline", reference, 0, base_cost)
    baseline["fit_seconds"] = base_time
    t = time.perf_counter()
    stage1.run(cfg, base, bundle, validation_only=True)
    prune_time = time.perf_counter() - t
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
                    incremental_gflops=cost,
                    alpha=alpha,
                    temperature=temp,
                    scratch=scratch,
                    augmented=augment,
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
    diagnostic_failures = {}
    decisions = {}
    export_seconds = {}
    for method in methods:
        qat = method == "qat"
        settings = _configure_stage3_quant(selected, observer=None if qat else method, run_qat=qat)
        mgr = fork(method, source, ["retrain"], settings)
        t = time.perf_counter()
        stage3.run(settings, mgr, bundle, validation_only=True)
        elapsed = time.perf_counter() - t
        ckpt = checkpoint(mgr, "quantize_qat")
        model = stage3.load_quantized_model_from_checkpoint(ckpt)
        rounds = quant["qat"]["epochs"] if qat else 0
        incremental = _estimate_train_gflops(compact, train_count, rounds)
        cost = parent["train_gflops"] + incremental
        entry = evaluate(method, model, int(qat), cost)
        entry.update(
            stage_seconds=elapsed, additional_epochs=rounds, incremental_gflops=incremental
        )
        variants.append(entry)
        reasons = [] if best else ["recovery_failed"]
        decisions[method] = dict(eligible=False, reasons=reasons)
        runtime = "litert" if esp else "ort"
        if importlib.util.find_spec("ai_edge_litert" if esp else "onnxruntime") is None:
            reasons.append("runtime_unavailable")
            failures[method] = f"{runtime} unavailable"
            continue
        if method == methods[0] and "fp16" in plan["diagnostics"]:
            try:
                variants.append(
                    _fp16_diagnostic(settings, mgr, ckpt, bundle, evaluate, parent["train_gflops"])
                )
            except (ValueError, RuntimeError, ImportError) as exc:
                diagnostic_failures["fp16"] = str(exc)
        t = time.perf_counter()
        try:
            export = stage4.run(settings, mgr, bundle, validation_only=True, screen_only=True)
        except (ExportQualityError, RuntimeError, ImportError) as exc:
            reasons.append(
                "runtime_unavailable" if isinstance(exc, ImportError) else "export_failed"
            )
            failures[method] = str(exc)
            continue
        finally:
            export_seconds[method] = time.perf_counter() - t
        hw = export["hardware"]
        reasons[:] = _rejections(best is not None, hw["compliance"])
        # A target's clean predictions cannot qualify host-only perturbed scores.
        if cfg.get("optimization",{}).get("require_measured"):
            reasons.append("target_stress_unverified")
        decisions[method].update(checks=hw["compliance"]["checks"])
        try:
            row = evaluate(
                method, mgr.experiment_dir / hw["resources"]["filename"], int(qat), cost, runtime
            )
        except ImportError as exc:
            reasons.append("runtime_unavailable")
            failures[method] = str(exc)
            continue
        row.update(
            eligible=not reasons,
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
        diagnostic_failures["per_channel_histogram"] = str(exc)
    winner = select(exports, baseline, limit)
    for row in exports:
        decision = decisions[row["name"]]
        if not row["clean_pass"]:
            decision["reasons"].append("clean_gate_failed")
        decision["eligible"] = row["eligible"] = not decision["reasons"]

    # Freeze ranking before generating any confirmation input. No fallback or
    # reselection is allowed when new draws expose a regression.
    selected_name = winner["name"] if winner else None
    search_seconds = time.perf_counter() - start
    for label in ("confirmation", "shifted"):
        panel = realize(label)
        for row in [baseline, pruned, *candidates, *exports]:
            if row is baseline:
                artifact = reference
            elif row is pruned:
                artifact = student
            elif row["runtime"] == "eager":
                mgr = configs[row["name"]][1]
                artifact = load_model_from_checkpoint(checkpoint(mgr, "retrain"), device="cpu")
            else:
                artifact = root / row["name"] / plan["selected_artifact"]
                if file_sha256(artifact) != row["sha256"]:
                    raise ValueError("Changed screen artifact")
            scores = evaluate(
                row["name"],
                artifact,
                row["complexity"],
                row["train_gflops"],
                row["runtime"],
                panel=panel,
            )
            row[label] = scores
            row[label + "_f1_pct"] = float(np.mean(list(scores.values())))
            row[label + "_minus_selection_pp"] = row[label + "_f1_pct"] - row["stress_f1_pct"]
    if inputs() != identity or _digest(
        json.loads((root / "plan.json").read_text(encoding="utf-8"))
    ) != _digest(plan):
        raise ValueError("Changed adaptive plan or inputs")
    quant_rows = [r for r in variants if r["name"] in methods]
    costs = dict(
        shared_base_gflops=base_cost,
        base_seconds=base_time,
        pruning_seconds=prune_time,
        recovery_seconds=sum(r["fit_seconds"] for r in candidates),
        quantization_seconds=sum(r["stage_seconds"] for r in quant_rows),
        export_seconds=export_seconds,
        training_stage_seconds=base_time
        + sum(r["fit_seconds"] for r in candidates)
        + sum(r["stage_seconds"] for r in quant_rows if r["additional_epochs"] > 0),
        training_gflops=base_cost + sum(r["incremental_gflops"] for r in candidates + quant_rows),
        total_training_epochs=stages["train_base"]["epochs"]
        + epochs * len(candidates)
        + sum(r["additional_epochs"] for r in quant_rows),
        search_seconds=search_seconds,
        post_selection_seconds=time.perf_counter() - start - search_seconds,
    )
    result = dict(
        plan=plan,
        plan_sha256=_digest(plan),
        costs=costs,
        matched_controls=_matched_controls(candidates),
        recovery_outcome="passed" if best else "recovery_failed",
        decisions=decisions,
        diagnostic_failures=diagnostic_failures,
        baseline=baseline,
        pruned=pruned,
        recovery=candidates,
        compression_parent=parent["name"],
        comparisons=variants,
        exports=exports,
        failures=failures,
        provisional=True,
        selected=selected_name,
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
