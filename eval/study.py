"""Immutable validation evidence shared by final scoring entry points."""

import json
import math
from pathlib import Path

from eval.ablation_cache import cache_identity, load_seed
from utils.artifacts import _digest, atomic_write_json, file_sha256
from utils.hardware import deployment_name, matching_validation
from utils.reproducibility import loader_settings


def bind(path, payload, *, create=False):
    """Compare with independently reconstructed evidence. Never repair a changed freeze."""
    expected = dict(payload=payload, sha256=_digest(payload))
    if path.is_symlink():
        raise ValueError(f"Unsafe manifest {path}")
    if create and not path.exists():
        atomic_write_json(path, expected)
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"Missing or stale validation manifest {path}")
    return expected["sha256"]


def qualified(cfg, hardware, validation, size):
    compliance = hardware["compliance"]
    host = validation.get("host", validation)
    required = "litert_cpu" if cfg["target"]["name"] == "esp32" else "onnxruntime_cpu"
    opt = cfg.get("optimization", {})
    return (
        compliance.get("feasible") is True
        and compliance["status"] in {"estimated_feasible", "measured_feasible"}
        and (not opt.get("require_measured") or compliance["status"] == "measured_feasible")
        and matching_validation(cfg,compliance,validation)
        and not validation.get("missing_target_evidence")
        and (not opt.get("runtime_validation") or validation.get("provisional") is False)
        and host.get("runtime") == required
        and all(
            item.get("split") == "val"
            and item.get("samples") == size
            and all(math.isfinite(item[m]) and 0 <= item[m] <= 1 for m in ("accuracy", "macro_f1"))
            for item in (host, validation)
        )
    )


def seed_identity(identity, cfg, seed):
    exp = dict(cfg["experiment"], seed=seed)
    order = exp.get("order_seed", seed)
    run = dict(identity["run"], seed=seed, order_seed=order)
    run["samplers"] = {
        name: loader_settings(dict(cfg, experiment=exp), name) for name in run["splits"]
    }
    return dict(identity, run=run, seed=seed, order_seed=order)


def arm_layout(cfg, scratch):
    from eval.run_ablation import _resolve_non_minmax_observer

    obs, label = _resolve_non_minmax_observer(cfg)
    layout = [
        ("Baseline FP32", "00_base_fp32", "train_base"),
        ("+ Structured Pruning", "01_pruned", "prune"),
    ]
    if scratch:
        layout.append(("Compact From Scratch (FP32)", "01b_compact_scratch", "train_base"))
    return layout + [
        ("+ Retrain (CE only, KD disabled)", "02_retrain_ce", "retrain"),
        ("+ Retrain (CE + KD)", "03_retrain_kd", "retrain"),
        ("+ PTQ INT8 (MinMax)", "04_ptq_minmax", "quantize_qat"),
        (label, f"05_ptq_{obs}", "quantize_qat"),
        ("+ QAT INT8", "06_qat_int8", "quantize_qat"),
    ]


def study_panel(cfg, root, plan, identity, *, create=False):
    """Read back every validation cache and artifact before opening any test loader."""
    inputs = {k: v for k, v in identity.items() if k != "analysis_plan_sha256"}
    if plan.get("study_inputs_sha256") != _digest(inputs) or _digest(plan) != identity["analysis_plan_sha256"]:
        raise ValueError("Stale study inputs or analysis plan")
    layout = arm_layout(cfg, identity["compact_scratch"])
    if plan["arms"] != [name for name, _, _ in layout]:
        raise ValueError("Changed study arms")
    panel = {}
    ready = True
    filename = deployment_name(cfg)
    for seed in plan["seeds"]:
        folder = root / "ablation_runs" / f"seed_{seed}"
        result, hashes = load_seed(
            folder / "seed_result.json", cfg, seed_identity(identity, cfg, seed)
        )
        selection = result["validation_selection"]
        winner = selection["selected_configuration"]
        ranking = selection["validation_ranking"]
        if (
            selection["selection_split"] != "val"
            or winner != (ranking[0]["configuration"] if ranking else None)
            or result["order_seed"] != cfg["experiment"].get("order_seed", seed)
        ):
            raise ValueError("Invalid ablation cache: inconsistent validation decision")
        arms = {}
        for (name, subdir, stage), row in zip(layout, result["rows"], strict=True):
            checkpoint = cfg["stages"][stage]["checkpoint_name"]
            if row["configuration"] != name or f"{subdir}/{checkpoint}" not in hashes:
                raise ValueError("Invalid ablation cache: incomplete arm panel")
            arms[name] = dict(folder=subdir, checkpoint=checkpoint)
            if stage != "quantize_qat":
                continue
            hw, val = row["hardware"], row["validation_runtime"]
            res = hw["resources"]
            passed = (
                qualified(cfg, hw, val, identity["run"]["splits"]["val"]["samples"])
                and res.get("filename") == filename
                and hashes.get(f"{subdir}/{filename}") == res["sha256"]
            )
            if passed and (
                100 * val["accuracy"] != row["val_accuracy_pct"]
                or 100 * val["macro_f1"] != row["val_macro_f1_pct"]
            ):
                raise ValueError("Invalid ablation cache: inconsistent validation evidence")
            ready &= passed
            arms[name].update(
                qualified=passed,
                runtime=val,
                compliance=hw["compliance"],
                filename=filename,
                sha256=res["sha256"],
            )
        ready &= winner in arms and arms[winner].get("qualified", False)
        panel[str(seed)] = dict(
            winner=winner, arms=arms, artifacts=hashes, validation_sha256=_digest(result)
        )
    payload = dict(schema=1, plan=plan, identity=identity, panel=panel)
    path = root / "validation_freeze.json"
    if not ready:
        if not create or path.exists():
            raise ValueError("Incomplete or unqualified runtime panel")
        return None
    return bind(path, payload, create=create)


def replay_study(cfg, bundle, folders):
    """Validate the whole study, including siblings of the requested deployment."""
    root = folders[0].parent.parent
    plan = json.loads((root / "analysis_plan.json").read_text(encoding="utf-8"))
    expected = [root / "ablation_runs" / f"seed_{seed}" for seed in plan["seeds"]]
    if folders != expected:
        raise ValueError("Incomplete or reordered study seed panel")
    identity = cache_identity(cfg, bundle, plan["pruning_ratio"], plan["compact_scratch"])
    identity["analysis_plan_sha256"] = _digest(plan)
    bind(root / "study_identity.json", identity)
    study_panel(cfg, root, plan, identity)
    return json.loads((root / "validation_freeze.json").read_text(encoding="utf-8"))["payload"]


def single_panel(cfg, manager, bundle, export, *, create=False):
    """Qualify the pipeline's sole deployment and all its comparison checkpoints."""
    from eval.runtime import score_export

    if (cfg.get("research") or {}).get("seeds", [cfg["experiment"]["seed"]]) != [
        cfg["experiment"]["seed"]
    ]:
        raise ValueError("Use the complete ablation study for a multi-seed test")
    artifacts = dict(export["artifact_sha256"])
    for filename in ("export_inventory.json", "hardware_report.json"):
        artifacts[filename] = file_sha256(manager.metrics_path(filename))
    lineage = {}
    manager.bind_run(cfg, bundle)
    for key in ("train_base", "prune", "retrain", "quantize_qat"):
        stage = cfg["stages"][key]
        name = stage["checkpoint_name"]
        ckpt = manager.load_checkpoint(name)
        parents = ckpt["provenance"]["parents"]
        if any(parents.get(k) != v for k, v in lineage.items()):
            raise ValueError("Incomplete benchmark checkpoint lineage")
        lineage[name] = file_sha256(manager.checkpoint_path(name))
        manager.load_verified_stage_metrics(
            stage["metrics_name"], stage=key, checkpoint_filename=name, checkpoint_payload=ckpt
        )
    hardware = export["hardware"]
    winner = deployment_name(cfg)
    path = manager.artifact_path(winner)
    val = score_export(cfg, bundle, path, split="val", manager=manager)
    if not qualified(cfg, hardware, val, len(bundle.datasets["val"])):
        raise ValueError("Unqualified deployment runtime or resource evidence")
    if hardware["resources"]["sha256"] != artifacts[winner]:
        raise ValueError("Stale deployment winner")
    artifacts.update(lineage)
    artifacts[cfg["stages"]["export_edge"]["metrics_name"]] = file_sha256(
        manager.metrics_path(cfg["stages"]["export_edge"]["metrics_name"])
    )
    evidence = dict(
        schema=1,
        run=manager.run_manifest,
        seeds=[cfg["experiment"]["seed"]],
        arms=list(lineage),
        winner=winner,
        artifacts=artifacts,
        validation=val,
        compliance=hardware["compliance"],
        optimization={
            key: file_sha256(Path(value))
            for key, value in cfg.get("optimization", {}).items()
            if key in {"runtime_validation", "measurements"}
        },
    )
    return bind(manager.artifact_path("validation_freeze.json"), evidence, create=create)
