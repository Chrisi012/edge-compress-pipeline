"""Score the actual selected export on the requested evaluation split."""

import importlib
import json
import re
from pathlib import Path

from eval.benchmark import (
    compute_classification_metrics,
    evaluate_onnx_classifier,
    evaluate_pytorch_classifier_diagnostics,
    verify_tflite_litert,
)
from utils.artifacts import _digest, file_sha256, split_digest
from utils.hardware import measurement_context, read_measurements


def score_export(cfg, bundle, path, *, split, manager=None, eager=None, frozen=None):
    """Use a graph interpreter when available. Host scores remain provisional."""
    if split not in ("val", "test"):
        raise ValueError("Expected validation or final test evaluation")
    if split == "test":
        if not frozen:
            raise ValueError("Test scoring requires a frozen deployment")
        seed_dir = path.parent.parent
        doc = json.loads(
            (seed_dir.parent.parent / "validation_freeze.json").read_text(encoding="utf-8")
        )
        panel = doc["payload"]["panel"][seed_dir.name.removeprefix("seed_")]
        arm = panel["arms"][panel["winner"]]
        if (
            doc["sha256"] != frozen
            or _digest(doc["payload"]) != frozen
            or not arm["qualified"]
            or arm["folder"] != path.parent.name
            or arm["filename"] != path.name
            or arm["sha256"] != file_sha256(path)
        ):
            raise ValueError("Stale deployment winner")
    loader = bundle.val_loader if split == "val" else bundle.test_loader
    n = cfg["dataset"]["num_classes"]
    if path.suffix == ".onnx":
        stats = evaluate_onnx_classifier(path, loader, num_classes=n)
        runtime = "onnxruntime_cpu"
    else:
        lite = verify_tflite_litert(path, loader, n, bundle.class_names)
        if lite["verified"]:
            runtime = "litert_cpu"
            stats = dict(
                accuracy=lite["accuracy_pct"] / 100,
                macro_f1=lite["macro_f1_pct"] / 100,
                total_samples=lite["num_samples"],
            )
        else:
            if split == "test":
                raise ValueError("LiteRT verification required for final deployment scoring")
            if eager is None:
                checkpoint = manager.load_checkpoint(
                    cfg["stages"]["quantize_qat"]["checkpoint_name"]
                )
                stage = importlib.import_module("stages.3_quantize_qat")
                eager = stage.load_quantized_model_from_checkpoint(checkpoint)
            stats = evaluate_pytorch_classifier_diagnostics(eager, loader, n)
            runtime = "eager_int8_proxy"
    host = dict(
        accuracy=stats["accuracy"],
        macro_f1=stats["macro_f1"],
        samples=int(stats["total_samples"]),
        runtime=runtime,
        intended_runtime=cfg["target"]["runtime"],
        split=split,
        provisional=True,
    )

    if split == "val":
        return runtime_score(cfg, bundle, file_sha256(path), host)
    return host


def runtime_score(cfg, bundle, digest, host):
    """Use ordered predictions bound to the exact device, split and graph."""
    opt = cfg.get("optimization", {})
    source = opt.get("runtime_validation")
    proof = read_measurements(cfg).get(digest, {}).get("proof")
    if not source and not proof:
        if opt.get("require_measured"):
            return {**host, "host": host, "missing_target_evidence": True}
        return host
    target = cfg["target"]
    dataset = bundle.datasets["val"]
    identity = dict(
        target=target["name"],
        runtime=target["runtime"],
        device_id=opt["device_id"],
        batch_size=1,
        context=measurement_context(cfg),
        split="val",
        split_sha256=split_digest(dataset),
    )
    if proof:
        if proof["contract"]["split_sha256"] != identity["split_sha256"]:
            raise ValueError("Incompatible runtime validation split")
        if source:
            raise ValueError("Physical campaign already binds validation predictions")
        doc = dict(
            **identity, records=[dict(artifact_sha256=digest, predictions=proof["predictions"])]
        )
    else:
        doc = json.loads(Path(source).read_text(encoding="utf-8"))
    if (
        not isinstance(doc, dict)
        or any(doc.get(k) != v for k, v in identity.items())
        or not isinstance(doc.get("records"), list)
    ):
        raise ValueError("Incompatible runtime validation identity")
    records = {}
    n = cfg["dataset"]["num_classes"]
    for row in doc["records"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid runtime validation record")
        key = row.get("artifact_sha256")
        pred = row.get("predictions")
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{64}", key)
            or key in records
            or not isinstance(pred, list)
            or len(pred) != len(dataset)
            or any(type(x) is not int or not 0 <= x < n for x in pred)
        ):
            raise ValueError("Invalid runtime validation record")
        records[key] = pred
    if digest not in records:
        return {**host, "host": host, "missing_target_evidence": True}
    scores = compute_classification_metrics(
        dataset.y.tolist(), records[digest], num_classes=n, class_names=bundle.class_names
    )
    return dict(
        **identity,
        samples=len(dataset),
        provisional=False,
        binary_sha256=proof["binary_sha256"] if proof else None,
        evidence_sha256=proof["evidence_sha256"] if proof else None,
        host=host,
        accuracy=scores["accuracy"],
        macro_f1=scores["macro_f1"],
    )
