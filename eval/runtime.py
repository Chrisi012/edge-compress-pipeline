"""Score the actual selected export on the requested evaluation split."""

import importlib

from eval.benchmark import (
    evaluate_onnx_classifier,
    evaluate_pytorch_classifier_diagnostics,
    verify_tflite_litert,
)


def score_export(cfg, bundle, path, *, split, manager=None, eager=None):
    """Use a graph interpreter when available. Host scores remain provisional."""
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
            if eager is None:
                checkpoint = manager.load_checkpoint(
                    cfg["stages"]["quantize_qat"]["checkpoint_name"]
                )
                stage = importlib.import_module("stages.3_quantize_qat")
                eager = stage.load_quantized_model_from_checkpoint(checkpoint)
            stats = evaluate_pytorch_classifier_diagnostics(eager, loader, n)
            runtime = "eager_int8_proxy"
    return dict(
        accuracy=stats["accuracy"],
        macro_f1=stats["macro_f1"],
        samples=int(stats["total_samples"]),
        runtime=runtime,
        intended_runtime=cfg["target"]["runtime"],
        split=split,
        provisional=True,
    )
