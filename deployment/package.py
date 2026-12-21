"""Assemble a portable inference bundle from a provenance-checked Stage 4 run."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from data import build_dataloaders
from deployment.inference import sha, verify
from models.deployment import compute_ops
from stages.export import verify_export_artifacts
from utils.artifacts import StageArtifactManager, split_digest
from utils.config import load_config, validate_config

HERE = Path(__file__).resolve().parent


def package(cfg, output: Path, samples=16, *, for_measurement=False):
    validate_config(cfg, search=True)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= samples <= 1024:
        raise ValueError("Expected 1 to 1024 validation samples")
    exp = cfg["experiment"]
    mgr = StageArtifactManager(exp["name"], exp.get("artifacts_dir", "artifacts"))
    stage = cfg["stages"]["export_edge"]
    bundle = build_dataloaders(cfg)
    try:
        export = verify_export_artifacts(cfg, mgr, bundle)
    except ValueError as exc:
        raise ValueError(f"Stale export: {exc}") from exc
    ckpt = mgr.load_checkpoint(stage["checkpoint_name"])
    target = cfg["target"]["name"]
    esp = target == "esp32"
    hardware = export.get("hardware")
    if hardware is None:
        raise ValueError("Enable deployment export in Stage 4")
    if esp and (
        export["tflite"].get("litert_checked") is not True
        or export.get("test_sample", {}).get("parity_backend") != "ai_edge_litert"
    ):
        raise ValueError("Regenerate Stage 4 with LiteRT for firmware validation")
    if not hardware["compliance"]["feasible"] and not for_measurement:
        raise ValueError("No feasible deployment. Use --for-measurement to collect evidence.")
    selected = hardware["resources"]["filename"]
    variants = (
        {"tflite": "model_int8.tflite"}
        if esp
        else {
            "fp32": "model_fp32.onnx",
            "fp16": "model_fp16.onnx",
            "int8": "model_int8_trt_qdq.onnx",
            "affine": "model_int8_qdq.onnx",
            "compact_int8": "model_int8_compact_trt_qdq.onnx",
            "compact_affine": "model_int8_compact_qdq.onnx",
        }
    )
    models = {k: v for k, v in variants.items() if v in export["artifact_sha256"]}
    default = next(k for k, v in models.items() if v == selected)
    meta = dict(
        target=target,
        input_shape=list(bundle.input_shape),
        models=models,
        default=default,
        hardware=hardware,
        export_inventory=mgr.load_metrics("export_inventory.json"),
        validation_probe_sha256=export["probe_sha256"],
        validation_runtime=export["runtime"],
        parity_thresholds=export["parity_thresholds"],
        measurement_only=for_measurement,
        layout="CT" if esp else "CHW RGB",
        standardizer=ckpt["extra"].get("standardizer"),
        dataset=cfg["dataset"]["type"],
        sample_split="val",
        architecture=ckpt["arch_config"],
    )
    files = {name: name for name in models.values()}
    scripts = ["inference.py", "evidence.py"]
    if esp:
        if (
            export["test_sample"].get("model_sha256")
            != export["artifact_sha256"]["model_int8.tflite"]
        ):
            raise ValueError("Regenerate Stage 4 with model-bound golden vectors")
        meta["sensor"] = {
            k: v for k, v in export["sensor_params"].items() if not k.endswith("_path")
        }
        meta["quantization"] = {
            k: export["test_sample"][k]
            for k in (
                "input_scale",
                "input_zero_point",
                "output_scale",
                "output_zero_point",
                "golden_indices",
            )
        }
        for name in ("model_data.h", "model_data.cc", "sensor_params.h", "test_sample.h"):
            files[name] = "firmware/main/" + name
        scripts.extend(["recording.py", "telemetry.py", "serial_validation.py", "usb_session.py"])
    else:
        if "int8" in models:
            meta["output_step"] = export["onnx_tensorrt_qdq"]["output_step"]
        meta["compute_ops"] = {
            key: compute_ops(mgr.experiment_dir / name) for key, name in models.items()
        }
        scripts.append("tensorrt_runner.py")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        if esp:
            project = HERE.parent / "examples" / "esp32_imu"
            for pattern in (
                "CMakeLists.txt",
                "sdkconfig.defaults",
                "main/CMakeLists.txt",
                "main/idf_component.yml",
                "main/Kconfig.projbuild",
                "main/main.cpp",
                "main/imu_preprocessing.h",
                "main/window_ring.h",
                "main/mpu6050_i2c.h",
                "host/replay.cpp",
                "build.sh",
                "locks/*.lock",
            ):
                for src in project.glob(pattern):
                    dst = root / "firmware" / src.relative_to(project)
                    dst.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copy2(src, dst)
        for src, dst in files.items():
            shutil.copyfile(mgr.experiment_dir / src, root / dst)
            if sha(root / dst) != export["artifact_sha256"].get(src):
                raise ValueError(f"Stale export: {src}")
        for script in scripts:
            shutil.copy2(HERE / script, root / script)
        val = bundle.datasets["val"]
        meta["validation_sha256"] = split_digest(val)
        if for_measurement:
            samples = len(val)
        indices = np.linspace(0, len(val) - 1, min(len(val), samples), dtype=int)
        meta["sample_indices"] = indices.tolist()
        np.save(root / "samples.npy", np.stack([val[int(i)][0].numpy() for i in indices]))
        (root / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (root / "labels.json").write_text(json.dumps(list(bundle.class_names)), encoding="utf-8")
        (root / "requirements.txt").write_text(
            "numpy>=1.26,<3\n"
            + ("ai-edge-litert==2.4.1\npyserial==3.5\n" if esp else "onnxruntime==1.32.0\n"),
            encoding="utf-8",
        )
        (root / "README.md").write_text(
            "Install requirements.txt and run python inference.py to replay validation inputs.\n\n"
            + (
                "Run bash firmware/build.sh esp32 or esp32c3 with ESP-IDF 5.3.2 activated. "
                "See python recording.py --help and python telemetry.py --help.\n"
                if esp
                else "Use --mode fp16 or --mode int8 for ORT. For GPU validation install TensorRT 10 "
                "and matching cuda-python bindings. Run python tensorrt_runner.py --help.\n"
            ),
            encoding="utf-8",
        )
        manifest = {
            p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
        }
        (root / "manifest.json").write_text(
            json.dumps(dict(version=1, files=manifest), indent=2), encoding="utf-8"
        )
        verify(root)
        root.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-name")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--for-measurement", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.experiment_name:
        cfg["experiment"]["name"] = args.experiment_name
    print(package(cfg, args.output, args.samples, for_measurement=args.for_measurement))


if __name__ == "__main__":
    main()
