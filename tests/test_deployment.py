"""Deployment validation with synthetic inputs. No physical measurement fixtures as evidence."""

import importlib.util
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from data.imu_dataset import load_imu_from_csv_or_npz
from deployment.inference import predict, prepare, sha, verify
from deployment.measurements import campaign
from deployment.package import package
from deployment.recording import read_capture, replay
from deployment.telemetry import energy_per_inference, parse_log
from deployment.tensorrt_runner import parity, precision_report
from run_pipeline import run_pipeline
from utils.config import load_config
from utils.hardware import read_measurements


@pytest.fixture(params=["imu_esp32", "gpu_sbc"])
def trained(tmp_path, request):
    cfg = load_config(f"configs/{request.param}.yaml")
    cfg["experiment"].update(name="train", artifacts_dir=str(tmp_path))
    cfg["dataset"]["splits"] = dict(train=100, val=30, calibration=30, test=40)
    cfg["stages"]["train_base"]["epochs"] = 2
    cfg["stages"]["retrain"]["epochs"] = 2
    cfg["stages"]["quantize_qat"]["qat"].update(
        epochs=1, freeze_bn_after_epoch=1, freeze_observer_after_epoch=1
    )
    cfg["benchmark"]["enabled"] = False
    run_pipeline(cfg)
    return cfg


def check_golden_logits(root, tmp_path):
    """Read the actual C++ constants and replay every vector through the packaged model."""
    from ai_edge_litert.interpreter import Interpreter

    src = tmp_path / "vectors.cpp"
    src.write_text(
        """#include <cstdio>
#include "test_sample.h"
int main() {
  for (const auto& v : kGoldenVectors) {
    std::fwrite(v.input, 1, sizeof(v.input), stdout);
    std::fwrite(v.logits, 1, sizeof(v.logits), stdout);
    std::putchar(v.predicted);
  }
}
"""
    )
    exe = tmp_path / "vectors"
    subprocess.run(["g++", "-std=c++17", "-I", root / "firmware/main", src, "-o", exe], check=True)
    data = np.frombuffer(subprocess.check_output([exe]), dtype=np.int8).reshape(4, 128 * 6 + 6)
    model = Interpreter(model_path=str(root / "model_int8.tflite"))
    model.allocate_tensors()
    inp, out = model.get_input_details()[0], model.get_output_details()[0]
    for row in data:
        model.set_tensor(inp["index"], row[:-6].reshape(inp["shape"]))
        model.invoke()
        logits = model.get_tensor(out["index"])[0]
        np.testing.assert_array_equal(logits, row[-6:-1])
        assert logits.argmax() == row[-1]


def test_portable_bundle_and_replay(trained, tmp_path):
    cfg = trained
    root = tmp_path / "bundle"
    esp = cfg["target"]["name"] == "esp32"
    src = tmp_path / "train"
    if esp:
        exported = json.loads((src / "export_metrics.json").read_text())
        info = exported["test_sample"]
        assert info["split"] == "val"
        assert info["golden_indices"] == [0, 9, 19, 29]
        assert info["model_sha256"] == sha(src / "model_int8.tflite")
        if not importlib.util.find_spec("ai_edge_litert"):
            with pytest.raises(ValueError, match="LiteRT"):
                package(cfg, root)
            return
    package(cfg, root, samples=4)
    meta = verify(root)
    assert meta["sample_split"] == "val"
    assert meta["hardware"] == json.loads((src / "hardware_report.json").read_text())
    assert meta["hardware"]["resources"]["sha256"] == sha(root / meta["models"][meta["default"]])
    if not esp:
        assert meta["default"] == "compact_int8"
        assert {"int8", "affine", "compact_affine", "compact_int8"} <= meta["models"].keys()
    cfg.setdefault("optimization", {})["require_measured"] = True
    with pytest.raises(ValueError, match="No feasible"):
        package(cfg, tmp_path / "strict")
    measurement = package(cfg, tmp_path / "measurement", for_measurement=True)
    assert verify(measurement)["measurement_only"]
    cfg["optimization"]["require_measured"] = False
    assert len(json.loads((root / "labels.json").read_text())) == cfg["dataset"]["num_classes"]
    with pytest.raises(FileExistsError):
        package(cfg, root)
    samples = np.load(root / "samples.npy")
    for mode in meta["models"]:
        out = np.stack(list(predict(root, meta, mode, samples)))
        assert np.isfinite(out).all() and out.shape == (4, cfg["dataset"]["num_classes"])
    example = subprocess.run(
        [sys.executable, "-I", str(root / "inference.py")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(example.stdout.splitlines()) == 4
    if esp:
        trace = tmp_path / "stream.log"
        trace.write_text(
            "\n".join(f"EDGE_IMU,{10000 * i},{i},0.1,-0.2,0.9,10,20,30" for i in range(256))
        )
        output = tmp_path / "sensor.npz"
        options = ["--check-cpp"] if shutil.which("g++") and sys.platform != "win32" else []
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "recording.py"),
                str(trace),
                "--subject",
                "S1",
                "--label",
                "0",
                "--output",
                str(output),
                *options,
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        assert json.loads(proc.stdout)["windows"] == 3
        if options:
            check_golden_logits(root, tmp_path)
            assert json.loads(proc.stdout)["matching_codes"] == 3 * 128 * 6
        x, y, subjects = load_imu_from_csv_or_npz(output)
        assert x.shape == (3, 6, 128) and y.tolist() == [0, 0, 0]
        assert subjects.tolist() == ["S1"] * 3
        assert (root / "firmware/locks/esp32c3.lock").is_file()
    else:
        assert (root / "tensorrt_runner.py").is_file()
        assert meta["output_step"] > 0
    file = meta["models"][meta["default"]]
    (root / file).write_bytes(b"stale")
    with pytest.raises(ValueError, match="Integrity"):
        verify(root)
    (src / file).write_bytes(b"stale")
    with pytest.raises(ValueError, match="Stale export"):
        package(cfg, tmp_path / "other")


def test_capture_resets_at_time_and_sequence_gaps(tmp_path):
    path = tmp_path / "raw.csv"
    header = "timestamp_us,sequence,ax,ay,az,gx,gy,gz\n"
    path.write_text(
        header
        + "\n".join(
            f"{i * 20000 + 40000 * (i >= 10)},{i + (i >= 6)},{i},0,1,180,0,0" for i in range(14)
        )
    )
    meta = dict(
        input_shape=[1, 6, 4],
        sensor=dict(
            sensor_axes=[2, -1, 3],
            sample_rate_hz=50,
            acceleration="body_g",
            gravity_alpha=0.5,
            mean=[0] * 6,
            std=[1] * 6,
        ),
        quantization=dict(input_scale=0.01, input_zero_point=0),
    )
    rows = read_capture(path)
    x, codes, resets, stats = replay(rows, meta, 2)
    assert np.flatnonzero(resets).tolist() == [0, 6, 10]
    assert stats["gaps"] == 2 and stats["max_jitter_us"] == 40000
    assert x.shape == (4, 6, 4)
    np.testing.assert_array_equal(x[0, :, 2:], x[1, :, :2])
    np.testing.assert_allclose(x[:, 4, :], -np.pi, rtol=1e-6)
    assert (codes[:, :, 4] == -128).all()
    assert x[2, 1, 0] == 0
    with pytest.raises(ValueError, match="contiguous"):
        replay(rows[:2], meta, 2)
    with pytest.raises(ValueError, match="hop"):
        replay(rows, meta, 5)
    path.write_text(header + "1,1,nan,0,0,0,0,0")
    with pytest.raises(ValueError, match="Invalid"):
        read_capture(path)


def test_integrated_power_requires_time_alignment(tmp_path):
    trace = tmp_path / "meter.csv"
    trace.write_text("timestamp_us,power_mw\n0,0\n500000,1000\n1000000,0\n")
    assert energy_per_inference(trace, 250000, 500000, 10) == pytest.approx(37.5)
    with pytest.raises(ValueError, match="cover"):
        energy_per_inference(trace, 250000, 1000000, 10)


def test_telemetry_rejects_stale_incomplete_or_unverified():
    row = dict(
        chip="esp32c3",
        runs=100,
        artifact_sha256="a" * 64,
        numerical_parity=True,
        vectors=4,
        p50_us=120,
        p95_us=160,
        p99_us=200,
        start_us=50,
        elapsed_us=20000,
        throughput_hz=5000,
        model_bytes=500,
        flash_bytes=5000,
        arena_bytes=1000,
        arena_capacity=2000,
        internal_heap_total=10000,
        internal_heap_min_free=9000,
    )

    def parse(**change):
        return parse_log(
            "I (100) EDGE_BENCH " + json.dumps({**row, **change}) + "\x1b[0m", "a" * 64, 4
        )

    assert parse()["internal_heap_high_water_bytes"] == 1000
    report = dict(
        device_id="board", runtime="tflm", target="esp32", batch_size=1, benchmark=parse()
    )
    from tests.test_hardware import BOUND
    report.update(context=dict(BOUND, hardware="esp32c3"), input_shape=BOUND["input_shape"])
    assert campaign([report])["records"] == [
        dict(artifact_sha256="a" * 64, latency_ms=0.16, arena_bytes=1000, flash_bytes=5000)
    ]
    with pytest.raises(ValueError, match="Mixed"):
        campaign([report, {**report, "device_id": "other"}])
    for change in (
        dict(numerical_parity=False),
        dict(vectors=1),
        dict(artifact_sha256="b" * 64),
        dict(p95_us=400),
        dict(throughput_hz=0),
        dict(arena_bytes=2001),
    ):
        with pytest.raises(ValueError):
            parse(**change)
    with pytest.raises(ValueError, match="exactly one"):
        parse_log("", "a" * 64, 4)


def test_precision_fallback_and_parity_require_evidence():
    layer = {
        "Name": "conv",
        "LayerType": "CaskConvolution",
        "Inputs": [{"Format/Datatype": "Row major linear FP16 format"}],
    }
    assert precision_report([layer], "fp16")["verified_formats"]
    assert precision_report([layer], "int8")["fallback"] == ["conv"]
    assert not precision_report([], "fp16")["verified_formats"]
    assert not precision_report([{**layer, "Inputs": []}], "fp16")["verified_formats"]
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert parity(a, a + 0.01, 0.02, 0.0)["passed"]
    assert not parity(a, a + 0.1, 0.02, 0.0)["passed"]
    assert not parity(a, a[:, ::-1], 2.0, 0.0)["passed"]
    tied = parity(np.array([[1.0, 1.0]]), np.array([[0.99, 1.0]]), 0.02, 0.0)
    assert not tied["passed"] and tied["out_of_tolerance"] == 0
    assert tied["mismatches"] == [
        dict(sample=0, reference_class=0, engine_class=1, reference_top_tied=True)
    ]
    with pytest.raises(ValueError):
        parity(a, a * np.nan, 0.02, 0.0)


def test_inspector_distinguishes_pooling_and_fused_gemm_from_qdq():
    def layer(kind, name, dtype, metadata=""):
        return dict(
            LayerType=kind, Name=name, Metadata=metadata, Inputs=[{"Format/Datatype": dtype}]
        )

    layers = [
        layer("CaskConvolution", "conv", "Int8"),
        layer("CaskPooling", "avg", "Float"),
        layer("kgen", "quant", "Float", "[ONNX Layer: /act_fq/QuantizeLinear]"),
        layer("kgen", "classifier", "Half", "[ONNX Layer: /classifier/Gemm]"),
    ]
    report = precision_report(layers, "int8")
    assert report["fallback"] == ["avg", "classifier"]
    assert not report["verified_formats"]
    assert precision_report(layers[-1:], "fp16")["verified_formats"]
    hidden = layer("kgen", "unspecified", "Int8")
    assert not precision_report([layers[0], hidden], "int8")["verified_formats"]


def test_preparation_layout_and_normalization():
    meta = dict(
        input_shape=[1, 3, 2, 2],
        target="gpu_sbc",
        standardizer=dict(mean=[0, 0.5, 1], std=[1, 1, 2]),
    )
    x = prepare(np.full((3, 2, 2), 255, np.uint8), meta)
    assert x[:, 0, 0].tolist() == [1, 0.5, 0]
    with pytest.raises(ValueError):
        prepare(x.transpose(1, 2, 0), meta)


def test_verified_gpu_campaign_matches_optimizer_contract(tmp_path):
    report = dict(
        device_id="test",
        device="Jetson Orin fixture",
        tensorrt="10",
        target="gpu_sbc",
        runtime="tensorrt",
        batch_size=1,
        mode="int8",
        model_sha256="b" * 64,
        plan_bytes=1000,
        context_bytes=12,
        latency=dict(p95_ms=1.2,p50_ms=1.0,p99_ms=1.4,warmup=10,runs=100,throughput_hz=800),
        parity=dict(passed=True, samples=4, top1_matches=4, mismatches=[], out_of_tolerance=0),
        precision=dict(verified_formats=True, fallback=[], layers=[dict(status="matched")]),
    )
    path = tmp_path / "measurements.json"
    from tests.test_hardware import CONTEXT
    context = dict(CONTEXT, hardware=report["device"], runtime_version="10")
    report.update(input_shape=[1,3,32,32], context=dict(context, input_shape=[1,3,32,32]))
    with pytest.raises(ValueError,match="Jetson"):
        campaign([{**report, "device":"RTX 3050"}])
    path.write_text(json.dumps(campaign([report])))
    cfg = load_config("configs/gpu_sbc.yaml")
    cfg["optimization"].update(device_id="test", measurements=str(path),measurement_context=context)
    assert read_measurements(cfg) == {"b" * 64: {"flash_bytes": 1000, "latency_ms": 1.2}}
    for change in (
        dict(precision={"verified_formats": False}),
        dict(parity={"passed": False}),
        dict(parity=dict(report["parity"], top1_matches=3)),
        dict(parity=dict(report["parity"], out_of_tolerance=1)),
        dict(precision=dict(report["precision"], fallback=["pool"])),
        dict(precision=dict(report["precision"], layers=[dict(status="unknown")])),
    ):
        with pytest.raises(ValueError, match="Verified"):
            campaign([{**report, **change}])
    with pytest.raises(ValueError, match="duplicate"):
        campaign([report, report])


def test_live_latency_and_sensor_snapshots(tmp_path):
    from deployment.telemetry import stream_summary
    from deployment.tensorrt_runner import sensor_snapshot

    assert stream_summary("EDGE_BENCH") is None
    row = ("class=walk seq=127 dropped=2 errors=0 gaps=1 jitter_abs_mean_us=5 "
           "jitter_max_us=90 queue=0 last_sample_to_result_us=1350 window_to_result_us=1271350")
    log = row + "\nEDGE_MEMORY phase=stream min_free_internal=31000 stack_watermark=2048"
    out = stream_summary(log)
    assert out["window_to_result_us"]["p95"] == 1271350 and out["dropped"] == 2
    assert out["last_sample_to_result_us"]["p99"] == 1350 and out["min_stack_watermark"] == 2048
    with pytest.raises(ValueError):
        stream_summary(row)
    power = tmp_path / "power"
    power.write_text("2500000")
    assert sensor_snapshot(None,power)["power_microwatts"]["value"] == 2500000
    power.write_text("-1")
    with pytest.raises(ValueError):
        sensor_snapshot(None,power)
