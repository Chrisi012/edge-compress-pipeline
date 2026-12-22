# Edge Deployment Guide

See [v1.0.0 build sizes, support matrix, host precision and blockers](ROBUSTNESS_ACCEPTANCE.md#hardware-evidence) before deployment. Both optimized CI examples fit the 256 KiB application cap. Repeat the check for every live image. Capture [campaign context](hardware_optimization.md#re-score-hardware-results) before collecting target evidence.

This guide documents end-to-end artifact generation, host-side runtime parity checks, and target deployment procedures for both supported hardware classes in `edge-compress-pipeline`:

1. **Microcontroller Target (`esp32`)**: Xtensa ESP32 / RISC-V ESP32-C3 running TensorFlow Lite for Microcontrollers (TFLM / `esp-tflite-micro`).
2. **Edge GPU / SBC Target (`gpu_sbc`)**: NVIDIA Jetson / x86-64 / ARM64 SBC running ONNX Runtime (ORT) or TensorRT.

> [!IMPORTANT]
> **Physical hardware status.** One [ESP32-C3 SuperMini synthetic IMU campaign](C3_USB_QUALIFICATION.md#verified-campaign) reached `measured_feasible` under the v2 protocol. This decision applies only to the verified application and context. UCI-HAR deployment, Xtensa ESP32 and Jetson still require physical validation and are deferred to `v1.1.0+` under the scoped `v1.0.0` release.

---

## 1. Microcontroller Deployment (`target: esp32`)

### 1.1 Pipeline Artifacts Emitted by Stage 4
Running either `configs/imu_esp32_uci_har.yaml` or `configs/research/imu_esp32_uci_har_research.yaml` writes the following verified deployment bundle into `artifacts/<experiment.name>/`:

| Artifact | Purpose | Host Verification Performed |
|---|---|---|
| `model.onnx` | Static affine INT8 QDQ graph | `onnx.checker` and ORT logit parity |
| `model_int8.tflite` | Full-integer INT8 FlatBuffer (`TFL3` magic) | FlatBuffer structural check + `ai-edge-litert` full test-set parity |
| `model_data.h` / `model_data.cc` | 16-byte aligned (`alignas(16)`) C++17 byte array | `g++ -std=c++17 -Wall -Wextra -Werror -c` |
| `sensor_params.h` | Frozen train-split `mean[6]`, `std[6]`, axis map, sample rate, window shape | `g++ -std=c++17 -Wall -Wextra -Werror` |
| `test_sample.h` | Model SHA-256 and indexed INT8 golden vectors | Firmware packages require LiteRT logits and class IDs |

### 1.2 Generate & Stage Firmware Headers
```bash
# 1. Download and verify official UCI-HAR archive (SHA-256 checked)
.venv/bin/python scripts/download_uci_har.py

# 2. Run full compression + INT8 export pipeline
.venv/bin/python run_pipeline.py --config configs/imu_esp32_uci_har.yaml

# 3. Package an integrity-checked model, golden vectors and firmware
.venv/bin/python -m deployment.package --config configs/imu_esp32_uci_har.yaml --output artifacts/har-bundle
python artifacts/har-bundle/inference.py
```

### 1.3 Cross-compile with ESP-IDF v5.3.2

In a shell with the pinned SDK installed, choose new output directories for each build.

```bash
source "$IDF_PATH/export.sh"
bash artifacts/har-bundle/firmware/build.sh esp32 selftest build-esp32
bash artifacts/har-bundle/firmware/build.sh esp32c3 live build-esp32c3
```

The [firmware guide](../examples/esp32_imu/README.md) covers component locks, board settings, flashing, power capture and host replay. CI builds the live acquisition and inference tasks on both architectures using synthetic inputs.

### 1.4 Physical validation for each application

Use the [native USB runbook](C3_USB_QUALIFICATION.md) for a fresh SuperMini campaign. The previous synthetic result cannot be transferred to a different graph or build. Apply these checks independently to each target.

- [ ] Record the board, firmware hash, Flash image length, allocation success and arena usage. Compare each to the matching limit.
- [ ] Check every LiteRT golden vector for identical top-1 and at most one INT8 step of error per logit at the default tolerance.
- [ ] Capture one complete `EDGE_BENCH` log. The default 100 timed invocations report p50, p95 and p99 latency and throughput. Keep heap telemetry separate from whole-device SRAM.
- [ ] Enable `CONFIG_EDGE_LIVE_IMU` and check sensor axes, causal gravity filtering, gaps, jitter and overlapping windows against labeled recordings.

A simulated ESP32 QEMU `selftest` A/B diagnostic at `21a6848` found `CONFIG_NN_ESP32_MAC16=y` failed with `max_int8_diff=38` while disabling it passed 4/4 golden vectors with zero error, each reproduced twice. See [simulated and host reproduction campaigns](ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848). This evidence is simulated (never physical), the root cause remains unresolved, `examples/esp32_imu/sdkconfig.defaults` is unchanged, and physical Xtensa ESP32 verification is still required.

---

## 2. Edge GPU / SBC Deployment (`target: gpu_sbc`)

### 2.1 Pipeline Artifacts Emitted by Stage 4
Running `configs/gpu_sbc_eurosat.yaml` or `configs/research/gpu_sbc_eurosat_research.yaml` writes:

| Artifact | Precision / Graph | Host Verification Performed |
|---|---|---|
| `model_fp32.onnx` | Static FP32 folded graph (`0` BN nodes) | `onnx.checker` + ORT FP32 parity |
| `model_fp16.onnx` | Static FP16 graph | `onnx.checker` + ORT FP16 test-set eval |
| `model_int8_qdq.onnx` | Explicit `QuantizeLinear`/`DequantizeLinear` (QDQ) INT8 graph | `onnx.checker` + ORT INT8 QDQ parity |
| `model_int8_trt_qdq.onnx` | Signed symmetric QDQ | ONNX checker and ORT |
| `model_int8_compact_qdq.onnx` and `model_int8_compact_trt_qdq.onnx` | Folded integer weight initializers | ORT comparison to each original graph |

*(ESP32 `.tflite` and C-array generation are cleanly skipped on `gpu_sbc`.)*

### EuroSAT FP16 parity

The [EuroSAT research profile](../configs/research/gpu_sbc_eurosat_research.yaml) now requires an FP16 maximum absolute difference of at most 0.10, at least 99.9% agreement and at most 0.5 pp accuracy and Macro-F1 loss. The [validation replay](INTEGRITY_GATES.md) explains the change from the historical 0.15 cap. The earlier 128-input check saw 100% agreement and a mean absolute difference of 0.0053.

The historical Stage 4 checks used 32 held-out samples and a synthetic probe. Across five QAT exports, the FP16 maxima ranged from 0.02208 to 0.06474. Those checks cannot establish acceptance under the revised validation-only protocol.

The [radiometric study](BENCHMARK_PROTOCOL.md#eurosat-robustness-results) separately compares PyTorch INT8 QAT with the affine `model_int8_qdq.onnx` graph on the ONNX Runtime CPU provider. Their mean perturbed Macro-F1 scores were 48.64% and 48.65%, respectively. Jetson engine accuracy, precision and latency still require on-device checks.

### 2.2 Run Pipeline & Export ONNX Artifacts
```bash
# 1. Download and verify EuroSAT RGB (MD5 + SHA-256 + zip-slip protection)
.venv/bin/python scripts/download_eurosat.py

# 2. Run full 2D CNN compression + ONNX FP32/FP16/INT8-QDQ export
.venv/bin/python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml
```

### 2.3 Deploying on ONNX Runtime (CPU / CUDA / TensorRT EP)
```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "artifacts/gpu_sbc_eurosat_v1/model_int8_qdq.onnx",
    providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
)
inp_name = session.get_inputs()[0].name
# Apply the exact train-split ChannelStandardizer saved in quantized_qat.pth before inference!
logits = session.run(None, {inp_name: x_normalized.astype(np.float32)})[0]
```

### 2.4 Building TensorRT engines

Use the [bundle runner](../deployment/README.md) for numerical parity, per-layer precision inspection and synchronized timing. Use the signed graph selected in the bundle. The commands below illustrate the full-size signed graph with `trtexec`.

On an NVIDIA Jetson Orin / Xavier or CUDA host with TensorRT installed, compile the exported static graphs directly:

```bash
# FP16 TensorRT engine
trtexec \
  --onnx=artifacts/gpu_sbc_eurosat_v1/model_fp16.onnx \
  --fp16 \
  --saveEngine=edge_vision_fp16.plan \
  --warmUp=500 --iterations=200

# Explicit QDQ INT8 TensorRT engine (uses QAT-learned Q/DQ scales directly — no extra TRT calibration needed)
trtexec \
  --onnx=artifacts/gpu_sbc_eurosat_v1/model_int8_trt_qdq.onnx \
  --int8 --fp16 \
  --saveEngine=edge_vision_int8_qdq.plan \
  --warmUp=500 --iterations=200
```

### 2.5 Pending On-Device Edge GPU / TensorRT Validation Checklist
Before promoting physical Edge GPU performance claims:
- [ ] `trtexec` parses `model_fp32.onnx`, `model_fp16.onnx`, and the selected signed QDQ export without unsupported layer fallbacks.
- [ ] Match ORT on validation probes, verify precision and freeze the selected engine before final held-out evaluation.
- [ ] On-device latency (`p50`/`p95`/`p99` ms), throughput (FPS), peak device memory (MB), and power telemetry (`tegrastats` / `nvidia-smi`) are measured on target silicon.

For each MCU, retain a build manifest, measured application size and logs from repeated boots. Confirm the full operator resolver, every golden vector and replayed preprocessing on recorded sensor inputs. Compare measured arena with the live-buffer estimate and measure total SRAM separately. Capture both inference and live-window P50/P95/P99, stack watermarks, minimum heap, jitter, gaps, acquisition errors and dropped samples. Distinguish the full window duration from delay after the last sample. Integrate synchronized rail data only when available. See the [firmware procedure](../examples/esp32_imu/README.md).

For Jetson, retain all three plans, layer reports, parity vectors and power/thermal time series under fixed clocks. Inspect peak memory and actual workspace separately from the builder limit. Keep host results outside target campaigns. Require compatible resource evidence and target validation predictions before accepting a Pareto winner.

The `21a6848` [RTX 3050 seed-42 reproduction and simulated ARM64 ORT 1.32.0 CPU replay](MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) (`32/32` class agreement, max abs diff `3.814697265625e-6`, `evidence_kind: simulated`) are diagnostic/simulated only and do not qualify Jetson, strict INT8, or floating-output numerical acceptance.
