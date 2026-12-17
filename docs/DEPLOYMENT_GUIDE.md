# Edge Deployment Guide

This guide documents end-to-end artifact generation, host-side runtime parity checks, and target deployment procedures for both supported hardware classes in `edge-compress-pipeline`:

1. **Microcontroller Target (`esp32`)**: Xtensa ESP32 / RISC-V ESP32-C3 running TensorFlow Lite for Microcontrollers (TFLM / `esp-tflite-micro`).
2. **Edge GPU / SBC Target (`gpu_sbc`)**: NVIDIA Jetson / x86-64 / ARM64 SBC running ONNX Runtime (ORT) or TensorRT.

> [!IMPORTANT]
> **Physical Hardware Validation Status**: Host-side verification (LiteRT INT8 execution, C++17 `g++ -Wall -Wextra -Werror` compilation, ONNX checker, and ONNX Runtime FP32/FP16/INT8-QDQ inference parity) is automated and verified in CI/local tests. **On-device measurements on physical ESP32/ESP32-C3 silicon and physical NVIDIA Jetson/TensorRT hardware are NOT yet completed in this release candidate.** Follow the checklists below when physical boards are attached.

---

## 1. Microcontroller Deployment (`target: esp32`)

### 1.1 Pipeline Artifacts Emitted by Stage 4
Running either `configs/imu_esp32_uci_har.yaml` or `configs/research/imu_esp32_uci_har_research.yaml` writes the following verified deployment bundle into `artifacts/<experiment.name>/`:

| Artifact | Purpose | Host Verification Performed |
|---|---|---|
| `model.onnx` | Static FP32 folded graph (`BatchNormalization` count = 0) | `onnx.checker` + ORT max abs diff |
| `model_int8.tflite` | Full-integer INT8 FlatBuffer (`TFL3` magic) | FlatBuffer structural check + `ai-edge-litert` full test-set parity |
| `model_data.h` / `model_data.cc` | 16-byte aligned (`alignas(16)`) C++17 byte array | `g++ -std=c++17 -Wall -Wextra -Werror -c` |
| `sensor_params.h` | Frozen train-split `mean[6]`, `std[6]`, axis map, sample rate, window shape | `g++ -std=c++17 -Wall -Wextra -Werror` |
| `test_sample.h` | Held-out golden test window, quantized input, and reference INT8 logits/class | Verified against LiteRT INT8 interpreter (`max_int8_diff == 0`) |

### 1.2 Generate & Stage Firmware Headers
```bash
# 1. Download and verify official UCI-HAR archive (SHA-256 checked)
.venv/bin/python scripts/download_uci_har.py

# 2. Run full compression + INT8 export pipeline
.venv/bin/python run_pipeline.py --config configs/imu_esp32_uci_har.yaml

# 3. Copy generated C++17 artifacts into the ESP-IDF firmware project
cp artifacts/imu_esp32_uci_har_v1/model_data.h \
   artifacts/imu_esp32_uci_har_v1/model_data.cc \
   artifacts/imu_esp32_uci_har_v1/sensor_params.h \
   artifacts/imu_esp32_uci_har_v1/test_sample.h \
   examples/esp32_imu/main/
```

### 1.3 Build & Flash with ESP-IDF (`>= 5.0`)
The standalone firmware project in [`examples/esp32_imu/`](../examples/esp32_imu/README.md) uses `tflite::MicroMutableOpResolver<5>` registering strictly `Pad`, `Conv2D`, `AveragePool2D`, `FullyConnected`, and `Reshape`.

```bash
source "$IDF_PATH/export.sh"
cd examples/esp32_imu

# Classic Xtensa ESP32
idf.py set-target esp32
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor

# Or RISC-V ESP32-C3
idf.py set-target esp32c3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

### 1.4 Pending On-Device ESP32 Validation Checklist
Before promoting physical MCU performance claims:
- [ ] `idf.py build` succeeds cleanly on ESP-IDF >= 5.0 for `esp32` and `esp32c3`.
- [ ] `AllocateTensors()` succeeds and actual `interpreter.arena_used_bytes()` is recorded alongside the analytical lower bound (`SRAM_peak`).
- [ ] On-device golden test sample passes with `predicted == expected` and `max_int8_diff <= 1` vs. LiteRT reference logits.
- [ ] 50-run `esp_timer_get_time()` latency (`min`, `p50`, `p95`, `max` in microseconds) and Flash `.rodata`/`.text` binary size (`idf.py size`) are logged.
- [ ] When `USE_LIVE_MPU6050 1` is enabled, live I2C sensor axis orientation (`dataset.sensor_axes`) and causal gravity filtering are validated against labeled on-body recordings.

---

## 2. Edge GPU / SBC Deployment (`target: gpu_sbc`)

### 2.1 Pipeline Artifacts Emitted by Stage 4
Running `configs/gpu_sbc_eurosat.yaml` or `configs/research/gpu_sbc_eurosat_research.yaml` writes:

| Artifact | Precision / Graph | Host Verification Performed |
|---|---|---|
| `model_fp32.onnx` | Static FP32 folded graph (`0` BN nodes) | `onnx.checker` + ORT FP32 parity |
| `model_fp16.onnx` | Static FP16 graph | `onnx.checker` + ORT FP16 test-set eval |
| `model_int8_qdq.onnx` | Explicit `QuantizeLinear`/`DequantizeLinear` (QDQ) INT8 graph | `onnx.checker` + ORT INT8 QDQ parity |

*(ESP32 `.tflite` and C-array generation are cleanly skipped on `gpu_sbc`.)*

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

### 2.4 Building TensorRT Engines on Jetson / Edge GPU (`trtexec`)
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
  --onnx=artifacts/gpu_sbc_eurosat_v1/model_int8_qdq.onnx \
  --int8 --fp16 \
  --saveEngine=edge_vision_int8_qdq.plan \
  --warmUp=500 --iterations=200
```

### 2.5 Pending On-Device Edge GPU / TensorRT Validation Checklist
Before promoting physical Edge GPU performance claims:
- [ ] `trtexec` parses `model_fp32.onnx`, `model_fp16.onnx`, and `model_int8_qdq.onnx` without unsupported layer fallbacks.
- [ ] TensorRT engine accuracy and Macro-F1 on the held-out EuroSAT test split match ONNX Runtime parity within configured tolerances.
- [ ] On-device latency (`p50`/`p95` ms), throughput (FPS), peak device memory (MB), and power telemetry (`tegrastats` / `nvidia-smi`) are measured on target silicon.
