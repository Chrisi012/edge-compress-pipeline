# ESP32 / ESP32-C3 TFLite Micro IMU Classifier (`examples/esp32_imu`)

Standalone ESP-IDF (`>= 5.0`) firmware project demonstrating on-device INT8 inference of pruned + QAT-trained `IMUNet` models using Espressif's [`espressif/esp-tflite-micro`](https://components.registry.espressif.com/components/espressif/esp-tflite-micro) component.

## Firmware checks (hardware measurements pending)

1. **Minimal Operator Footprint**: Registers the five operator types in the padded IMU graph via `tflite::MicroMutableOpResolver<5>` (`Pad`, `Conv2D`, `AveragePool2D`, `FullyConnected`, `Reshape`) — avoiding `AllOpsResolver` bloat.
2. **Exact TFLM Memory Telemetry**: Allocates tensors inside a 16-byte aligned static `tensor_arena` and prints exact `interpreter.arena_used_bytes()`.
3. **Golden check** verifies I/O quantization and class agreement. LiteRT reference logits must agree within one INT8 step. The PyTorch fallback warns and checks the class only. Generate deployment headers with LiteRT installed.
4. **Latency Benchmark**: Executes 50 timed inferences via `esp_timer_get_time()` and prints `min`, `p50`, `p95`, and `max` latency in microseconds (`us`).
5. **Optional Live MPU-6050 Sensor Streaming (`#define USE_LIVE_MPU6050 1`)**: Captures 6-axis IMU windows over I2C, normalizes using train-split statistics (`sensor_params.h`), and quantizes directly into `int8_t` via `input->params.scale` and `input->params.zero_point`.

---

## 1. Export & Copy Firmware Artifacts

Generate the INT8 TFLite FlatBuffer, aligned C array, normalization header, and golden parity sample from the repository root:

```bash
# Option A: Real UCI-HAR 6-class model (recommended)
.venv/bin/python scripts/download_uci_har.py
.venv/bin/python run_pipeline.py --config configs/imu_esp32_uci_har.yaml

cp artifacts/imu_esp32_uci_har_v1/model_data.h \
   artifacts/imu_esp32_uci_har_v1/model_data.cc \
   artifacts/imu_esp32_uci_har_v1/sensor_params.h \
   artifacts/imu_esp32_uci_har_v1/test_sample.h \
   examples/esp32_imu/main/

# Option B: Synthetic 5-class stress-test model
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml
cp artifacts/imu_esp32_v1/{model_data.h,model_data.cc,sensor_params.h,test_sample.h} examples/esp32_imu/main/
```

> **Note**: Generated `model_data.*`, `sensor_params.h`, and `test_sample.h` files are excluded from source control inside `examples/esp32_imu/main/`; `main/CMakeLists.txt` checks for all four headers/sources at configure time.

---

## 2. Build, Flash, and Monitor (ESP-IDF >= 5.0)

Source your ESP-IDF environment (`source $IDF_PATH/export.sh`), then build for either classic Xtensa **ESP32** or RISC-V **ESP32-C3**:

### ESP32 (Xtensa LX6)

```bash
cd examples/esp32_imu
idf.py set-target esp32
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

### ESP32-C3 (RISC-V)

```bash
cd examples/esp32_imu
idf.py set-target esp32c3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

*(On Windows, replace `/dev/ttyUSB0` with your COM port, e.g. `COM3`.)*

---

## 3. Optional Live MPU-6050 I2C Wiring (`USE_LIVE_MPU6050 1`)

Mount the IMU at the waist, aligned to the training axes. The signed, one-based
`dataset.sensor_axes` maps sensor axes into model X/Y/Z for both sensors. For example,
`[2, -1, 3]` means Y, negative X, Z. Start at rest so the gravity estimate initializes
correctly. UCI-HAR uses a continuous causal 0.3 Hz gravity estimator in g and converts
degrees/s to radians/s at 50 Hz. This approximates the dataset's offline filtering.
Validate against labeled board recordings before relying on live accuracy. The synthetic
profile retains gravity and degrees/s at 100 Hz. Set the FreeRTOS tick rate to an integer
multiple of the sampling frequency. Inference and logging must finish before the next tick
deadline to maintain uniform sampling.

Set `#define USE_LIVE_MPU6050 1` in `main/main.cpp` and wire an MPU-6050 IMU (`0x68` address, 3.3V logic):

| MPU-6050 Pin | ESP32 Default GPIO | ESP32-C3 Default GPIO | Notes |
|---|---|---|---|
| `VCC` | `3V3` | `3V3` | Do not feed 5V into GPIO |
| `GND` | `GND` | `GND` | Common ground |
| `SDA` | `GPIO 21` | `GPIO 8` | Override via `-DMPU6050_I2C_SDA_PIN=...` |
| `SCL` | `GPIO 22` | `GPIO 9` | Override via `-DMPU6050_I2C_SCL_PIN=...` |

---

## 4. Expected Serial Console Output Format

```text
I (...) esp32_imu_tflm: Loaded INT8 TFLM flatbuffer (<bytes> bytes, shape=[1,1,128,6], classes=<K>)
I (...) esp32_imu_tflm: AllocateTensors OK | arena_used_bytes=<used_bytes> / 16384
I (...) esp32_imu_tflm: Golden test #<idx> | truth=<y> (<name>) | expected=<c> (<name>) | predicted=<c> (<name>) | max_int8_diff=0
I (...) esp32_imu_tflm: Benchmark (N=50) | min=<min_us> us | p50=<p50_us> us | p95=<p95_us> us | max=<max_us> us | mean=<mean_us> us
```
