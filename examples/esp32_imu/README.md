# ESP32 and ESP32-C3 deployment validation

## Build a reproducible firmware image

From the repository root in the Linux training environment with LiteRT installed, run the following. Choose a new output directory per build. Use `configs/imu_esp32_uci_har.yaml` after downloading UCI-HAR for real activity labels. The synthetic profile below exercises the deployment pipeline.

```bash
python run_pipeline.py --config configs/imu_esp32.yaml
python -m deployment.package --config configs/imu_esp32.yaml --output artifacts/esp
python artifacts/esp/inference.py

# In a separate shell with ESP-IDF v5.3.2 installed
source "$IDF_PATH/export.sh"
bash artifacts/esp/firmware/build.sh esp32 selftest
bash artifacts/esp/firmware/build.sh esp32c3 live
```

The bundle includes the C++17 project, model array, sensor constants, golden vectors, per-chip dependency locks and host replay source. Keep the bundle intact. The script creates an isolated project, checks resolved component versions and hashes (esp-tflite-micro 1.4.4 and esp-nn 1.6.0), then writes `build/size.txt` and `build/firmware.sha256`. The CI workflow builds both chips in live mode with a digest-pinned ESP-IDF image. Download the matching chip's build outputs and the input bundle from the same run.

In a [simulated ESP32 QEMU `selftest` A/B diagnostic](../../docs/ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848) at `21a6848`, enabling `CONFIG_NN_ESP32_MAC16` failed with `max_int8_diff=38` while disabling it passed 4/4 golden vectors with zero error (each reproduced twice). This evidence is simulated (never physical), its root cause remains unresolved, and `sdkconfig.defaults` is unchanged. Physical Xtensa ESP32 validation is still required.

## Physical validation campaign

For the **ESP32-C3 SuperMini on native USB**, follow the [opt-in USB qualification runbook](../../docs/C3_USB_QUALIFICATION.md). It uses the 40-row synthetic measurement bundle, GPIO6 SDA and GPIO7 SCL. The reset-after-open UART procedure below is for the original live mode.

Prepare a separate `--for-measurement` bundle and install its requirements on the host. Build in live mode, flash the resulting application, then close the serial monitor. Follow the [campaign contract](../../docs/hardware_optimization.md#re-score-hardware-results) to prepare the matched context. Keep the build directory intact.

```bash
bash artifacts/esp/firmware/build.sh esp32c3 live live-c3
# Flash from live-c3 using idf.py and the board's actual port.
python artifacts/esp/serial_validation.py /dev/ttyUSB0 live.log --windows 100
python artifacts/esp/telemetry.py live.log --build live-c3/build/acceptance.json \
  --device-id lab-c3-01 --evidence-kind physical --context context.json --output report.json
```

Reset when prompted. The two-second UART handshake follows golden checks. The host streams quantized validation windows in acknowledged chunks, then signals completion. The firmware hashes each received window before inference. Without the handshake normal live acquisition continues after the timeout. The benchmark runs on the inference task after allocating both stacks and the queue, while acquisition waits. The parser needs at least ten consecutive live windows with a complete memory record per window. It rejects missing sequences, queue losses, gaps, sensor errors, impossible timing or exhausted stack/heap. Retain the time series and report both first- and last-sample delay. Repeat independently on ESP32.

For optional energy, record a JSON synchronization sidecar with `clock` equal to `esp_timer_us`, `method`, `trace_sha256`, `application_sha256` and the aligned benchmark `start_us` and `end_us`. Include the actual external synchronization method. A meter trace without verified alignment cannot qualify energy.

## Flash and collect evidence

1. Confirm the chip, flash size (default 4 MB), port and power supply. Begin with `selftest` on either chip. It requires no sensor. In the generated build directory run `idf.py menuconfig` under **Edge deployment validation** to change the 16 KiB arena, timed invocation count or logit tolerance. Run `idf.py build size` and refresh the binary hash after any local changes.
2. Run `idf.py -p /dev/ttyUSB0 flash monitor | tee ../boot.log`. Substitute the actual port. Save exactly one complete boot, including all golden checks and the `EDGE_BENCH` line. Archive the board revision, SDK configuration, binary digest, size report, power settings and unedited serial log. Repeat separately on each board.
3. Require a matching model digest, valid shapes and quantization, successful allocation, top-1 agreement and a maximum error of one INT8 step per logit at default settings. Stage 4 uses four evenly spaced validation windows by default. Change `stages.export_edge.golden_vectors` to 1–32 before export. The package requires LiteRT references. A class-only fallback cannot qualify a benchmark.
4. From the repository root run `python artifacts/esp/telemetry.py boot.log --device-id lab-c3-01 --output artifacts/board.json`. Supply a unique device ID. For optimization use the physical validation campaign above. Keep the live stream and memory lines together for jitter, error counters, minimum stack and heap, first-sample-to-result and last-sample-to-result percentiles. For energy, append `--power meter.csv --power-sync sync.json` with strictly increasing `timestamp_us,power_mw` rows synchronized to the same boot's `esp_timer` clock. Use an external meter, document rail, synchronization method and sample rate, and cover the entire timed interval. The parser interpolates at both boundaries and integrates total rail power per invocation in mJ. Omit the option without a synchronized trace.
5. Check the TFLM arena high water against its configured capacity. If allocation fails, increase capacity and rebuild. Track static DRAM in the linker size report, free internal 8-bit heap, minimum free bytes, largest block and task stack watermark in `EDGE_MEMORY`. Heap high water is a separate diagnostic. It excludes static reservations such as the arena and can combine minima from different heap regions. Avoid summing it with the arena or reporting it as total peak SRAM. Flash reports the verified running app image length. Model bytes are included in that image.

Timing covers batch-one TFLM Invoke after ten warmups, before streaming. Firmware reports nearest-rank p50/p95/p99 in microseconds and invocations per elapsed second over 100 runs by default. The parser exposes p95 as `latency_ms`. Compare repeated boots under the same conditions. A successful cross-build alone establishes no board measurements.

## Record and replay an MPU-6050 stream

For the separate [bench rotation pilot](../../docs/IMU_PILOT.md), use its [PowerShell runbook](../../docs/IMU_PILOT_POWERSHELL.md). Pilot labels and session splits are independent of the synthetic classifier and OSF studies.

Disconnect power before wiring. Use 3.3 V logic, common ground and SDA/SCL pull-ups. Check the board schematic before choosing a build.

| Target and mode | SDA / SCL | Console |
|---|---|---|
| ESP32 `live` | GPIO21 / GPIO22 | UART |
| ESP32-C3 `live` | GPIO8 / GPIO9 | UART |
| ESP32-C3 `supermini-live` | GPIO6 / GPIO7 | UART |
| ESP32-C3 `usb-qualification` | GPIO6 / GPIO7 | Native USB Serial/JTAG |

Ordinary `live` builds retain the original defaults and `MPU6050_I2C_SDA_PIN` / `MPU6050_I2C_SCL_PIN` overrides. On C3, [GPIO2, GPIO8 and GPIO9 select the boot mode at reset](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32c3/schematic-checklist.html). A peripheral holding a line low can interfere with boot. GPIO6/7 avoid these straps but can conflict with [external pad JTAG](https://docs.espressif.com/projects/esp-idf/en/v5.3.2/esp32c3/api-guides/jtag-debugging/configure-other-jtag.html). Both SuperMini modes reject conflicting pin overrides.

For a **UART** SuperMini already wired to GPIO6/7, use a fresh bundle with the current firmware.

```bash
bash artifacts/esp/firmware/build.sh esp32c3 supermini-live live-supermini
```

This enables `CONFIG_EDGE_C3_SUPERMINI` and records both pins in `build/acceptance.json`. Use the [USB procedure](../../docs/C3_USB_QUALIFICATION.md) for native USB qualification.

After `EDGE_VALIDATE ready`, unarmed live firmware waits up to two seconds for `V` (start validation) or `X` (skip). Other bytes do not restart the timer. Expiry continues live startup. After `V`, malformed input or a missing command fails validation. An armed USB session requires the first `V` and the complete ordered exchange.

Before configuring the sensor, firmware checks [WHO_AM_I](https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Register-Map.pdf#page=45) at register `0x75`. Expected identity is `0x68` even if AD0 changes the bus address from the default `0x68` to `0x69`. On `EDGE_FAIL stage=imu_init`, acquisition and inference tasks stay stopped. Check the reported operation, pins, address and error code. For a read failure, check wiring and AD0. For an identity mismatch, compare the observed value with the sensor part number.

Start at rest and align the waist-mounted sensor with the training axes. Set `dataset.sensor_axes` before export, e.g. `[2, -1, 3]` maps Y, negative X, Z. The UCI-HAR profile estimates gravity continuously at 50 Hz with a causal 0.3 Hz filter and converts degrees/s to radians/s. Validate this approximation of offline preprocessing with labeled recordings. The synthetic profile retains gravity and degrees/s at 100 Hz.

A higher-priority periodic FreeRTOS task timestamps I2C reads and enqueues samples without waiting for inference. The consumer filters once per sample and reads 128-sample circular windows every 64 samples. Sequence loss or a timing deviation over half a period resets the filter and ring. Keep the 1 kHz tick or an integer multiple of the sample rate. Check drops, I2C errors, gaps, absolute jitter, queue occupancy and memory over a sustained stream. Investigate losses before accepting results. Logging adds UART load. Disable `EDGE_RECORD_IMU` for a separate performance run.

Save one labeled activity per recording. Use a single-boot monitor log containing `EDGE_IMU` records, or CSV with header `timestamp_us,sequence,ax,ay,az,gx,gy,gz` in microseconds, sequence number, g and degrees/s. Select the zero-based label from `labels.json` and use the firmware hop.

```bash
python artifacts/esp/recording.py capture.log --subject S01 --label 0 \
  --hop 64 --check-cpp --output artifacts/S01-walk.npz
```

The host compares each INT8 code against a g++ build of the firmware preprocessing and ring headers. This checks software parity on the capture. Verify the actual board predictions separately. NPZ contains unstandardized `x[N,C,T]`, `y`, `subject_ids` and `input_int8[N,T,C]`. Concatenate captures with consistent labels and units across subjects before subject-wise training. Keep overlapping windows from one subject in the same split.
