# Edge Compress Pipeline

**Compress neural networks for small devices and check how much memory they need.**

Edge Compress Pipeline is an open-source Python toolkit for microcontrollers and edge GPUs. Start with a motion sensor or image classification example, or bring your own TensorFlow Lite model. You can try it on a laptop without a development board.

[Install](#installation) · [Run the demo](#quickstart) · [Bring your own model](#bring-your-own-model) · [Hardware](#hardware-compatibility) · [Docs](#documentation)

## Key features

- **Compare smaller models.** Remove less useful parts of a PyTorch network and use 8-bit numbers to save space. See how each change affects accuracy.
- **Check memory limits.** A model can fit in flash storage and still run out of RAM during a prediction. Check both budgets and see which costs still need measuring.
- **Test the outputs.** Export to TFLite or ONNX. For supported TFLite models, generate an ESP32-C3 project that checks every output value against a reference from your computer.

![Two paths. Compress a built-in model and export TFLite or ONNX. Check an existing INT8 TFLite model and generate an ESP32-C3 diagnostic.](docs/assets/model-workflow.svg)

## Installation

On **Linux x86-64**, install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands to set up Python 3.12 and the CPU dependencies.

```bash
git clone https://github.com/Chrisi012/edge-compress-pipeline.git
cd edge-compress-pipeline
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu --require-hashes -r locks/x86_64-unknown-linux-gnu.txt
```

[Windows setup and other examples](docs/TECHNICAL_REFERENCE.md#quickstart) · The TFLite examples below use the Linux environment.

## Quickstart

Build a small activity classifier from synthetic motion sensor data, package it and run it on your computer.

```bash
python run_pipeline.py --config configs/ci/imu_esp32_ci.yaml
python -m deployment.package --config configs/ci/imu_esp32_ci.yaml --output artifacts/esp
python artifacts/esp/inference.py
```

The last command prints 16 predictions with labels such as `walk` and `idle`. Open `artifacts/esp/` to find the compressed model, sample inputs and the script that runs them.

## Bring your own model

Already have an INT8 TFLite model? Skip training. Use a trusted model with fixed shapes, one input, one output and a batch size of one. Put representative inputs in `vectors.npy` as signed 8-bit integers scaled for your model.

```bash
python -m deployment.inspect_tflite external.tflite -o inspection.json
python -m deployment.generate_tflite_firmware external.tflite \
  --inputs vectors.npy --output artifacts/c3-diagnostic
```

Check `artifacts/c3-diagnostic/preflight.json` for estimated memory use. Save the printed SHA-256 digest for the [ESP32-C3 build check](docs/TFLITE_FIRMWARE.md). These commands never flash a board.

## Hardware compatibility

| Target | Supported workflow | Verification status |
|---|---|---|
| ESP32-C3 | Generate and build a TFLite Micro diagnostic | **Physically verified** on a SuperMini for the [MLP and CNN examples](docs/TFLITE_QUALIFICATION.md#verified-fixtures) and a [separate synthetic motion sensor app](docs/C3_USB_QUALIFICATION.md#verified-campaign). Other models need their own checks. |
| ESP32 | Estimate memory and build the motion sensor app | **Simulation** in QEMU exposed [different outputs](docs/TECHNICAL_REFERENCE.md#v100-support-matrix) with one optimization enabled. Board tests are pending. |
| NVIDIA Jetson | Export ONNX and build with TensorRT | **Host testing** used an [RTX 3050](docs/MODELOPT_PTQ.md#rtx-3050-seed-42-reproduction). Jetson tests are pending. |

This project limits the application binary to **256 KiB** on both ESP32 targets. A successful build still needs a device test to confirm memory use and predictions.

## Documentation
### Physical hardware validation

<img src="docs/assets/esp32c3-test-setup.jpeg" width="480" alt="ESP32-C3 SuperMini with MPU6050 sensor">

ESP32-C3 SuperMini with an MPU6050 motion sensor.

| Measurement | Result |
|---|---:|
| P95 inference latency | 5.048 ms |
| Validation prediction agreement | 40/40 |
| Firmware size | 231.3 KiB |

Results apply to the qualified synthetic IMU application.

[Full qualification report](docs/C3_USB_QUALIFICATION.md)
- **Check a model** · [TFLite inspection](docs/TFLITE_INSPECTION.md) · [Memory estimates](docs/TFLITE_PREFLIGHT.md)
- **Deploy** · [ESP32 and Jetson guide](docs/DEPLOYMENT_GUIDE.md) · [Technical reference](docs/TECHNICAL_REFERENCE.md)
- **Explore the evidence** · [Historical results](docs/HISTORICAL_RESULTS.md) · [Methods](docs/METHODOLOGY.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md) · [Audit history](docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md)

[Contributing](AGENTS.md#git-conventions) · [MIT license](LICENSE)
