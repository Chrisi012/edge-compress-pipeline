# Edge Compress Pipeline

**Make neural networks smaller for microcontrollers and edge GPUs.** Use the built-in PyTorch examples for motion sensors and images, or bring a TensorFlow Lite model you already have.

[Quickstart](#quickstart) · [Bring your own model](#bring-your-own-model) · [Hardware support](#hardware-support) · [Documentation](#documentation)

## Will it fit?

A model can fit in your board’s flash storage and still run out of working memory (RAM) halfway through a prediction. Making it smaller can also change its answers. Edge Compress Pipeline helps you check both risks before you put firmware on a board.

## How it works

- **Built-in examples** remove less useful parts of a network, retrain the smaller model and try lower-precision numbers. Compare accuracy and size before choosing an export.
- **Your own model** skips training. Check its operations and estimated memory use, then generate an ESP32-C3 project that compares every output value against a reference from your computer.

![Two paths. Compress a built-in model and export TFLite or ONNX. Check an existing INT8 TFLite model and generate an ESP32-C3 diagnostic.](docs/assets/model-workflow.svg)

## Quickstart

From the repository root on Linux x86-64, use `uv` to set up Python 3.12 and preview the motion sensor example. The preview lists each step without training, downloading a dataset or connecting a board.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu --require-hashes -r locks/x86_64-unknown-linux-gnu.txt
python run_pipeline.py --config configs/ci/imu_esp32_ci.yaml --dry-run
```

[More examples and Windows setup](docs/TECHNICAL_REFERENCE.md#quickstart)

## Bring your own model

Use a trusted `external.tflite` with fixed shapes, one input, one output and a batch size of one. Supply representative inputs in `vectors.npy` as signed 8-bit integers (INT8), already scaled for your model.

```bash
python -m deployment.generate_tflite_firmware external.tflite \
  --inputs vectors.npy --output artifacts/c3-diagnostic
```

Check `artifacts/c3-diagnostic/preflight.json` for the memory estimate. Save the printed SHA-256 digest for the [separate build check](docs/TFLITE_FIRMWARE.md). This command never flashes a board.

**No model handy?** Generate two examples with `python -m tests.byom_fixtures artifacts/byom`. Here’s an excerpt from `artifacts/byom/cnn/project/manifest.json`.

```json
{
  "hardware_qualification": "not_assessed",
  "preflight_status": "unverified",
  "vectors": 3
}
```

Here, three inputs have reference answers. Some memory costs are still unknown, and the report contains no board measurements.

## Hardware support

| Target | What you can do | What’s verified |
|---|---|---|
| ESP32-C3 | Generate and build a TFLite Micro diagnostic | **Build verified** for the two examples above. **Physically verified** only for a [separate synthetic motion sensor app](docs/C3_USB_QUALIFICATION.md#verified-campaign) on one SuperMini. |
| ESP32 | Estimate memory and build the motion sensor app | **Simulated** in the QEMU emulator. One [optimized configuration](docs/TECHNICAL_REFERENCE.md#v100-support-matrix) gave different answers. Board tests are pending. |
| NVIDIA Jetson | Export ONNX and build with TensorRT | **Host tested** on an [RTX 3050](docs/MODELOPT_PTQ.md#rtx-3050-seed-42-reproduction). Jetson testing is pending. |

For both ESP32 targets, the project caps the complete application binary at **256 KiB**. Memory estimates and successful builds cannot establish how a model behaves on a device.

## Documentation

[Model inspection](docs/TFLITE_INSPECTION.md) · [Memory estimates](docs/TFLITE_PREFLIGHT.md) · [Deployment](docs/DEPLOYMENT_GUIDE.md) · [Technical reference](docs/TECHNICAL_REFERENCE.md)

[Historical results](docs/HISTORICAL_RESULTS.md) · [Methods](docs/METHODOLOGY.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md) · [Audit history](docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md)

[Contributing](AGENTS.md#git-conventions) · [MIT license](LICENSE)
