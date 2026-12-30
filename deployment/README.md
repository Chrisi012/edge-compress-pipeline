# Deploy and verify a release

Use the [packaging commands](../docs/TECHNICAL_REFERENCE.md#portable-deployment-packages) after a successful Stage 4 run with the matching data and config. Re-export older models to generate indexed golden vectors. Use Linux with LiteRT for ESP32. Follow the [firmware guide](../examples/esp32_imu/README.md) for cross-compilation, board measurements, IMU recording and replay.

## Transfer and smoke test

Copy the entire output directory to a trusted machine. Keep reports and engines outside the bundle. Use a compatible Python environment and install the bundled requirements for CPU replay. The scripts check SHA-256 digests before inference. Protect the manifest separately during distribution, since file checksums cannot authenticate a replaced package.

```bash
cd artifacts/gpu
python -m pip install -r requirements.txt
python inference.py --mode fp32
python inference.py --mode fp16
python inference.py --mode int8
```

The default samples are 16 evenly spaced normalized validation inputs. `--input file.npy` accepts a single raw CHW RGB tensor (uint8 or float in [0,1]) or a CT array of conditioned IMU features before standardization. Use the shape in `metadata.json`. The scripts apply the saved train statistics and print labels and logits. The ESP32 script uses LiteRT. The GPU bundle includes both the affine QDQ graph (`affine`) for ORT and the symmetric signed QDQ graph (`int8`) for TensorRT.

The default model matches the hardware report. The compact graphs have modes `compact_affine` and `compact_int8`. The TensorRT INT8 runner automatically uses the compact signed graph when selected. A separate signed graph cannot provide measurement evidence for an affine export. Use `--for-measurement` when packaging a candidate that still lacks required measurements. Its metadata records this restriction.

## Jetson acceptance procedure

1. Record Jetson SKU, JetPack, CUDA, TensorRT, power mode, clocks, ambient conditions and cooling. Stabilize the board and monitor throttling with `tegrastats`. Use TensorRT 10, matching CUDA Python bindings, NumPy and ONNX Runtime for the target Python ABI. Prefer the JetPack TensorRT installation. Use a compatible ARM64 ORT build if a wheel is unavailable.
2. Run the CPU smoke test. Build all three plans **on this GPU** from the packaged ONNX files. Never transfer an engine from a different host as validation evidence.

   ```bash
   python tensorrt_runner.py --output ../jetson-run-01 --mode all --runs 1000 --device-id orin-01-build-A --strict-precision --evidence-kind physical
   ```

3. Keep the serialized plans, detailed inspector JSON, per-mode reports and device logs together. Compare model and plan hashes. Check all validation vectors against the matching ORT graph. Require identical top-1 and every logit within `atol=0.0001, rtol=0.00001` for FP32, `atol=0.025, rtol=0.02` for FP16 or two output quantization steps plus `1e-5` for INT8. Nonfinite values, a missing QDQ graph, build errors and parity failures fail the run.
4. Review the [engine inspector](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/EngineInspector.html) compute input formats and reported weight types. The report covers convolutions, pooling and matrix operations, including fused classifiers identified by ONNX metadata. Mixed compute inputs are reported as fallback, even when the graph deliberately specifies floating-point pooling. Explicit quantize/dequantize conversions are excluded. Opaque or missing evidence stays unresolved. Strict mode fails on either. These observations do not establish internal accumulator precision. Use `--mode fp16` or `--mode int8` to isolate failures.
5. The runner replays batch one, warms up ten times, then times enqueue and stream synchronization with resident device buffers. Percentiles use nearest ranks. Throughput includes loop overhead. Host transfers, model loading and preprocessing are excluded. Compare repeated runs in the same power mode. The reported workspace limit is a builder setting and context bytes are an engine requirement. Measure system memory separately on the board.

For optimization, collect `--mode int8 --context context.json` into a fresh output directory with strict precision. Follow the [campaign contract](../docs/hardware_optimization.md#re-score-hardware-results). For physical acceptance, package all ordered validation inputs with `--for-measurement`. Use native Jetson Linux with `--device-id`, `--strict-precision`, `--temperature` and `--power`. The last two arguments take readable hwmon paths in millidegrees Celsius and microwatts. The runner samples sensors and shared memory before, during and after timed inference. The midpoint read contributes to wall throughput, outside the individual invocation timers. Retain timestamped continuous traces for thermal stability, power and throttling. Snapshots cannot establish energy per inference. The inspector must account for every named compute operation, including fused clips. It checks every visible input and output, weights, bias and explicit compute precision. Missing weight formats or opaque kernels remain unresolved. `python -m deployment.pooling_probe BUNDLE NEW_OUTPUT` tests fixed full-field average pooling against the signed graph on static inputs. It requires ONNX, ORT, CUDA and TensorRT, uses a disposable graph and never emits a qualifying report.

Convert verified reports with [the campaign importer](../docs/RC1_INTEGRATION.md#measurement-campaigns). A class mismatch fails parity even if every logit passes its tolerance. Mismatch indices are positions in the bundle's `sample_indices` list.

Physical ESP32, ESP32-C3, sensor, power and Jetson results remain pending until collected on the corresponding devices.
