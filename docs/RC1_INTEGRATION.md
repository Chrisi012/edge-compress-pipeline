# RC1 hardware integration

This page records the original integration. See [current export gates and historical limitations](INTEGRITY_GATES.md) before reusing its evidence.

## What changed

The integration starts at [main c503a3f](https://github.com/Chrisi012/edge-compress-pipeline/tree/c503a3f). Merge commits `74ba5b6` and `088f8e9` include [#4](https://github.com/Chrisi012/edge-compress-pipeline/pull/4) at `ab8bacb` and [#5](https://github.com/Chrisi012/edge-compress-pipeline/pull/5) at `c52aa60`. Keep both merge commits when merging this branch. Merging the original branches separately would duplicate the integration.

The modular exporter still verifies temporary files before publication. It now checks full and compact affine and symmetric QDQ graphs, or a TFLite model and indexed C++ golden vectors. Checkpoints retain schema 1.0, model geometry, training order, split digests and stage lineage. New checkpoints allow changing budgets without retraining. Legacy target hashes require the original budgets. Re-export older bundles for the new file set and model-bound vectors.

The [five-seed results at the audit commit](https://github.com/Chrisi012/edge-compress-pipeline/blob/c503a3f/README.md) and [PR #4 search results](optimization_results.md) describe their original runs. The original datasets, figures and reports were left intact. Recomputing all 14 paired accuracy and Macro-F1 summaries from the saved EuroSAT rows reproduced every reported field. A new search or ablation can choose a different winner under the new constraints.

## Following a candidate

1. A [sweep](hardware_optimization.md) trains each pruning ratio in its own directory. Search uses validation data for scoring, export probes and golden vectors. Eligible candidates receive non-dominated ranks. The eight-arm study retains its validation Macro-F1 rule, then accuracy and smaller storage. It applies the same feasibility checks and fails if no compressed arm qualifies. Held-out scores are reported separately. Changing campaign contents invalidates ablation resume caches. A constant paired difference has zero standard error. Its t-statistic and p-value serialize as null and cannot support a superiority claim.
2. Check `hardware_report.json` or the `hardware` field of the export, benchmark, ablation row or package metadata. Compare the filename and SHA-256. The benchmark refreshes the assessment when it verifies an existing export. Stage 4 metrics record the original export. A sweep stores the resource record on each point and recalculates compliance on re-score.
3. `resources.artifact_bytes` is file length. Weight bytes describe parameters. Legacy peak SRAM columns describe adjacent structural activations. Export graph liveness includes intermediate tensors, datatype changes and configured workspace. Unspecified scratch is unknown. Unexported FP32 research controls use checkpoint length and structural estimates. Read each compliance check's source before quoting a number. The GPU arena estimate is a proxy for workspace. MACs remain structural.
4. Package a selected run with `python -m deployment.package --config PATH/TO/candidate_config.json --output artifacts/selected` from the original workspace. The config must reference the intended campaign and budgets. Use `--for-measurement` to collect evidence for a blocked candidate. Keep the resulting measurement-only label. Verification checks model digests against the manifest and selected resource record.

## Measurement campaigns

**Current prerequisite.** Add the [campaign context](hardware_optimization.md#re-score-hardware-results) to the YAML and pass `--context context.json` during collection. Reports from the original integration lack that identity and cannot be used directly.

Follow the [ESP32 procedure](../examples/esp32_imu/README.md) or [TensorRT procedure](../deployment/README.md). Use one device ID per board, software build and power setting. Retain the source reports, engine or firmware hashes and raw logs. From the repository root, convert one or more reports for the same device.

```bash
python -m deployment.measurements board-a.json board-b.json --output campaign.json
python -m eval.pareto_sweep --config configs/imu_esp32.yaml \
  --rescore artifacts/imu_esp32_v1/pareto_sweep.json \
  --device-id board-build-A --measurements campaign.json --require-measured
```

For current strict qualification use the [v2 campaign contract](hardware_optimization.md#re-score-hardware-results). Bind predictions and resource evidence to the same validation split, binary, graph, device and build. ESP32 requires live telemetry and independent application Flash enforcement. Jetson requires native precision, parity, thermal, power and memory evidence. Host reports and earlier builds below remain historical diagnostics. See [current build and inspection evidence](ROBUSTNESS_ACCEPTANCE.md#hardware-evidence).

## Reproduction and evidence

The CPU Python 3.12 environments use uv 0.13.16. For either x86-64 platform below, create an isolated environment and use the matching committed lock. Regenerate only for a dependency update.

```bash
platform=x86_64-unknown-linux-gnu  # or x86_64-pc-windows-msvc
uv venv --python 3.12
uv pip install --torch-backend cpu --require-hashes -r "locks/$platform.txt"
uv pip check
# Regeneration
uv pip compile requirements.txt --python-version 3.12 --python-platform "$platform" \
  --torch-backend cpu --generate-hashes --no-header --no-annotate -o "locks/$platform.txt"
```

The Python locks cover the CPU test environments. The ESP-IDF image is pinned by digest and each board has a component lock. TensorRT, CUDA, and board drivers remain platform-specific. Use the vendor stack for the actual device.

| Local check | Result |
| --- | --- |
| Historical baseline on Linux | 93 tests passed, 236 warnings. The baseline used the available PyTorch 2.16 CPU environment. |
| Integrated Linux, PyTorch 2.15 CPU | 132 passed, 125 warnings. Includes LiteRT and C++17 host checks. |
| Integrated Windows, PyTorch 2.15 CPU | 128 passed, 90 warnings. Skipped one symlink privilege check, two C++ checks without g++, and one Linux LiteRT check. |
| Both CPU environments | Locked installs, package consistency, Ruff, eight config dry runs, both synthetic pipelines and GPU bundle replay passed. Linux also replayed the IMU bundle. |
| Synthetic standard sweeps | At 50%, 70% and 80% pruning, both selected 50% by validation accuracy. LiteRT IMU scored 99.75% and compact signed ORT vision scored 99.25%. Both are estimated feasible. Both selected bundles replayed. Re-scoring with 8 KiB IMU and 16 KiB vision storage caps selected 70% in both. Strict measurement mode selected neither without a campaign. |
| ESP-IDF 5.3.2, live mode, synthetic CI IMU | ESP32 application 307,120 bytes, ESP32-C3 application 309,296 bytes. Both built successfully. Both exceed 256 KiB if the limit applies to the whole app. The 6,960-byte model alone fits. No budget was raised. |

On an RTX 3050 6 GB laptop GPU under WSL, TensorRT 10.13.3.9 built FP16 and signed INT8 engines with 128 MiB builder workspace, 10 warmups and 100 timed invocations. FP16 passed precision inspection and matched 16/16 validation predictions. On the CI profile, two engines from the same signed ONNX digest (`3a0255ef680f` prefix) matched 15/16 and 16/16. In the first plan, ONNX Runtime tied classes 3 and 8 on validation index 39. One INT8 step changed the winner to class 8. The selected compact graph from the standard sweep matched 16/16. **All INT8 engines showed floating-point global pooling.** No such timing qualified as verified INT8 evidence. Recheck each plan on its deployment GPU.

### Warning triage

Conversion now initializes disposable observers before strict checkpoint restoration. CI fails on uninitialized observer warnings. The unsafe-pickle fixture uses a supported protocol. The LiteRT intermediate probe disables delegate substitutions. Remaining warnings flag PyTorch eager quantization and storage deprecations, the required static TorchScript ONNX path, constant fake-quant flags during tracing, and a Linux quantized resize without a deterministic implementation. Keep these visible. Fixed seeds and controlled data order do not guarantee bitwise identity across backends.

### Remaining release checks

- [One synthetic ESP32-C3 build](C3_USB_QUALIFICATION.md#verified-campaign) passed physical review within the application Flash cap. Collect independent evidence for real-data MCU builds, Xtensa ESP32 and energy use.
- Validate on Jetson, including actual precision, repeated engine parity, end-to-end memory and energy. Laptop GPU results cannot qualify a Jetson.
- At review time GitHub reported unprotected `main` and no matching branch rules. Require a reviewed PR, stale approval dismissal after new pushes, resolved conversations, an up-to-date branch and the four checks `Python 3.12 (ubuntu-24.04)`, `Python 3.12 (windows-2025)`, `Firmware (esp32)` and `Firmware (esp32c3)`. Block force pushes and deletion. Keep merge commits enabled for this integration. No repository policies were changed.
