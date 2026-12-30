# Edge Compress Pipeline technical reference

[Project overview](../README.md) · [Historical results](HISTORICAL_RESULTS.md) · [Target profiles](#hardware-target-profiles) · [Setup and datasets](#quickstart) · [Deployment packages](#portable-deployment-packages)

Run commands from the repository root. The release matrix records the scope of v1.0.0. See the [standalone TFLite workflow](#inspect-an-external-tflite-model) for subsequent additions.

Set `enabled: false` to reuse a stage checkpoint. Keep the original data available for resume, export and evaluation. Use `--dry-run` to inspect the plan without loading data.

## v1.0.0 Support Matrix

| Tier | Scope | Status & Boundaries |
|---|---|---|
| **Verified** | Software pipeline & CI | Stages 0–4, `eval/benchmark.py`, `eval/pareto_sweep.py`, `eval/robustness.py`, `eval/adaptive.py`, `eval/run_ablation.py`, locked Python 3.12 CPU CI (Linux/Windows), ESP-IDF v5.3.2 cross-builds (ESP32/ESP32-C3 live + C3 USB), and isolated ModelOpt CPU tests. |
| **Verified** | Physical synthetic ESP32-C3 SuperMini | `measured_feasible` / `feasible: true` on one board and boot: 40/40 validation predictions matched host LiteRT, 236,864 B Flash (< 262,144 B app cap), 100,314 B SRAM under campaign contract, 5.048 ms P95 invoke, 100 consecutive live windows. Stationary recording only; see [C3 qualification](C3_USB_QUALIFICATION.md#verified-campaign). |
| **Verified** | Host RTX 3050 seed-42 diagnostic replay | Commit `21a6848` ModelOpt symmetric Max PTQ & TensorRT companion layout replay reproduced exact 2,700-row validation and ORT/TRT parity (`0/2,700` disagreements). Host diagnostic only (non-Jetson, `deployment_qualified=false`); see [MODELOPT_PTQ.md](MODELOPT_PTQ.md#rtx-3050-seed-42-reproduction). |
| **Simulated** | ESP32 Xtensa QEMU MAC16 A/B | `evidence_kind: simulated` (`qemu-system-xtensa` 9.0.0, non-physical): `CONFIG_NN_ESP32_MAC16=y` failed (`max_int8_diff=38`), disabled passed 4/4 (`max_int8_diff=0`), each reproduced twice. Root cause unresolved; production `sdkconfig.defaults` unchanged. See [ROBUSTNESS_ACCEPTANCE.md](ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848). |
| **Simulated** | ARM64 Ubuntu 24.04.5 / ORT 1.32.0 CPU replay | `evidence_kind: simulated` (`qemu-aarch64` 10.2.1, non-physical): 32/32 class agreement and `3.814697265625e-6` max abs diff per graph on 32 validation probes. CPU-only; provides no GPU, TensorRT, timing, memory, thermal, or power qualification. See [MODELOPT_PTQ.md](MODELOPT_PTQ.md#simulated-arm64-ubuntu-24045-cpu-replay). |
| **Deferred to `v1.1.0+` / Blocked** | Physical Xtensa ESP32 & MAC16 root cause | Requires physical Xtensa ESP32 A/B validation to separate QEMU emulation from `esp-nn` 1.6.0 kernel behavior plus physical memory, parity, and timing capture. |
| **Deferred to `v1.1.0+` / Blocked** | Real UCI-HAR MCU & synchronized energy | Real-data MCU firmware qualification, independent repeatability, and synchronized external rail energy measurements remain uncollected. |
| **Deferred to `v1.1.0+` / Blocked** | Native NVIDIA Jetson qualification | Native FP32/FP16/INT8 TensorRT builds, validation parity, precision/fallback audit, peak memory/workspace, sustained latency/throughput, throttling, and power traces remain blocked. |
| **Deferred to `v1.1.0+` / Blocked** | TensorRT strict INT8 & FP32-output contract | `verified_formats=false` (FP32 biases/outputs, unverified accumulator precision) and `floating_output_contract=pending` (`deployment_qualified=false`) pending externally registered confirmation. |
| **Deferred to `v1.1.0+` / Blocked** | OSF `paired-v2` studies | Both registered OSF `paired-v2` five-seed studies (UCI-HAR and EuroSAT RGB) remain **BLOCKED** pending registered execution, validation freeze, and untouched confirmation. |
| **Deferred to `v1.1.0+` / Blocked** | EuroSAT geographic metadata | `split_policy: geographic_strict` and regional transfer remain unverified without GeoTIFF/CRS spatial metadata (`data.geo_metadata_path`). |

## Experimental integrity

**RC1 results are historical.** New standard and research profiles share the official UCI-HAR holdout and duplicate-isolated EuroSAT splits. Geographic transfer remains unverified. Training stages, benchmarking and robustness diagnostics use validation by default. See [final scoring and resume](INTEGRITY_GATES.md#study-wide-validation-freeze) for the required runtime checks, frozen winners and new artifact directories. Old results cannot qualify a new run.

## Robustness and release decision

**Scoped `v1.0.0` release decision.** The `v1.0.0-rc1` tag is preserved, and unresolved physical, strict-INT8, OSF `paired-v2`, and geographic items are deferred to `v1.1.0+` (see [support matrix](#v100-support-matrix)). A [300-image EuroSAT validation diagnostic](ROBUSTNESS_ACCEPTANCE.md) reproduced the noise sensitivity across FP32, QAT INT8 and ORT. The historical 52.56% retention averages 18 stresses. At σ = 0.10 the historical 6.17% is absolute Macro-F1. See the [validation curves](assets/radiometric_validation.svg) and [adaptive screen](METHODOLOGY.md#adaptive-screen) before interpreting either number.

Both size-optimized synthetic live builds now fit the unchanged 256 KiB application Flash cap. See the [linker and runtime evidence](ROBUSTNESS_ACCEPTANCE.md#hardware-evidence). The RTX 3050 host showed floating-point pooling in an INT8 request. Only the specific ESP32-C3 application below has physical evidence of feasibility. [Measurement campaigns](hardware_optimization.md#re-score-hardware-results) require artifact and execution context matches.

Follow-up `21a6848` checks remain non-physical: see the [RTX 3050 seed-42 reproduction and simulated ARM64 ORT 1.32.0 CPU replay](MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) (strict INT8 and floating-output qualification pending; 32/32 class agreement, max abs diff `3.814697265625e-6`, simulated) and the [simulated ESP32 QEMU MAC16 A/B diagnostic](ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848) (MAC16 enabled failed with INT8 error 38, disabled passed 4/4 with zero error; root cause unresolved, defaults unchanged).

## Statistical reporting for new studies

The [prospective protocol](BENCHMARK_PROTOCOL.md#prospective-analysis-and-evidence) defines two primary accuracy comparisons before evaluation. The report separates these from exploratory endpoints, reports raw and Holm-adjusted probabilities, and gives paired effects with confidence intervals. UCI-HAR also reports uncertainty across held-out subjects separately from training-seed variability. Equivalence and non-inferiority require prespecified margins.

Follow the [registered benchmark procedure](BENCHMARK_PROTOCOL.md#register-before-execution). Run `--plan-only` in a fresh directory, register the plan externally, then supply `--resume --expected-plan-sha256` with that registered digest on every execution. Review `analysis_plan.json` and `research_summary.json` alongside the full ablation report. Claims prompted by earlier test results require untouched confirmation data. Fresh simulation draws on the same samples only check sensitivity to perturbations. **Corrected five-seed results and historical subject intervals are pending.** Existing tables use the original unadjusted protocol.

## Directory Layout

```text
edge-compress-pipeline/
├── configs/
│   ├── imu_esp32.yaml                  # Standard ESP32 / TFLM 1D IMU profile (synthetic)
│   ├── imu_esp32_uci_har.yaml          # Standard ESP32 / TFLM 1D IMU profile (real UCI-HAR)
│   ├── gpu_sbc.yaml                    # Standard Edge GPU / SBC 2D vision profile (synthetic)
│   ├── gpu_sbc_eurosat.yaml            # Standard Edge GPU / SBC 2D vision profile (real EuroSAT RGB)
│   ├── ci/
│   │   ├── imu_esp32_ci.yaml           # Lightweight CI smoke config (~10s CPU)
│   │   └── gpu_sbc_ci.yaml             # Lightweight CI smoke config (~10s CPU)
│   └── research/
│       ├── imu_esp32_uci_har_research.yaml   # Full 5-seed UCI-HAR protocol (official_subject_holdout)
│       └── gpu_sbc_eurosat_research.yaml     # Full 5-seed EuroSAT protocol (deduplicated/geographic)
├── data/
│   ├── __init__.py                     # Target-aware build_dataloaders(cfg) factory
│   ├── imu_dataset.py                  # Synthetic & strict subject-wise real IMU loaders + audit
│   └── vision_dataset.py               # Synthetic RGB + exact/dHash deduplicated & geographic loaders
├── docs/
│   ├── METHODOLOGY.md                  # Mathematical formulations (pruning, KD, QAT, SRAM, stats)
│   ├── BENCHMARK_PROTOCOL.md           # CI vs. 5-seed research protocols & perturbation schedules
│   ├── DEPLOYMENT_GUIDE.md             # ESP32 TFLM & Edge GPU/TensorRT guides + hardware checklists
│   ├── AUDIT_TRACEABILITY_v1.0.0-rc1.md # Repository audit & Requirement Traceability Matrix
│   └── assets/                         # Verified workflow, Pareto, ablation & robustness figures
├── models/
│   ├── __init__.py                     # Target-aware build_model(cfg) factory
│   ├── imu_net.py                      # TFLM-compatible 1D-CNN (IMUNet)
│   ├── profiler.py                     # Target-agnostic MAC, params & peak SRAM profiler
│   └── vision_net.py                   # TensorRT/ONNX-friendly EdgeVisionNet 2D-CNN
├── scripts/
│   ├── download_eurosat.py             # Checksum-verified downloader & NPZ packer for EuroSAT RGB
│   └── download_uci_har.py             # SHA-256 verified downloader for the UCI HAR Dataset
├── stages/
│   ├── __init__.py
│   ├── 0_train_base.py                 # Baseline FP32 training (val-only selection)
│   ├── 1_prune.py                      # Physical structured channel pruning (DepGraph)
│   ├── 2_retrain.py                    # Recovery fine-tuning + Knowledge Distillation
│   ├── 3_quantize_qat.py               # BN folding, MinMax/Histogram/Percentile PTQ, INT8 QAT
│   ├── 4_export_edge.py                # Transactional Stage 4 orchestrator
│   └── export/                         # Modular ONNX, TFLite FlatBuffer, C++17 & parity modules
├── eval/
│   ├── __init__.py
│   ├── benchmark.py                    # Accuracy, Macro-F1, Confusion Matrix & latency benchmark
│   ├── pareto_sweep.py                 # Automated pruning & quantization Pareto stress-test
│   ├── robustness.py                   # Physical IMU sensor-noise & vision radiometric robustness
│   ├── run_ablation.py                 # Resumable 5-seed controlled ablation + paired stats + plots
│   └── statistics.py                   # Paired effects, Holm adjustment and practical margins
├── examples/
│   └── esp32_imu/                      # Standalone ESP-IDF TFLM firmware for ESP32 / ESP32-C3
├── utils/
│   ├── artifacts.py                    # Atomic writes, lineage, safe loads & contract validator
│   ├── config.py                       # YAML loading & multi-target schema validator
│   ├── reproducibility.py              # Deterministic seeding & DataLoader helpers
│   └── training.py                     # Shared device, evaluation, and checkpoint loaders
├── tests/                              # Unit, leakage, statistics, robustness & E2E suites
├── CHANGELOG.md                        # Versioned release history through v1.0.0
├── AGENTS.md                           # AI agent invariants & verification guide
├── run_pipeline.py                     # Single CLI entry point
├── pyproject.toml
└── requirements.txt
```

## Hardware-aware optimization

See the [RC1 integration notes](RC1_INTEGRATION.md) for verified builds, resource definitions, platform locks and remaining hardware checks.

Run `python -m eval.pareto_sweep --config configs/imu_esp32.yaml` or use `configs/gpu_sbc.yaml` to search structured pruning ratios. Each candidate gets a separate directory, a validation score and an assessment against the target limits. The sweep ranks eligible models by non-dominated sorting and saves the selected artifact path, SHA-256, full fronts and reasons for rejection. The test set is excluded from selection.

- [Configure limits, objectives and measured hardware results](hardware_optimization.md)
- [Review the UCI-HAR and EuroSAT optimization results and plots](optimization_results.md)

Stage 4 writes `hardware_report.json` with file size, theoretical weight storage, live activation memory, workspace assumptions and supplied device measurements. A required cost without evidence blocks selection. Use `--rescore` to apply new limits or import board results without retraining. The standard vision profiles default to compact signed QDQ for search and retain the original ONNX exports.

## Hardware Target Profiles

| Profile | Target Hardware | Model / Runtime | Status |
| :--- | :--- | :--- | :--- |
| `configs/ci/imu_esp32_ci.yaml` | ESP32 (CI smoke) | `IMUNet` 1D-CNN / TFLM (Synthetic IMU) | Active (CI) |
| `configs/ci/gpu_sbc_ci.yaml` | Edge GPU SBC (CI smoke) | `EdgeVisionNet` 2D-CNN / ORT (Synthetic RGB) | Active (CI) |
| `configs/imu_esp32.yaml` | ESP32 (256 KB SRAM / 64 KB Arena / 256 KB Flash) | `IMUNet` 1D-CNN / TFLM (Synthetic IMU) | Active |
| `configs/imu_esp32_uci_har.yaml` | ESP32 (256 KB SRAM / 64 KB Arena / 256 KB Flash) | `IMUNet` 1D-CNN / TFLM (UCI-HAR official holdout) | Active |
| `configs/research/imu_esp32_uci_har_research.yaml` | ESP32 (5-seed research) | `IMUNet` / TFLM (UCI-HAR `official_subject_holdout`) | Historical (5 seeds) |
| `configs/gpu_sbc.yaml` | Edge GPU SBC (4 GB SRAM / 512 MB Workspace) | `EdgeVisionNet` 2D-CNN / ORT & TRT (Synthetic RGB) | Active |
| `configs/gpu_sbc_eurosat.yaml` | Edge GPU SBC (4 GB SRAM / 512 MB Workspace) | `EdgeVisionNet` 2D-CNN / ORT & TRT (EuroSAT RGB) | Active |
| `configs/research/gpu_sbc_eurosat_research.yaml` | Edge GPU SBC (5-seed research) | `EdgeVisionNet` / ORT (EuroSAT deduplicated split) | [Historical (5 seeds)](HISTORICAL_RESULTS.md#eurosat-rgb-five-seed-results) |

## Quickstart

Python 3.12 is the minimum for the pinned NumPy and SciPy versions. The CPU locks and hosted tests cover Python 3.12 on Linux and Windows x86-64.

```bash
# 1. Create a Python 3.12 virtual environment and install CPU PyTorch + dependencies
uv venv .venv --python 3.12
uv pip install --torch-backend cpu --require-hashes -r locks/x86_64-unknown-linux-gnu.txt
uv pip check
# Windows x64 uses locks/x86_64-pc-windows-msvc.txt and .venv/Scripts/python.exe

# 2. Run unit & integration tests (ESP32 1D IMU + Edge GPU SBC 2D Vision)
.venv/bin/pytest -v

# 3. Inspect baseline IMUNet (1D) and EdgeVisionNet (2D) footprints
.venv/bin/python -m models.imu_net
.venv/bin/python -m models.vision_net

# 4. Run full ESP32 compression & TFLM export pipeline (synthetic stress-test)
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml

# 5. Download UCI-HAR (SHA-256 verified) and run real subject-wise ESP32 benchmark
.venv/bin/python scripts/download_uci_har.py
.venv/bin/python run_pipeline.py --config configs/imu_esp32_uci_har.yaml

# 6. Run automated Pareto pruning & quantization stress-test sweep (ESP32)
.venv/bin/python -m eval.pareto_sweep --config configs/imu_esp32.yaml

# 7. Run full Edge GPU / SBC 2D vision compression & FP32/FP16/QDQ ONNX pipeline (synthetic)
.venv/bin/python run_pipeline.py --config configs/gpu_sbc.yaml

# 8. Download EuroSAT RGB (checksum-verified) and run real 2D vision benchmark
.venv/bin/python scripts/download_eurosat.py
.venv/bin/python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml
```

For AI coding agents and automated CLI workflows, see [AGENTS.md](../AGENTS.md) for repository invariants, artifact paths, and verification commands.

## Inspect an external TFLite model

Bring your own model (BYOM) for [standalone TFLite inspection](TFLITE_INSPECTION.md). Run from the repository root with the dependencies above.

```bash
python -m deployment.inspect_tflite external.tflite --output inspection.json
```

The versioned JSON describes graph connectivity, tensor shapes and types, quantization, operator versions, file size and SHA-256. The initial profile covers static INT8 graphs with one input and one output. Inspection never executes the model or establishes hardware feasibility.

For an [ESP32 or ESP32-C3 preflight](TFLITE_PREFLIGHT.md), select a target to check the pinned runtime signatures, firmware resolver and estimated resource budgets.

```bash
python -m deployment.preflight_tflite external.tflite --target esp32c3 -o preflight.json
```

An incomplete budget returns `unverified` (exit 4). Even a complete estimate requires a separate build and physical qualification.

To [generate a standalone ESP32-C3 diagnostic project](TFLITE_FIRMWARE.md), supply representative inputs already quantized to the external model's INT8 grid. Generation uses the pinned Linux LiteRT runtime.

```bash
python -m deployment.generate_tflite_firmware external.tflite \
  --inputs vectors.npy --output artifacts/c3-diagnostic
```

The command prints the project manifest SHA-256. The separate offline build checks the linked application against the 256 KiB cap. Neither step establishes device parity.

## End-to-End ESP32 Deployment

For `target: esp32`, Stage 4 (`stages/4_export_edge.py`) emits four ready-to-compile C++17 firmware files under `artifacts/<experiment_name>/`:

- **`model_data.h` / `model_data.cc`**: 16-byte aligned INT8 `TFL3` FlatBuffer C array (`model_data`, `model_data_len`, `MODEL_DATA_SIZE_BYTES`).
- **`sensor_params.h`**: Input geometry (`[1, 1, T, C]`), class names, and train-split z-score `kChannelMean` / `kChannelStd` (with safe identity fallback `mean=0.0f, std=1.0f` when unstandardized) plus inline `NormalizeSensorChannel()` / `QuantizeNormalizedToInt8()` helpers.
- **`test_sample.h`** contains model-bound INT8 inputs, class IDs and reference logits for four validation windows by default. Generate with LiteRT for firmware deployment. The PyTorch fallback supports a class check only.

The [ESP-IDF validation guide](../examples/esp32_imu/README.md) covers pinned ESP32 and ESP32-C3 builds, configurable arena sizing, FreeRTOS streaming, labeled MPU-6050 replay, serial benchmarks and optional power traces.

## Portable deployment packages

After running the pipeline, package the corresponding Stage 4 export with the same configuration. Use a fresh output directory and pass the same `--experiment-name` if overridden. Each bundle contains models, class labels, preprocessing metadata, normalized validation inputs, a SHA-256 manifest and standalone inference scripts.

```bash
python -m deployment.package --config configs/imu_esp32.yaml --output artifacts/esp
python -m deployment.package --config configs/gpu_sbc.yaml --output artifacts/gpu
python artifacts/esp/inference.py
python artifacts/gpu/inference.py --mode fp16
```

See the [deployment guide](../deployment/README.md) for input formats, on-device TensorRT engine construction, precision fallback detection and numerical acceptance criteria.

## Measurement Methodology

- **Analytical Compute & Peak Activation SRAM (`models/profiler.py`)**: Parameter counts, exact Multiply-Accumulate operations (`MACs`), and peak activation memory are evaluated deterministically via forward hooks on a structural FP32 instance built from the saved `arch_config` (since converted `torch.ao.nn.quantized` modules pack weights out of standard `nn.Parameters`). Peak SRAM follows a conservative ping-pong adjacent-buffer model: $\max_l (\text{numel}(x_l) + \text{numel}(y_l)) \times \text{dtype\\_bytes}$, isolating tensor arena scaling without TFLM allocator fragmentation or runtime descriptor overhead.
- **Artifact Disk / Flash Footprint**: Stage 0–2 entries measure serialized `.pth` checkpoints; ESP32 Stage 4 measures the exported INT8 `model_int8.tflite` FlatBuffer (`TFL3`) and its aligned C byte-array length; GPU/SBC Stage 4 reports both `.pth` checkpoints and static `(1, 3, H, W)` (`(1, 3, 32, 32)` or `(1, 3, 64, 64)`) `model_fp32.onnx`, `model_fp16.onnx`, and `model_int8_qdq.onnx` file sizes in KB/MB.
- **Latency Benchmarking**: Reported latencies measure single-sample (`batch_size=1`) host CPU execution in PyTorch (`eval.benchmark`) or ONNX Runtime `CPUExecutionProvider` after warmup. They provide reproducible relative speedups on this host rather than physical ESP32 microcontroller cycles or Jetson TensorRT GPU inference timings.

## Limitations

- **EuroSAT spatial coverage**. Duplicate grouping keeps visually similar pairs in one split. Nearby patches may still share landscape features. Evaluating transfer to unseen regions requires spatial metadata and a geographic holdout.
- **Hardware scope.** The synthetic ESP32-C3 measurement does not qualify UCI-HAR firmware, Xtensa ESP32 or Jetson. Energy was not measured. Follow-up `21a6848` [ESP32 QEMU MAC16 A/B](ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848) and [ARM64 ORT 1.32.0 CPU replay](MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) runs are **simulated** (never physical), and the RTX 3050 seed-42 check remains host-only with strict INT8 and floating-output qualification pending. Both registered OSF paired-v2 studies remain **BLOCKED**.
- **Static Single-Branch Operator Scope & Eager QAT Deprecations**: `IMUNet` targets TFLM/ESP-DL compatible single-branch topologies (`Conv1d`, `BatchNorm1d`, `ReLU6`/`ReLU`, static `AvgPool1d`, `Linear`) without multi-branch residual skip connections or dynamic shapes. INT8 QAT uses PyTorch's eager `torch.ao.quantization` API (`dynamo=False` ONNX export), which emits PyTorch 2.15 deprecation warnings.

## Milestone Roadmap

- **`v0.1.0-foundations`**: Repository scaffolding, deterministic utilities, multi-target YAML configs, synthetic 6-axis IMU dataset (`T=128`, 5 classes + transient spikes), and TFLM-compatible `IMUNet` with MAC & peak SRAM estimator.
- **`v0.2.0-esp32-pipeline`**: End-to-end compression workflow (Stage 0 FP32 baseline, Stage 1 DepGraph structured pruning, Stage 2 KD recovery, Stage 3 BN-folded PTQ + INT8 QAT, Stage 4 ONNX/TFLite/C-array export, and automated cross-stage benchmarking).
- **`v0.3.0-pareto-sweep`**: Automated pruning/quantization Pareto stress-test sweep (`0.50`–`0.85`), `min_channels` safety guard, and 2-panel Pareto frontier visualization.
- **`v0.4.0-gpu-sbc`**: MIT license, target-aware model/dataloader factory dispatch, active `configs/gpu_sbc.yaml` profile (`EdgeVisionNet` 2D-CNN + synthetic RGB dataset), 2D structured pruning/`fbgemm` QAT, static FP32/FP16/INT8-QDQ ONNX exports, and ORT benchmarking.
- **`v0.5.0`**: Subject-wise real IMU loaders (CSV, NPZ, UCI-HAR), checkpoint `schema_version 1.0` contract validation, `models/profiler.py`, LiteRT-verified TFLite FlatBuffer fixes, `ruff` CI linting, Macro-F1 / Confusion Matrix diagnostics, `configs/imu_esp32_uci_har.yaml`, and SHA-256 download helper.
- **`v0.6.0`**: Real-world UCI-HAR 3-seed controlled ablation study (`eval/run_ablation.py`), Stage 4 C++17 firmware header exports (`sensor_params.h` with train-split channel standardization and `test_sample.h` golden INT8 parity vector), and standalone ESP-IDF TFLM firmware example for ESP32 / ESP32-C3 in `examples/esp32_imu/`.
- **`v0.7.0`**: Real-world EuroSAT RGB (`64×64`, 10-class) `gpu_sbc` benchmark (`configs/gpu_sbc_eurosat.yaml`), checksum-verified download and NPZ conversion helper (`scripts/download_eurosat.py`), stratified train-only vision loader, and verified static FP32/FP16/INT8-QDQ ONNX Runtime results (`93.53%` INT8 QDQ accuracy, `-74.7%` params, `-73.5%` MACs).
- **`v0.8.0`**: Temporal padding checks, live IMU preprocessing, checkpoint provenance, paired runtime diagnostics, symmetric QDQ export and controlled calibration and ablations.
- **`v1.0.0-rc1`**: Strict `official_subject_holdout` UCI-HAR leakage audit, SHA-256 + 64-bit `dHash` duplicate & geographic EuroSAT splitting, 5-seed controlled 8-arm ablations (`Compact From Scratch`, 95% Student-$t$ CIs, paired $t$/Wilcoxon tests, training cost, `--resume`), physical IMU & vision robustness suite, separated `configs/ci/` vs. `configs/research/`, verified five-seed UCI-HAR and EuroSAT RGB results and plots, and complete methodology/protocol/deployment/audit documentation.
- **`v1.0.0`** (scoped release): Added hardware-aware Pareto optimization, export quality/drift/bias-reference gates, validation-only selection freezes, `paired-v2` Holm-adjusted statistics and subject-clustered bootstrap, stratified robustness and adaptive screen, opt-in ModelOpt symmetric Max PTQ and TensorRT companion layout diagnostics, size-optimized ESP-IDF v5.3.2 live builds under 256 KiB, verified physical synthetic ESP32-C3 SuperMini qualification (`measured_feasible`), `21a6848` host/simulated evidence, the [`v1.0.0` support matrix](#v100-support-matrix), and MIT dependency compatibility notes.
- **`v1.1.0+`** (deferred / blocked): Physical Xtensa ESP32 qualification and `CONFIG_NN_ESP32_MAC16` root cause, real-data UCI-HAR MCU deployment and synchronized rail energy, native NVIDIA Jetson TensorRT qualification, strict INT8 and registered floating-output numerical qualification, both registered OSF `paired-v2` studies (currently **BLOCKED**), and EuroSAT GeoTIFF/CRS spatial metadata.

## License

This project is released under the MIT License — see [LICENSE](../LICENSE) for full details.

### Dependency & License Compatibility

- **Locked Python CPU environment (`locks/x86_64-unknown-linux-gnu.txt`, 39 packages)**: All direct and transitive packages use MIT-compatible permissive licenses (`MIT`, `MIT-CMU`, `0BSD`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `PSF-2.0`, `Matplotlib`, `Zlib`, `ISC`, `BSL-1.0`, `CC0-1.0`), plus `tqdm==4.70.2` dual-licensed `MPL-2.0 AND MIT` (permissive when used unmodified). Zero GPL, LGPL, AGPL, or proprietary packages are included.
- **Embedded firmware & optional GPU tooling**: `ESP-IDF` v5.3.2, `espressif/esp-tflite-micro` 1.4.4, and `espressif/esp-nn` 1.6.0 are Apache-2.0. Optional `nvidia-modelopt` (`locks/modelopt/`) is Apache-2.0; user-installed NVIDIA CUDA and TensorRT runtimes are governed by NVIDIA EULAs and are not redistributed by this repository.
- **Datasets**: UCI-HAR and EuroSAT RGB are not bundled and are downloaded separately by the user under their respective upstream terms.
