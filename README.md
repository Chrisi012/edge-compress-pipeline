# Edge Compress Pipeline — TinyML & Hardware-Aware Neural Network Compression

[![CI](https://github.com/Chrisi012/edge-compress-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Chrisi012/edge-compress-pipeline/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Edge Compress Pipeline is a PyTorch toolkit for TinyML and Embedded AI. It helps engineers fit activity recognition and image classification models within a device’s memory and compute budgets.

The model compression workflow combines structured pruning, knowledge distillation, post-training quantization (PTQ), and quantization-aware training (QAT). Pareto optimization highlights trade-offs between validation accuracy, model size, and computational cost.

Supported deployment paths include TFLite Micro on the ESP32 and RISC-V–based ESP32-C3, and ONNX export for TensorRT on NVIDIA Jetson.

**Scoped release (`v1.0.0`).** See the [v1.0.0 support matrix](#v100-support-matrix) for Verified, Simulated, and Deferred/Blocked boundaries. One [synthetic IMU application on an ESP32-C3 SuperMini](docs/C3_USB_QUALIFICATION.md#verified-campaign) passed physical qualification (`measured_feasible`). Historical `v1.0.0-rc1` five-seed tables remain descriptive, and both registered OSF `paired-v2` studies remain **BLOCKED**.

## Workflow Overview

![Workflow Overview](docs/assets/workflow_overview.jpeg)

Set `enabled: false` to reuse a stage checkpoint. Keep the original data available for resume, export and evaluation. Use `--dry-run` to inspect the plan without loading data.

## v1.0.0 Support Matrix

| Tier | Scope | Status & Boundaries |
|---|---|---|
| **Verified** | Software pipeline & CI | Stages 0–4, `eval/benchmark.py`, `eval/pareto_sweep.py`, `eval/robustness.py`, `eval/adaptive.py`, `eval/run_ablation.py`, locked Python 3.12 CPU CI (Linux/Windows), ESP-IDF v5.3.2 cross-builds (ESP32/ESP32-C3 live + C3 USB), and isolated ModelOpt CPU tests. |
| **Verified** | Physical synthetic ESP32-C3 SuperMini | `measured_feasible` / `feasible: true` on one board and boot: 40/40 validation predictions matched host LiteRT, 236,864 B Flash (< 262,144 B app cap), 100,314 B SRAM under campaign contract, 5.048 ms P95 invoke, 100 consecutive live windows. Stationary recording only; see [C3 qualification](docs/C3_USB_QUALIFICATION.md#verified-campaign). |
| **Verified** | Host RTX 3050 seed-42 diagnostic replay | Commit `21a6848` ModelOpt symmetric Max PTQ & TensorRT companion layout replay reproduced exact 2,700-row validation and ORT/TRT parity (`0/2,700` disagreements). Host diagnostic only (non-Jetson, `deployment_qualified=false`); see [MODELOPT_PTQ.md](docs/MODELOPT_PTQ.md#rtx-3050-seed-42-reproduction). |
| **Simulated** | ESP32 Xtensa QEMU MAC16 A/B | `evidence_kind: simulated` (`qemu-system-xtensa` 9.0.0, non-physical): `CONFIG_NN_ESP32_MAC16=y` failed (`max_int8_diff=38`), disabled passed 4/4 (`max_int8_diff=0`), each reproduced twice. Root cause unresolved; production `sdkconfig.defaults` unchanged. See [ROBUSTNESS_ACCEPTANCE.md](docs/ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848). |
| **Simulated** | ARM64 Ubuntu 24.04.5 / ORT 1.32.0 CPU replay | `evidence_kind: simulated` (`qemu-aarch64` 10.2.1, non-physical): 32/32 class agreement and `3.814697265625e-6` max abs diff per graph on 32 validation probes. CPU-only; provides no GPU, TensorRT, timing, memory, thermal, or power qualification. See [MODELOPT_PTQ.md](docs/MODELOPT_PTQ.md#simulated-arm64-ubuntu-24045-cpu-replay). |
| **Deferred to `v1.1.0+` / Blocked** | Physical Xtensa ESP32 & MAC16 root cause | Requires physical Xtensa ESP32 A/B validation to separate QEMU emulation from `esp-nn` 1.6.0 kernel behavior plus physical memory, parity, and timing capture. |
| **Deferred to `v1.1.0+` / Blocked** | Real UCI-HAR MCU & synchronized energy | Real-data MCU firmware qualification, independent repeatability, and synchronized external rail energy measurements remain uncollected. |
| **Deferred to `v1.1.0+` / Blocked** | Native NVIDIA Jetson qualification | Native FP32/FP16/INT8 TensorRT builds, validation parity, precision/fallback audit, peak memory/workspace, sustained latency/throughput, throttling, and power traces remain blocked. |
| **Deferred to `v1.1.0+` / Blocked** | TensorRT strict INT8 & FP32-output contract | `verified_formats=false` (FP32 biases/outputs, unverified accumulator precision) and `floating_output_contract=pending` (`deployment_qualified=false`) pending externally registered confirmation. |
| **Deferred to `v1.1.0+` / Blocked** | OSF `paired-v2` studies | Both registered OSF `paired-v2` five-seed studies (UCI-HAR and EuroSAT RGB) remain **BLOCKED** pending registered execution, validation freeze, and untouched confirmation. |
| **Deferred to `v1.1.0+` / Blocked** | EuroSAT geographic metadata | `split_policy: geographic_strict` and regional transfer remain unverified without GeoTIFF/CRS spatial metadata (`data.geo_metadata_path`). |

## Experimental integrity

**RC1 results are historical.** New standard and research profiles share the official UCI-HAR holdout and duplicate-isolated EuroSAT splits. Geographic transfer remains unverified. Training stages, benchmarking and robustness diagnostics use validation by default. See [final scoring and resume](docs/INTEGRITY_GATES.md#study-wide-validation-freeze) for the required runtime checks, frozen winners and new artifact directories. Old results cannot qualify a new run.

## Robustness and release decision

**Scoped `v1.0.0` release decision.** The `v1.0.0-rc1` tag is preserved, and unresolved physical, strict-INT8, OSF `paired-v2`, and geographic items are deferred to `v1.1.0+` (see [support matrix](#v100-support-matrix)). A [300-image EuroSAT validation diagnostic](docs/ROBUSTNESS_ACCEPTANCE.md) reproduced the noise sensitivity across FP32, QAT INT8 and ORT. The historical 52.56% retention averages 18 stresses. At σ = 0.10 the historical 6.17% is absolute Macro-F1. See the [validation curves](docs/assets/radiometric_validation.svg) and [adaptive screen](docs/METHODOLOGY.md#adaptive-screen) before interpreting either number.

Both size-optimized synthetic live builds now fit the unchanged 256 KiB application Flash cap. See the [linker and runtime evidence](docs/ROBUSTNESS_ACCEPTANCE.md#hardware-evidence). The RTX 3050 host showed floating-point pooling in an INT8 request. Only the specific ESP32-C3 application below has physical evidence of feasibility. [Measurement campaigns](docs/hardware_optimization.md#re-score-hardware-results) require artifact and execution context matches.

Follow-up `21a6848` checks remain non-physical: see the [RTX 3050 seed-42 reproduction and simulated ARM64 ORT 1.32.0 CPU replay](docs/MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) (strict INT8 and floating-output qualification pending; 32/32 class agreement, max abs diff `3.814697265625e-6`, simulated) and the [simulated ESP32 QEMU MAC16 A/B diagnostic](docs/ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848) (MAC16 enabled failed with INT8 error 38, disabled passed 4/4 with zero error; root cause unresolved, defaults unchanged).

## Statistical reporting for new studies

The [prospective protocol](docs/BENCHMARK_PROTOCOL.md#prospective-analysis-and-evidence) defines two primary accuracy comparisons before evaluation. The report separates these from exploratory endpoints, reports raw and Holm-adjusted probabilities, and gives paired effects with confidence intervals. UCI-HAR also reports uncertainty across held-out subjects separately from training-seed variability. Equivalence and non-inferiority require prespecified margins.

Follow the [registered benchmark procedure](docs/BENCHMARK_PROTOCOL.md#register-before-execution). Run `--plan-only` in a fresh directory, register the plan externally, then supply `--resume --expected-plan-sha256` with that registered digest on every execution. Review `analysis_plan.json` and `research_summary.json` alongside the full ablation report. Claims prompted by earlier test results require untouched confirmation data. Fresh simulation draws on the same samples only check sensitivity to perturbations. **Corrected five-seed results and historical subject intervals are pending.** Existing tables use the original unadjusted protocol.

## v1.0.0-rc1 Scientific Validation & Release Candidate

> **Historical evidence.** The tables and plots below retain the original protocol. Export checks used held-out probes and the former selector mixed checkpoint and deployable file sizes. The five-seed selections and deployment claims are pending revalidation. See [current gates and the EuroSAT validation replay](docs/INTEGRITY_GATES.md). Historical Flash columns describe file sizes and peak SRAM columns are analytical estimates.

`v1.0.0-rc1` introduces strict data-leakage controls (`official_subject_holdout` for UCI-HAR; exact SHA-256 + 64-bit `dHash` duplicate grouping and optional geographic splitting for EuroSAT), 5-seed controlled 8-arm ablations (including `Compact From Scratch (FP32)`), 95% Student-$t$ confidence intervals, paired statistical tests, physical-domain robustness suites, validation-only model selection, and separated lightweight CI vs. full research configurations.

- **Documentation Suite**: [Mathematical Methodology](docs/METHODOLOGY.md) · [Benchmark Protocol](docs/BENCHMARK_PROTOCOL.md) · [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) · [Audit & Traceability Matrix](docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md) · [Changelog](CHANGELOG.md)

### Verified 5-Seed UCI-HAR Research Ablation (`esp32`, Official 9-Subject Holdout)

Executed with `configs/research/imu_esp32_uci_har_research.yaml` across 5 training seeds (`42, 123, 456, 789, 999`) under `split_policy: official_subject_holdout` (`train`: 16 subjects / 5,524 windows; `val`: 3 subjects / 1,095 windows; `calibration`: 2 subjects / 733 windows; held-out `test`: 9 official UCI-HAR test subjects / 2,947 windows; `subject_overlap_count = 0`; `cross_split_exact_duplicates = 0`; standardizer fit strictly on `train`):

![UCI-HAR 5-Seed Controlled Ablation](docs/assets/ablation_uci_har.png)

| Configuration | Params | MACs | Flash (KB) | Peak SRAM (KB) | Test Acc (%) | Test Macro-F1 (%) | 95% CI Acc (%) | Cum. Time (s) | Cum. Train GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline FP32 | 30,982 | 709,184 | 133.80 | 16.00 | 90.54 ± 0.94 | 90.71 ± 0.91 | [89.37, 91.71] | 25.5 | 705.16 |
| + Structured Pruning (50%) | 8,326 | 198,944 | 43.12 | 8.00 | 36.20 ± 7.80 | 26.39 ± 6.88 | [26.52, 45.88] | 25.8 | 705.16 |
| Compact From Scratch (FP32) | 8,326 | 198,944 | 44.55 | 8.00 | 88.67 ± 1.50 | 88.94 ± 1.49 | [86.81, 90.53] | 19.2 | 197.81 |
| + Retrain (CE only, KD disabled) | 8,326 | 198,944 | 45.26 | 8.00 | 90.77 ± 1.04 | 90.93 ± 1.01 | [89.48, 92.07] | 39.3 | 837.03 |
| + Retrain (CE + KD) | 8,326 | 198,944 | 45.26 | 8.00 | 90.42 ± 0.99 | 90.62 ± 0.95 | [89.20, 91.65] | 43.5 | 993.73 |
| + PTQ INT8 (MinMax) | 8,326 | 198,944 | 13.85 | 2.00 | 87.98 ± 2.44 | 88.19 ± 2.44 | [84.95, 91.01] | 44.8 | 993.73 |
| + PTQ INT8 (Histogram) | 8,326 | 198,944 | 13.85 | 2.00 | 88.58 ± 2.05 | 88.84 ± 1.98 | [86.03, 91.12] | 45.2 | 993.73 |
| + QAT INT8 | 8,326 | 198,944 | 13.85 | 2.00 | 88.25 ± 1.08 | 88.52 ± 1.02 | [86.90, 89.59] | 120.9 | 1072.86 |

#### Historical paired comparisons (UCI-HAR, $n = 5$ seeds, unadjusted)

| Comparison (Candidate − Reference) | Δ Acc Mean ± SD (pp) | Δ Acc 95% CI (pp) | Paired $t$ $p$ | Wilcoxon $p$ | Evidence ($\alpha = 0.05$) |
|---|---:|---:|---:|---:|---|
| + Retrain (CE + KD) − + Retrain (CE only) | -0.35 ± 1.29 | [-1.95, +1.26] | 0.5821 | 0.6250 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |
| + Retrain (CE + KD) − Compact From Scratch | +1.76 ± 2.02 | [-0.75, +4.27] | 0.1239 | 0.1875 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |
| + Retrain (CE only) − Compact From Scratch | +2.10 ± 1.75 | [-0.07, +4.28] | 0.0549 | 0.0625 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |
| + PTQ (Histogram) − + PTQ (MinMax) | +0.60 ± 0.54 | [-0.07, +1.27] | 0.0691 | 0.0625 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |
| + QAT INT8 − + PTQ (Histogram) | -0.33 ± 1.32 | [-1.98, +1.31] | 0.6045 | 0.6250 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |
| + QAT INT8 − Baseline FP32 | -2.29 ± 0.38 | [-2.76, -1.82] | 0.0002 | 0.0625 | `paired_difference_detected` |
| + QAT INT8 − Compact From Scratch | -0.42 ± 2.05 | [-2.97, +2.13] | 0.6703 | 0.8750 | `inconclusive_ci_crosses_zero_or_p_ge_alpha` |

- **Validation-Only Selection**: Selecting strictly on `val` Macro-F1 (within Flash/arena budgets) picked `+ Retrain (CE + KD)` on 4/5 seeds and `+ Retrain (CE only)` on 1/5 seeds, achieving **90.67 ± 1.28% Test Accuracy** (**90.84 ± 1.22% Macro-F1**) on the independent 9-subject test set.
- **5-Seed LiteRT (`.tflite` INT8) Host Parity**: Across all 5 seeds (`2,947` held-out windows each, `14,184` bytes FlatBuffer), LiteRT INT8 achieved **99.49%–99.73%** Top-1 prediction agreement with PyTorch eager INT8 (`86.90%–89.62%` accuracy, `87.27%–89.84%` Macro-F1).
- The historical UCI-HAR paired accuracy change from baseline to QAT INT8 was `−2.29 ± 0.38 pp` (raw *p* = 0.0002). KD versus CE-only recovery (raw *p* = 0.5821) and QAT versus Histogram PTQ (raw *p* = 0.6045) were inconclusive. Neither comparison establishes equivalence.

### Verified 5-Seed UCI-HAR Physical Perturbation Robustness

Evaluated across all 5 seeds on raw unstandardized held-out windows (`2,947` windows) prior to frozen train-split standardization (`eval/robustness.py`):

![UCI-HAR 5-Seed Perturbation Robustness](docs/assets/robustness_uci_har.png)

| Model | Clean Macro-F1 (%) | Mean Perturbed Macro-F1 (%) | Mean Retention (%) |
|---|---:|---:|---:|
| FP32 Base | 90.71 | 79.77 | 87.95% |
| Retrained (CE + KD) | 90.62 | 79.44 | 87.66% |
| INT8 QAT (PyTorch) | 88.52 | 78.19 | 88.34% |
| LiteRT INT8 (`.tflite`) | 88.52 | 78.19 | 88.33% |

*(Dominant failure modes are DC `bias_drift` and additive `gaussian_noise`; `sample_dropout` up to 30% and `axis_scale` up to 35% retain >86.7% INT8 Macro-F1, and LiteRT INT8 matches PyTorch INT8 within 0.01% retention across all 18 perturbation levels.)*

### EuroSAT RGB five-seed results

**Validation-selected models achieved 92.74 ± 0.49% held-out accuracy** (95% CI [92.13, 93.35]) and **92.42 ± 0.55% Macro-F1** (95% CI [91.74, 93.10]). Among candidates within the Flash and arena budgets, validation Macro-F1 selected CE-only retraining for seeds 42, 123 and 456, and INT8 QAT for 789 and 999. The 4,050 test images played no role in selection.

The [EuroSAT research configuration](configs/research/gpu_sbc_eurosat_research.yaml) ran locally on an RTX 3050. All five seeds shared one split (seed 42) of 18,900 training, 2,700 validation, 1,350 calibration and 4,050 test images. The standard JPEG patches lack coordinates and coordinate reference system (CRS) metadata. The loader used `deduplicated_stratified_fallback`, kept two near-duplicate pairs together and recorded **zero cross-split group overlaps**. Geographic independence remains unverified.

#### Held-out performance after 50% channel pruning

The baseline has 391,466 parameters and 15,043,072 MACs. Every compact arm uses the same 98,970-parameter architecture with 3,982,592 MACs. Values are means ± sample SD across training seeds with 95% Student-*t* intervals.

| Configuration | Test accuracy (%) | 95% CI | Test Macro-F1 (%) | 95% CI |
|---|---:|---:|---:|---:|
| Baseline FP32 | 93.02 ± 0.49 | [92.41, 93.62] | 92.71 ± 0.53 | [92.05, 93.37] |
| Structured pruning before retraining | 16.91 ± 4.83 | [10.91, 22.90] | 9.74 ± 5.45 | [2.97, 16.51] |
| Compact From Scratch (FP32) | 90.81 ± 0.84 | [89.77, 91.86] | 90.37 ± 0.89 | [89.26, 91.48] |
| Retrain (CE only) | 92.77 ± 0.45 | [92.21, 93.33] | 92.45 ± 0.50 | [91.83, 93.07] |
| Retrain (CE + KD) | 92.23 ± 0.33 | [91.82, 92.64] | 91.91 ± 0.38 | [91.44, 92.38] |
| PTQ INT8 (MinMax) | 92.06 ± 0.64 | [91.27, 92.85] | 91.74 ± 0.67 | [90.92, 92.57] |
| PTQ INT8 (Percentile) | 92.09 ± 0.46 | [91.51, 92.67] | 91.77 ± 0.49 | [91.16, 92.39] |
| QAT INT8 | 92.56 ± 0.46 | [91.99, 93.13] | 92.24 ± 0.49 | [91.63, 92.85] |

![EuroSAT test accuracy and Macro-F1 with confidence intervals, footprint and training time](docs/assets/ablation_eurosat.png)

**Distillation reduced accuracy on all five seeds.** With `alpha=0.5`, `T=4.0` and eight recovery epochs, the paired accuracy difference (CE + KD minus CE only) was **−0.54 ± 0.25 pp** (*p* = 0.0080). Relative to Compact From Scratch, pruning with CE-only retraining gained **+1.96 pp** (*p* = 0.0089) and QAT INT8 gained **+1.74 pp** (*p* = 0.0192). These historical probabilities are unadjusted. Training budgets differed across those arms. The QAT–baseline comparison was inconclusive.

<details>
<summary>All seven paired accuracy comparisons</summary>

Differences are candidate minus reference in percentage points (pp). The paired *t* tests are two-sided and unadjusted. No Wilcoxon signed-rank test reached *p* < 0.05. These comparisons describe variation across five training seeds on one split.

| Candidate − reference | Mean ± SD (pp) | 95% paired CI (pp) | Paired *t* p | Wilcoxon p |
|---|---:|---:|---:|---:|
| CE + KD − CE only | −0.54 ± 0.25 | [−0.84, −0.23] | 0.0080 | 0.0625 |
| CE + KD − Compact From Scratch | +1.42 ± 0.80 | [+0.42, +2.42] | 0.0170 | 0.0625 |
| CE only − Compact From Scratch | +1.96 ± 0.92 | [+0.81, +3.10] | 0.0089 | 0.0625 |
| QAT INT8 − Percentile PTQ | +0.47 ± 0.24 | [+0.17, +0.77] | 0.0120 | 0.0625 |
| Percentile PTQ − MinMax PTQ | +0.03 ± 0.23 | [−0.26, +0.32] | 0.7899 | 1.0000 |
| QAT INT8 − Baseline FP32 | −0.46 ± 0.52 | [−1.10, +0.18] | 0.1170 | 0.0625 |
| QAT INT8 − Compact From Scratch | +1.74 ± 1.03 | [+0.47, +3.02] | 0.0192 | 0.0625 |

</details>

#### EuroSAT radiometric robustness

The five-seed robustness study used the first 1,000 held-out images for both clean and perturbed scores. Each of six perturbations had three severity levels. Retention measures how much of each model’s clean Macro-F1 it retained, averaged across seeds and the 18 perturbed conditions.

| Model | Clean Macro-F1 (%) | Mean perturbed Macro-F1 (%) | Mean retention (%) |
|---|---:|---:|---:|
| FP32 Base | 93.17 ± 0.49 | 47.99 | 51.50 |
| Retrained (CE + KD) | 92.26 ± 0.27 | 48.75 | 52.84 |
| INT8 QAT (PyTorch) | 92.55 ± 0.61 | 48.64 | 52.56 |
| ONNX FP16 (ORT) | 92.30 ± 0.30 | 48.78 | 52.84 |
| ONNX INT8 QDQ (ORT) | 92.57 ± 0.56 | 48.65 | 52.56 |

![EuroSAT Macro-F1 across six radiometric perturbations and three severities per family](docs/assets/robustness_eurosat.png)

**PyTorch INT8 QAT and ONNX INT8 QDQ tracked closely** in aggregate. Both retained 52.56% of clean Macro-F1 to two decimals. The largest gap in mean Macro-F1 was 0.1036 pp at 1% hot pixels. Individual predictions can still differ. Radiometric noise at σ = 0.10 caused the largest drop, leaving both INT8 models at 6.17% Macro-F1.

The [benchmark protocol](docs/BENCHMARK_PROTOCOL.md#eurosat-validation-results) lists historical selections and training costs. The [seed-42 validation replay](docs/INTEGRITY_GATES.md) found one FP16 disagreement in 2,700 images and a maximum absolute error of 0.09256. The research cap is now 0.10.

### Physical hardware validation

The [ESP32-C3 SuperMini campaign](docs/C3_USB_QUALIFICATION.md#verified-campaign) passed strict replay for one synthetic INT8 model. All 40 validation predictions matched host LiteRT. The application used 236,864 bytes of Flash and 100,314 bytes of SRAM under the campaign contract. P95 inference was **5.048 ms** over 100 timed invocations. The stationary recording verifies streaming and replay agreement. It cannot establish recognition accuracy. See the [deployment checklists](docs/DEPLOYMENT_GUIDE.md) for outstanding targets.

## v0.8.0 Host Verification Reference (Seed 42)

**Migrating from earlier releases (`< v0.8.0`)**: Start a fresh run with all stages enabled; older checkpoints lack stage provenance metadata even though checkpoint geometry remains `schema_version: "1.0"`.

- **ESP32.** The INT8 graph applies explicit zero padding before VALID convolutions to preserve PyTorch sample alignment. `benchmark_report.json` includes `litert_verification` with accuracy, macro-F1, paired logit errors and prediction changes when LiteRT is installed.
- **Vision.** `model_int8_qdq.onnx` follows eager activation boundaries through clipping and pooling. With `export_tensorrt_qdq: true`, Stage 4 also checks a signed symmetric `model_int8_trt_qdq.onnx` candidate in ORT. Validate engine construction and accuracy on the intended TensorRT target before deployment.
- **Quantization.** FBGEMM, x86, and oneDNN use the reduced weight range `[-64, 63]` (seven effective bits in INT8 storage) to avoid saturation in pairwise products; QNNPACK uses `[-127, 127]`.

| Test split | Runtime | Accuracy | Macro-F1 | Agreement |
| --- | --- | ---: | ---: | ---: |
| UCI-HAR (2,047 windows) | QNNPACK | 89.06% | 89.81% | Reference |
| UCI-HAR (2,047 windows) | LiteRT 2.4.1 | 88.96% | 89.72% | 99.80% |
| EuroSAT (4,050 images) | FBGEMM | 94.02% | 93.80% | Reference |
| EuroSAT (4,050 images) | ORT 1.32.0 affine QDQ | 93.93% | 93.70% | 99.90% |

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

See the [RC1 integration notes](docs/RC1_INTEGRATION.md) for verified builds, resource definitions, platform locks and remaining hardware checks.

Run `python -m eval.pareto_sweep --config configs/imu_esp32.yaml` or use `configs/gpu_sbc.yaml` to search structured pruning ratios. Each candidate gets a separate directory, a validation score and an assessment against the target limits. The sweep ranks eligible models by non-dominated sorting and saves the selected artifact path, SHA-256, full fronts and reasons for rejection. The test set is excluded from selection.

- [Configure limits, objectives and measured hardware results](docs/hardware_optimization.md)
- [Review the UCI-HAR and EuroSAT optimization results and plots](docs/optimization_results.md)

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
| `configs/research/gpu_sbc_eurosat_research.yaml` | Edge GPU SBC (5-seed research) | `EdgeVisionNet` / ORT (EuroSAT deduplicated split) | [Historical (5 seeds)](#eurosat-rgb-five-seed-results) |

<details>
<summary>Historical benchmarks through v0.7.0 (earlier export and calibration settings)</summary>

## Real-World Benchmark (UCI-HAR, Subject-Wise Split)

> Historical standard-profile evidence. The former subject-wise split differed from the research holdout. Do not compare these results as if they shared the current test partition.

Measured end-to-end compression on the public **UCI HAR Dataset** (`10,299` windows across `30` subjects, `6` body accel/gyro channels, `T = 128` @ `50 Hz`, `6` activity classes: `walking`, `walking_upstairs`, `walking_downstairs`, `sitting`, `standing`, `laying`) using `configs/imu_esp32_uci_har.yaml` (`seed = 42`):

- **Strict Subject-Wise Isolation**: `19` subjects (`6,445` windows) for training, `3` subjects (`1,088` windows) for validation, `2` subjects (`719` windows) for PTQ calibration, and `6` unseen subjects (`2,047` windows) for test evaluation, with per-channel z-score statistics fit strictly on the training split.
- **Reproducibility**:

```bash
.venv/bin/python scripts/download_uci_har.py
.venv/bin/python run_pipeline.py --config configs/imu_esp32_uci_har.yaml
```

| Stage          | Channels     |   Params |    MACs | Disk/Flash (KB)             | Peak SRAM (KB) | Test Acc (%) | Macro-F1 (%) |
|----------------|--------------|----------|---------|-----------------------------|----------------|--------------|--------------|
| FP32 Base      | [32, 64, 96] |   30,982 | 709,184 | 131.84 (base_fp32.pth)      |          16.00 |        90.82 |        91.54 |
| Pruned         | [16, 32, 48] |    8,326 | 198,944 | 40.85 (pruned_model.pth)    |           8.00 |        25.11 |        12.78 |
| Retrained      | [16, 32, 48] |    8,326 | 198,944 | 42.68 (retrained_model.pth) |           8.00 |        90.08 |        90.65 |
| INT8 Quantized | [16, 32, 48] |    8,326 | 198,944 | 10.74 (model_int8.tflite)   |           2.00 |        89.64 |        90.26 |

- **LiteRT (`ai-edge-litert`) INT8 Parity**: Direct execution of the exported `model_int8.tflite` (`10.74 KB` / `11,000` bytes, `model_data.{h,cc}`) over all `2,047` unseen-subject test windows achieves **89.15% Test Accuracy** and **89.75% Macro-F1**, with **93.50% top-1 prediction agreement** against PyTorch eager INT8 (`quantized_qat.pth`).
- Physical channel pruning from `[32, 64, 96]` to `[16, 32, 48]` cut parameters by **73.1%** and MACs by **71.9%**. The INT8 FlatBuffer occupied **10.74 KiB** and the adjacent-buffer estimate was **2.00 KiB**. Complete firmware Flash and runtime arena usage require separate measurements.

### Ablation Study Table (UCI-HAR, Subject-Wise Split)

Controlled 3-seed (`42, 123, 999`) ablation sharing identical Stage 0 baseline and Stage 1 50%-pruned checkpoints (`[16, 32, 48]`, `mean ± std` across seeds):

The original three-seed command predates registration. For new runs use the [prospective protocol](docs/BENCHMARK_PROTOCOL.md#register-before-execution).

| Configuration | Params | MACs | Flash (KB) | Peak SRAM (KB) | Accuracy (%) | Macro-F1 (%) | Δ Accuracy vs. Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline FP32 | 30,982 | 709,184 | 131.84 | 16.00 | 91.21 ± 0.42 | 91.91 ± 0.39 | 0.00% |
| + Structured Pruning | 8,326 | 198,944 | 40.87 ± 0.03 | 8.00 | 33.58 ± 6.92 | 21.13 ± 6.65 | -57.63 ± 6.52% |
| + Retrain (CE only, KD disabled) | 8,326 | 198,944 | 42.68 | 8.00 | 89.77 ± 0.61 | 90.46 ± 0.54 | -1.43 ± 0.20% |
| + Retrain (CE + KD) | 8,326 | 198,944 | 42.68 | 8.00 | 89.61 ± 0.36 | 90.30 ± 0.25 | -1.60 ± 0.51% |
| + PTQ INT8 (MinMax) | 8,326 | 198,944 | 10.74 | 2.00 | 87.72 ± 1.19 | 88.38 ± 1.16 | -3.48 ± 0.86% |
| + PTQ INT8 (Histogram) | 8,326 | 198,944 | 10.74 | 2.00 | 87.93 ± 1.25 | 88.57 ± 1.21 | -3.27 ± 0.88% |
| + QAT INT8 | 8,326 | 198,944 | 10.74 | 2.00 | 89.12 ± 1.36 | 89.81 ± 1.25 | -2.08 ± 1.10% |

- **3-Seed LiteRT (`.tflite` INT8) Verification (`2,047` test samples, `[1, 1, 128, 6]` `int8`)**: Seed `42` (`90.62%` Acc, `91.19%` Macro-F1, `93.75%` PyTorch INT8 agreement), Seed `123` (`87.25%` Acc, `88.01%` Macro-F1, `93.84%` agreement), Seed `999` (`89.50%` Acc, `90.13%` Macro-F1, `93.50%` agreement).
- **Ablation Takeaways**: Retraining recovers `+56.19` pp (CE-only) / `+56.03` pp (CE+KD, cutting cross-seed σ from `0.61` to `0.36`) after 50% channel pruning, Histogram PTQ outperforms MinMax by `+0.21` pp without QAT, and INT8 QAT recovers `+1.19` pp over Histogram PTQ back to `89.12 ± 1.36%` (`-2.08%` vs. FP32 baseline).

## Synthetic Compression Stress-Test (Pareto Frontier)

![Pareto Frontier](docs/assets/pareto_frontier.png)

Automated **synthetic** 6-axis IMU (`5` classes with injected transient MEMS spikes) sweep across structured pruning ratios `0.50 -> 0.85` (`round_to=2`, `min_channels=4` floor guard) on `configs/imu_esp32.yaml`, reusing `base_fp32.pth` and executing Stages 1 → 2 (KD) → 3 (PTQ + INT8 QAT) → 4 (Export):

| Prune Ratio    | Channels     |   Params |    MACs | Flash (KB)      | Peak SRAM (KB)   |   Pruned Acc (%) | Retrained FP32 (%)   | INT8 QAT (%)   |
|----------------|--------------|----------|---------|-----------------|------------------|------------------|----------------------|----------------|
| 0% (FP32 Base) | [32, 64, 96] |   30,885 | 709,088 | 131.46 (.pth)   | 16.00 (FP32)     |            99.50 | —                    | —              |
| 50%            | [16, 32, 48] |    8,277 | 198,896 | 10.66 (.tflite) | 2.00 (INT8)      |            39.83 | 99.67                | 99.83          |
| 70%            | [8, 18, 28]  |    2,821 |  68,876 | 5.24 (.tflite)  | 1.25 (INT8)      |            39.67 | 99.17                | 99.33          |
| 80%            | [6, 12, 18]  |    1,427 |  38,106 | 3.85 (.tflite)  | 1.12 (INT8)      |            32.33 | 99.00                | 99.17          |
| 85%            | [4, 8, 14]   |      791 |  21,318 | 3.21 (.tflite)  | 1.00 (INT8)      |            40.00 | 98.67                | 99.17          |

**Key Takeaways:**
- **Resilience past 85% channel pruning**: Knowledge Distillation recovery plus STE INT8 QAT sustains **99.17% test accuracy** down to `[4, 8, 14]` (`791` params, `-97.4%`), cutting compute **33.3×** (`709,088 -> 21,318` MACs) with only `-0.33%` accuracy delta from the FP32 baseline (`99.50%`).
- **ESP32 MCU headroom**: The 85%-pruned INT8 `.tflite` model occupies **3.21 KB** of Flash (`1.25%` of the 256 KB budget) and **1.00 KB** of peak activation SRAM (`1.56%` of the 64 KB TFLM arena cap).

## Edge GPU / SBC Benchmark (`gpu_sbc_v1`)

End-to-end 2D `(3, 32, 32)` RGB classification (10 synthetic classes with hot-pixel outlier spikes) using `configs/gpu_sbc.yaml` (`target_ratio=0.50`, `round_to=4`, `min_channels=8`, `fbgemm` + `percentile` observer, static `(1, 3, 32, 32)` ONNX exports):

| Stage               | Channels      |   Params | Disk Size (KB / MB)                        |      MACs |   Peak Mem (KB) |   Test Acc (%) | Latency (ms)            |
|---------------------|---------------|----------|--------------------------------------------|-----------|-----------------|----------------|-------------------------|
| FP32 Base           | [32, 64, 128] |   94,762 | 380.59 KB / 0.372 MB (base_fp32.pth)       | 2,581,760 |              48 |          99.33 | 0.535 (pytorch_cpu)     |
| Pruned              | [16, 32, 64]  |   24,346 | 103.54 KB / 0.101 MB (pruned_model.pth)    |   701,056 |              28 |          29.33 | 0.500 (pytorch_cpu)     |
| Retrained           | [16, 32, 64]  |   24,346 | 104.93 KB / 0.102 MB (retrained_model.pth) |   701,056 |              28 |          99.5  | 0.565 (pytorch_cpu)     |
| INT8 Quantized      | [16, 32, 64]  |   24,346 | 130.46 KB / 0.127 MB (quantized_qat.pth)   |   701,056 |               7 |          99    | 0.491 (pytorch_cpu)     |
| ONNX FP32 (ORT)     | [16, 32, 64]  |   24,346 | 97.23 KB / 0.095 MB (model_fp32.onnx)      |   701,056 |              28 |          99.5  | 0.049 (onnxruntime_cpu) |
| ONNX FP16 (ORT)     | [16, 32, 64]  |   24,346 | 49.88 KB / 0.049 MB (model_fp16.onnx)      |   701,056 |              14 |          99.5  | 0.075 (onnxruntime_cpu) |
| ONNX INT8 QDQ (ORT) | [16, 32, 64]  |   24,346 | 100.91 KB / 0.099 MB (model_int8_qdq.onnx) |   701,056 |               7 |          99.5  | 0.107 (onnxruntime_cpu) |

**Key Takeaways:**
- **Physical 2D compression with zero accuracy loss**: DepGraph structured pruning + Knowledge Distillation shrinks `EdgeVisionNet` from `94,762` to `24,346` params (`-74.3%`) and `2,581,760` to `701,056` MACs (`-72.8%`) while holding `99.50%` test accuracy across FP32, FP16, and INT8 QDQ ONNX graphs (`+0.17%` vs. `99.33%` base).
- **Outlier-resilient calibration & compact ORT runtime**: Percentile activation calibration avoids a `5.72×` scale inflation from hot-pixel outliers (`minmax` `S=0.1094` vs. `percentile` `S=0.0191`), `model_fp16.onnx` compresses disk size to `49.88 KB` (`0.049 MB`), and `ONNX INT8 QDQ` lowers peak activation memory to `7.00 KB` with zero folded `BatchNormalization` nodes (`ort_max_abs_diff = 0.0`).

## Real-World Vision Benchmark (EuroSAT RGB, 64×64 Stratified Split)

> Historical standard-profile evidence. The original stratifier lacked the current duplicate isolation checks. Neither the old nor the current JPEG split establishes geographic independence.

Measured end-to-end 2D compression on the public **EuroSAT RGB** Sentinel-2 satellite dataset (`27,000` `(3, 64, 64)` images across `10` land-use classes, packed from Zenodo `EuroSAT_RGB.zip` with verified `MD5` / `SHA-256` checksums) using `configs/gpu_sbc_eurosat.yaml` (`seed = 42`, `target_ratio = 0.50`, `round_to = 4`, `min_channels = 8`, `fbgemm` + `percentile` observer, static `(1, 3, 64, 64)` ONNX exports):

- **Historical stratified split**: `18,900` images for training, `2,700` for validation, `1,350` for PTQ calibration, and `4,050` unseen images for test evaluation, with per-channel RGB standardization fit strictly on the training split.
- **Reproducibility**:

```bash
.venv/bin/python scripts/download_eurosat.py
.venv/bin/python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml
```

| Stage               | Channels           |   Params | Disk Size (KB / MB)                        |       MACs |   Peak Mem (KB) |   Test Acc (%) |   Macro-F1 (%) | Latency (ms)            |
|---------------------|--------------------|----------|--------------------------------------------|------------|-----------------|----------------|----------------|-------------------------|
| FP32 Base           | [32, 64, 128, 256] |  391,466 | 1542.96 KB / 1.507 MB (base_fp32.pth)      | 15,043,072 |             192 |          94.12 |          93.89 | 1.290 (pytorch_cpu)     |
| Pruned              | [16, 32, 64, 128]  |   98,970 | 397.80 KB / 0.389 MB (pruned_model.pth)    |  3,982,592 |             112 |          18.79 |          10.08 | 0.804 (pytorch_cpu)     |
| Retrained           | [16, 32, 64, 128]  |   98,970 | 399.02 KB / 0.390 MB (retrained_model.pth) |  3,982,592 |             112 |          93.26 |          93.04 | 0.812 (pytorch_cpu)     |
| INT8 Quantized      | [16, 32, 64, 128]  |   98,970 | 496.41 KB / 0.485 MB (quantized_qat.pth)   |  3,982,592 |              28 |          92.69 |          92.47 | 0.688 (pytorch_cpu)     |
| ONNX FP32 (ORT)     | [16, 32, 64, 128]  |   98,970 | 388.92 KB / 0.380 MB (model_fp32.onnx)     |  3,982,592 |             112 |          93.26 |          93.04 | 0.090 (onnxruntime_cpu) |
| ONNX FP16 (ORT)     | [16, 32, 64, 128]  |   98,970 | 196.07 KB / 0.192 MB (model_fp16.onnx)     |  3,982,592 |              56 |          93.23 |          93.02 | 0.158 (onnxruntime_cpu) |
| ONNX INT8 QDQ (ORT) | [16, 32, 64, 128]  |   98,970 | 393.47 KB / 0.384 MB (model_int8_qdq.onnx) |  3,982,592 |              28 |          93.53 |          93.29 | 0.288 (onnxruntime_cpu) |

**Key Takeaways:**
- **Real-world 2D compression with `< 0.6%` accuracy loss**: DepGraph 50% channel pruning (`[32, 64, 128, 256] -> [16, 32, 64, 128]`) + KD recovery + INT8 QAT reduces parameters by **74.7%** (`391,466 -> 98,970`), MACs by **73.5%** (`15,043,072 -> 3,982,592`), and peak activation memory by **85.4%** (`192.00 KB -> 28.00 KB`) while reaching **93.53% Test Accuracy** (**93.29% Macro-F1**) on `ONNX INT8 QDQ (ORT)` across `4,050` unseen stratified test images (`-0.59%` vs. `94.12%` FP32 Base).
- **Percentile calibration & ONNX Runtime parity**: Percentile PTQ outperforms MinMax PTQ before QAT (**92.30%** vs. **91.53%**, avoiding a `1.19×` input scale inflation from outlier bright pixels: `minmax` `S=0.0313` vs. `percentile` `S=0.0263`). All static `(1, 3, 64, 64)` ONNX exports pass `onnx.checker` with zero `BatchNormalization` nodes (`ort_max_abs_diff = 0.0` INT8 QDQ, `2.86e-6` FP32, `6.33e-3` FP16), with `model_fp16.onnx` cutting artifact disk size by **87.3%** (`196.07 KB` vs. `1542.96 KB` `base_fp32.pth`).

</details>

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

For AI coding agents and automated CLI workflows, see [AGENTS.md](AGENTS.md) for repository invariants, artifact paths, and verification commands.

## Inspect an external TFLite model

Bring your own model (BYOM) for [standalone TFLite inspection](docs/TFLITE_INSPECTION.md). Run from the repository root with the dependencies above.

```bash
python -m deployment.inspect_tflite external.tflite --output inspection.json
```

The versioned JSON describes graph connectivity, tensor shapes and types, quantization, operator versions, file size and SHA-256. The initial profile covers static INT8 graphs with one input and one output. Inspection never executes the model or establishes hardware feasibility.

For an [ESP32 or ESP32-C3 preflight](docs/TFLITE_PREFLIGHT.md), select a target to check the pinned runtime signatures, firmware resolver and estimated resource budgets.

```bash
python -m deployment.preflight_tflite external.tflite --target esp32c3 -o preflight.json
```

An incomplete budget returns `unverified` (exit 4). Even a complete estimate requires a separate build and physical qualification.

To [generate a standalone ESP32-C3 diagnostic project](docs/TFLITE_FIRMWARE.md), supply representative inputs already quantized to the external model's INT8 grid. Generation uses the pinned Linux LiteRT runtime.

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

The [ESP-IDF validation guide](examples/esp32_imu/README.md) covers pinned ESP32 and ESP32-C3 builds, configurable arena sizing, FreeRTOS streaming, labeled MPU-6050 replay, serial benchmarks and optional power traces.

## Portable deployment packages

After running the pipeline, package the corresponding Stage 4 export with the same configuration. Use a fresh output directory and pass the same `--experiment-name` if overridden. Each bundle contains models, class labels, preprocessing metadata, normalized validation inputs, a SHA-256 manifest and standalone inference scripts.

```bash
python -m deployment.package --config configs/imu_esp32.yaml --output artifacts/esp
python -m deployment.package --config configs/gpu_sbc.yaml --output artifacts/gpu
python artifacts/esp/inference.py
python artifacts/gpu/inference.py --mode fp16
```

See the [deployment guide](deployment/README.md) for input formats, on-device TensorRT engine construction, precision fallback detection and numerical acceptance criteria.

## Measurement Methodology

- **Analytical Compute & Peak Activation SRAM (`models/profiler.py`)**: Parameter counts, exact Multiply-Accumulate operations (`MACs`), and peak activation memory are evaluated deterministically via forward hooks on a structural FP32 instance built from the saved `arch_config` (since converted `torch.ao.nn.quantized` modules pack weights out of standard `nn.Parameters`). Peak SRAM follows a conservative ping-pong adjacent-buffer model: $\max_l (\text{numel}(x_l) + \text{numel}(y_l)) \times \text{dtype\\_bytes}$, isolating tensor arena scaling without TFLM allocator fragmentation or runtime descriptor overhead.
- **Artifact Disk / Flash Footprint**: Stage 0–2 entries measure serialized `.pth` checkpoints; ESP32 Stage 4 measures the exported INT8 `model_int8.tflite` FlatBuffer (`TFL3`) and its aligned C byte-array length; GPU/SBC Stage 4 reports both `.pth` checkpoints and static `(1, 3, H, W)` (`(1, 3, 32, 32)` or `(1, 3, 64, 64)`) `model_fp32.onnx`, `model_fp16.onnx`, and `model_int8_qdq.onnx` file sizes in KB/MB.
- **Latency Benchmarking**: Reported latencies measure single-sample (`batch_size=1`) host CPU execution in PyTorch (`eval.benchmark`) or ONNX Runtime `CPUExecutionProvider` after warmup. They provide reproducible relative speedups on this host rather than physical ESP32 microcontroller cycles or Jetson TensorRT GPU inference timings.

## Limitations

- **EuroSAT spatial coverage**. Duplicate grouping keeps visually similar pairs in one split. Nearby patches may still share landscape features. Evaluating transfer to unseen regions requires spatial metadata and a geographic holdout.
- **Hardware scope.** The synthetic ESP32-C3 measurement does not qualify UCI-HAR firmware, Xtensa ESP32 or Jetson. Energy was not measured. Follow-up `21a6848` [ESP32 QEMU MAC16 A/B](docs/ROBUSTNESS_ACCEPTANCE.md#simulated-and-host-reproduction-campaigns-from-21a6848) and [ARM64 ORT 1.32.0 CPU replay](docs/MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) runs are **simulated** (never physical), and the RTX 3050 seed-42 check remains host-only with strict INT8 and floating-output qualification pending. Both registered OSF paired-v2 studies remain **BLOCKED**.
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

This project is released under the MIT License — see [LICENSE](LICENSE) for full details.

### Dependency & License Compatibility

- **Locked Python CPU environment (`locks/x86_64-unknown-linux-gnu.txt`, 39 packages)**: All direct and transitive packages use MIT-compatible permissive licenses (`MIT`, `MIT-CMU`, `0BSD`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `PSF-2.0`, `Matplotlib`, `Zlib`, `ISC`, `BSL-1.0`, `CC0-1.0`), plus `tqdm==4.70.2` dual-licensed `MPL-2.0 AND MIT` (permissive when used unmodified). Zero GPL, LGPL, AGPL, or proprietary packages are included.
- **Embedded firmware & optional GPU tooling**: `ESP-IDF` v5.3.2, `espressif/esp-tflite-micro` 1.4.4, and `espressif/esp-nn` 1.6.0 are Apache-2.0. Optional `nvidia-modelopt` (`locks/modelopt/`) is Apache-2.0; user-installed NVIDIA CUDA and TensorRT runtimes are governed by NVIDIA EULAs and are not redistributed by this repository.
- **Datasets**: UCI-HAR and EuroSAT RGB are not bundled and are downloaded separately by the user under their respective upstream terms.
