# Experimental Benchmark Protocol

This document defines the standardized experimental protocol for `edge-compress-pipeline`, separating fast continuous-integration smoke checks from full 5-seed scientific benchmarks.

---

## 1. Configuration Tiers: CI Smoke vs. Full Research

| Tier | Config File | Dataset | Seeds | Purpose | Expected CPU Wall Time |
|---|---|---|---|---|---|
| **CI Smoke (MCU)** | `configs/ci/imu_esp32_ci.yaml` | Synthetic 6-axis IMU (240 train / 60 test) | 1 (`42`) | Verify Stages 0–4, LiteRT INT8, C++17 export, benchmark | ~10 s |
| **CI Smoke (GPU/SBC)** | `configs/ci/gpu_sbc_ci.yaml` | Synthetic 32x32 RGB (240 train / 60 test) | 1 (`42`) | Verify Stages 0–4, FP32/FP16/QDQ ONNX, ORT parity | ~10 s |
| **Standard Single-Run** | `configs/imu_esp32.yaml`, `configs/gpu_sbc.yaml` | Synthetic IMU / Vision | 1 (`42`) | Local development & Pareto stress tests | ~15–25 s |
| **Standard Real-Data** | `configs/imu_esp32_uci_har.yaml`, `configs/gpu_sbc_eurosat.yaml` | UCI-HAR / EuroSAT RGB | 1 (`42`) | Fast single-seed real-data pipeline verification | ~1–4 min |
| **Research (UCI-HAR)** | `configs/research/imu_esp32_uci_har_research.yaml` | Real UCI-HAR (30 subjects, 10,299 windows) | **5** (`42, 123, 456, 789, 999`) | Full 8-arm ablation, paired stats, robustness | ~6–8 min |
| **Research (EuroSAT)** | `configs/research/gpu_sbc_eurosat_research.yaml` | Real EuroSAT RGB (27,000 64x64 patches) | **5** (`42, 123, 456, 789, 999`) | Full 8-arm ablation, paired stats, robustness | ~30–40 min |

---

## 2. Data Splitting & Leakage-Prevention Protocol

### 2.1 UCI-HAR (`imu_esp32_uci_har_research.yaml`)
- **Dataset Source**: Official UCI Human Activity Recognition Using Smartphones dataset (6-axis body acceleration + gyroscope at 50 Hz, window length $T = 128$, 6 classes), downloaded and SHA-256 verified via `scripts/download_uci_har.py`.
- **Split Policy**: `dataset.split_policy: official_subject_holdout`.
  - **Held-out Test (`test`)**: Strictly locked to the 9 official UCI-HAR test subjects (`[2, 4, 9, 10, 12, 13, 18, 20, 24]`, 2,947 windows). Never used for training, early stopping, calibration, or model selection.
  - **Train / Val / Calibration**: The 21 official training subjects (7,352 windows) are partitioned into strictly disjoint subject groups (`split_seed: 42`).
- **Automated Runtime Integrity Gate**: `verify_imu_split_integrity()` asserts:
  1. Zero subject ID overlap between any pair of splits.
  2. Zero cross-split exact window SHA-256 duplicates.
  3. All 6 activity classes represented in train/val/test.
- **Standardization**: Per-channel mean and standard deviation are computed strictly on `train` and applied read-only to `val`, `calibration`, and `test`.

### 2.2 EuroSAT RGB (`gpu_sbc_eurosat_research.yaml`)
- **Dataset Source**: Official EuroSAT RGB Sentinel-2 64x64 dataset (27,000 patches, 10 land-use classes), downloaded and MD5/SHA-256 verified via `scripts/download_eurosat.py`.
- **Split Policy**: `dataset.split_policy: geographic_or_deduplicated` (`deduplicate: true`, `near_duplicate_hamming: 2`, `geo_grid_deg: 0.05`, `split_seed: 42`).
  - **Duplicate Grouping**: Exact SHA-256 hashes and 64-bit perceptual `dHash` connected components ($d_H \le 2$) are computed before splitting so exact and near-duplicate patches can never span across splits.
  - **Geographic Metadata Rule**: When spatial metadata (`tile_id`, `geo_group`, `region_id`, `utm_zone`, or `lat`/`lon`) is present in the `.npz` or via `data.geo_metadata_path`, spatial groups are enforced across splits (`geographic_strict` fails fast if absent). Because the public Zenodo `EuroSAT_RGB.zip` JPEG archive strips GeoTIFF coordinates, the loader transparently logs `geo_metadata_available: false` and `geo_split_status: "deduplicated_stratified_fallback"` in `split_audit` rather than claiming geographic separation.
- **Standardization**: Pixel values scaled to $[0, 1]$ and standardized channel-wise using strictly `train`-only statistics.

---

## 3. Controlled 8-Arm Ablation Protocol (`eval/run_ablation.py`)

For each of the 5 training seeds (`[42, 123, 456, 789, 999]`), data splits remain identical while model initialization, DataLoader shuffling, and dropout RNG states vary by seed. Every seed executes 8 controlled configurations sharing the exact same Stage 0 baseline and Stage 1 pruned geometry:

1. **`Baseline FP32`**: Unpruned `IMUNet` / `EdgeVisionNet` trained from scratch (Stage 0).
2. **`+ Structured Pruning (50%)`**: Physical L1 `DepGraph` channel removal from `Baseline FP32` before recovery (Stage 1).
3. **`Compact From Scratch (FP32)`**: Randomly initialized network matching the exact pruned `arch_config`, trained from scratch with the full Stage 0 budget.
4. **`+ Retrain (CE only)`**: Stage 2 recovery from the Stage 1 pruned checkpoint with Cross-Entropy only (`distillation.enabled: false`).
5. **`+ Retrain (CE + KD)`**: Stage 2 recovery from the **same** Stage 1 pruned checkpoint with Knowledge Distillation (`alpha=0.5, T=4.0`) from the seed's frozen `Baseline FP32` teacher.
6. **`+ PTQ INT8 (MinMax)`**: Post-Training Quantization on the `+ Retrain (CE + KD)` model using `MinMaxObserver` calibrated strictly on `calibration`.
7. **`+ PTQ INT8 (Histogram/Percentile)`**: Post-Training Quantization on the `+ Retrain (CE + KD)` model using outlier-robust `HistogramObserver` (`esp32`) or `Percentile` (`gpu_sbc`).
8. **`+ QAT INT8`**: Full Quantization-Aware Training on `+ Retrain (CE + KD)`, followed by Stage 4 edge export and runtime parity verification (`ai-edge-litert` on `esp32`; `onnxruntime` FP32/FP16/INT8-QDQ on `gpu_sbc`).

### Validation-Only Model Selection Rule
- Within every training stage (`0`, `2`, `3`, and `Compact From Scratch`), the checkpoint saved for downstream use is selected strictly by maximum **validation accuracy** (`val_loader`).
- For each seed, `select_best_candidate_on_validation()` excludes unverified and infeasible deployments before comparing validation Macro-F1, validation accuracy and smaller model files. The original study ranked six compressed arms, including eager controls. Its winners remain historical pending [revalidation](INTEGRITY_GATES.md).

### EuroSAT validation results

The [five-seed study](HISTORICAL_RESULTS.md#eurosat-rgb-five-seed-results) used a fixed split with 18,900 train, 2,700 validation, 1,350 calibration and 4,050 test images. The audit found zero exact duplicates and two near-duplicate pairs. Both pairs stayed intact, with zero groups shared across splits. All five historical selections passed the original file and activation checks. Physical resource compliance remains unverified.

| Training seed | Validation winner | Val Macro-F1 (%) | Test accuracy (%) | Test Macro-F1 (%) | KD − CE accuracy (pp) |
|---|---|---:|---:|---:|---:|
| 42 | CE only | 90.8845 | 92.3704 | 91.9778 | −0.6173 |
| 123 | CE only | 92.3708 | 93.5309 | 93.2803 | −0.8642 |
| 456 | CE only | 91.4020 | 92.6667 | 92.3682 | −0.3457 |
| 789 | QAT INT8 | 90.7135 | 92.8395 | 92.5445 | −0.2469 |
| 999 | QAT INT8 | 91.5210 | 92.2963 | 91.9242 | −0.6173 |

The last column compares the two recovery arms for every seed, independently of selection. The winners averaged **92.74 ± 0.49% accuracy** (95% CI [92.13, 93.35]) and **92.42 ± 0.55% Macro-F1** (95% CI [91.74, 93.10]) on the held-out test split.

#### Training cost and validation scores

The RTX 3050 run used 10 baseline epochs, eight recovery epochs and four QAT epochs. Compact From Scratch had the same channel widths as the pruned model and the baseline’s 10-epoch budget. The CE-only and QAT advantages over scratch therefore compare different amounts of training. Times below are cumulative means from this run. Training GFLOPs are estimates.

| Configuration | Mean val Macro-F1 (%) | Cumulative epochs | Time (s) | Training GFLOPs |
|---|---:|---:|---:|---:|
| Baseline FP32 | 91.79 | 10 | 20.7 | 17,058.84 |
| Structured pruning | 9.61 | 10 | 21.7 | 17,058.84 |
| Compact From Scratch | 89.84 | 10 | 12.6 | 4,516.26 |
| Retrain (CE only) | 91.30 | 18 | 32.5 | 20,671.85 |
| Retrain (CE + KD) | 90.95 | 18 | 36.3 | 25,220.88 |
| PTQ INT8 (MinMax) | 90.46 | 18 | 39.6 | 25,220.88 |
| PTQ INT8 (Percentile) | 90.45 | 18 | 40.3 | 25,220.88 |
| QAT INT8 | 91.27 | 22 | 76.9 | 27,027.38 |

The [ablation plot](assets/ablation_eurosat.png) shows held-out metrics and footprint. The profile requested `fbgemm`. All five `06_qat_int8/quant_metrics.json` files record `onednn` as the resolved backend. See the [deployment guide](DEPLOYMENT_GUIDE.md#eurosat-fp16-parity) for the FP16 tolerance used in this profile.

---

## 4. Statistical Reporting Rules (`eval/statistics.py`)

- Report `mean ± std` ($\text{ddof}=1$) and two-sided **95% Student-$t$ confidence intervals** across all $n \ge 5$ seeds for both Accuracy (%) and Macro-F1 (%), plus pooled held-out confusion matrices and cumulative training cost (wall-clock seconds, epochs, estimated training GFLOPs).
- The eight-arm study uses the following seven planned contrasts.
  1. `+ Retrain (CE + KD)` vs. `+ Retrain (CE only)`
  2. `+ Retrain (CE + KD)` vs. `Compact From Scratch (FP32)`
  3. `+ Retrain (CE only)` vs. `Compact From Scratch (FP32)`
  4. `+ PTQ INT8 (Hist/Perc)` vs. `+ PTQ INT8 (MinMax)`
  5. `+ QAT INT8` vs. `+ PTQ INT8 (Hist/Perc)`
  6. `+ QAT INT8` vs. `Compact From Scratch (FP32)`
  7. `+ QAT INT8` vs. `Baseline FP32`

### Prospective analysis and evidence

Use a fresh output directory for each study. Before training, archive the configuration, seed panel and rationale for any practical margins. Run `eval.run_ablation` with `--plan-only` first. The runner fingerprints the loaded splits and writes `analysis_plan.json` before training or scoring. Register the printed SHA-256 and plan externally with the study rationale. Repeat the command with `--resume --expected-plan-sha256 <digest>` in place of `--plan-only`. The digest binds effective seeds and order, arms, model, stage settings, deployment and ranking, observer implementations, split and preprocessing identities, backend, source and dependency fingerprints, endpoints, margins, alpha and bootstrap design. Changes require a fresh directory. A local file cannot prove registration time.

Accuracy contrasts 1 and 5 above form the primary family. Other accuracy endpoints and all Macro-F1 endpoints form one exploratory family. Omitting scratch training removes contrasts 2, 3 and 6 before evaluation. For configured MinMax, contrast 5 uses PTQ MinMax and contrast 4 uses Histogram versus MinMax. Each family uses Holm-adjusted paired *t* tests at the prespecified alpha (at most 0.05) and separately adjusted Wilcoxon sensitivity tests. A detected difference also requires at least five seeds and a paired 95% interval excluding zero. Results remain descriptive (`claim_eligible=false`). Claims informed by previous test outcomes require an externally registered study on untouched confirmation data. New training seeds or perturbation draws on previously inspected data cannot satisfy this requirement. See [inference and subject resampling](METHODOLOGY.md#62-paired-inference-on-a-fixed-split).

Leave `research.margins_pp` absent unless a practical limit is justified in advance. The following example illustrates syntax only. Its values carry no recommendation or empirical claim.

```yaml
research:
  margins_pp:
    equivalence:
      kd_vs_ce.accuracy_pp: 0.5
    non_inferiority:
      qat_vs_ptq_configured.macro_f1_pp: 1.0
```

Each key uses a contrast ID from [the analysis plan](../eval/research.py) followed by `.accuracy_pp` or `.macro_f1_pp`. Margins must be finite and in (0, 100] pp. Changing a margin, family or seed panel invalidates resume. Never infer equivalence from an ordinary difference test.

Read `research_summary.json` (schema `research-summary-v1`) alongside `ablation_table.md` and the detailed `ablation_table.json`. The summary records the plan, split SHA-256 fingerprints, class counts in `class_names` order, per-seed validation and final arm metrics, training costs, runtime identities, environment, seed-relative artifact digests, paired tests and subject intervals. The scientific arms use eager CPU scoring. The selected deployment's host result and provisional status are separate. A blocked study omits pooled inference and withholds test counts. Undefined statistics use JSON null.

Historical five-seed summaries predate these rules. Corrected numerical results and UCI-HAR subject intervals remain pending. A historical pooled confusion matrix cannot be split back into subject contributions.

---

## 5. Robustness Perturbation Schedules (`eval/robustness.py`)

Perturb raw inputs and reapply the frozen training transform. Default to validation and reserve test scoring for a qualified, frozen study. These severity levels are simulated assumptions. Report means, worst scheduled cells and per-family results using the [window and draw weights](METHODOLOGY.md#prospective-simulations).

### IMU Sensor Perturbations (`esp32`)
| Perturbation | Physical Mechanism | Severities |
|---|---|---|
| `gaussian_noise` | MEMS thermal/white noise ($\sigma \times \text{std}_c$) | `0.10`, `0.25`, `0.50` |
| `bias_drift` | Zero-g / zero-rate offset + linear thermal ramp ($\times \text{std}_c$) | `0.15`, `0.35`, `0.60` |
| `axis_scale` | Cross-axis sensitivity gain error ($\pm \epsilon$) | `0.10`, `0.20`, `0.35` |
| `mounting_rotation` | SO(3) 3D mounting misalignment (degrees) | `5.0°`, `15.0°`, `30.0°` |
| `transient_spikes` | Mechanical shock / impact impulses (spikes/window) | `1.0`, `3.0`, `6.0` |
| `sample_dropout` | Dropped I2C/SPI telemetry packets (fraction) | `0.05`, `0.15`, `0.30` |

### Vision Radiometric Perturbations (`gpu_sbc`)
| Perturbation | Physical Mechanism | Severities |
|---|---|---|
| `brightness_shift` | Solar irradiance / exposure offset | `0.05`, `0.12`, `0.22` |
| `contrast_haze` | Atmospheric scattering / haze attenuation | `0.15`, `0.35`, `0.55` |
| `gamma_shift` | Sensor tone-curve nonlinearity ($\gamma$) | `0.70`, `1.40`, `1.90` |
| `radiometric_noise` | Additive Gaussian noise in unit RGB ($\sigma$) | `0.02`, `0.05`, `0.10` |
| `channel_gain` | Spectral band white-balance gain mismatch ($\pm \epsilon$) | `0.08`, `0.18`, `0.30` |
| `hot_pixels` | Defective / cosmic-ray impulse pixels (fraction) | `0.002`, `0.010`, `0.025` |

### EuroSAT robustness results

The historical run used `--max-samples 1000` and perturbation seed 42. Each of the 18 conditions used the same first 1,000 test images across all five seeds and all five models. Clean scores use that same subset. ONNX Runtime used the CPU execution provider. The [full curves](assets/robustness_eurosat.png) show how mean Macro-F1 changed with severity.

| Condition | PyTorch INT8 QAT Macro-F1 (%) | ONNX INT8 QDQ Macro-F1 (%) |
|---|---:|---:|
| Clean | 92.55 ± 0.61 | 92.57 ± 0.56 |
| Brightness shift 0.22 | 36.32 ± 2.26 | 36.36 ± 2.18 |
| Contrast haze 0.55 | 18.69 ± 3.28 | 18.65 ± 3.36 |
| Gamma 1.90 | 26.80 ± 2.06 | 26.80 ± 2.02 |
| Radiometric noise 0.10 | 6.17 ± 1.63 | 6.17 ± 1.67 |
| Channel gain 0.30 | 45.40 ± 1.55 | 45.42 ± 1.62 |
| Hot pixels 0.025 | 16.94 ± 2.95 | 16.96 ± 2.85 |

These rows show clean inputs and the highest listed severity in each family. Averaging all 18 perturbed conditions gave 48.64% Macro-F1 for PyTorch and 48.65% for QDQ. Both retained 52.56% of their clean score after rounding.

The local evidence directory `artifacts/gpu_sbc_eurosat_research_v1/` contains `ablation_table.md`, `ablation_table.json`, `robustness_table.md` and `robustness_report.json`. Per-seed selections and split audits are also recorded under `ablation_runs/seed_<S>/seed_result.json`.

---

## 6. Running the prospective protocol

Predeclare the sample cap, split, draws, runtime panel and clean loss limits. Diagnose with `--split val`. Freeze all choices before the final test commands below. A missing artifact, mismatched provenance or incomplete runtime panel invalidates a comparison. Use `--eager-only` solely for a separately identified eager study. New capped runs are stratified and cannot reproduce the legacy first-N subset by cap alone. See [simulation methods](METHODOLOGY.md#prospective-simulations) and [v1.0.0 scoped acceptance](ROBUSTNESS_ACCEPTANCE.md).

### Register before execution

Both original OSF paired-v2 studies remain **BLOCKED**. These Bash examples are for new, authorized studies with the verified datasets available. Keep the original plans, reports and plots intact. Use the same checkout, locked environment, backend and configuration for planning and execution.

If needed, download the verified datasets with `.venv/bin/python scripts/download_uci_har.py` and `.venv/bin/python scripts/download_eurosat.py`. Keep datasets outside Git.

**Plan only.** Run each planning command once. Save the printed directory paths and plan digests. If you change shells, restore the same paths for execution or resume.

```bash
set -euo pipefail
mkdir -p artifacts
UCI_DIR=$(mktemp -d artifacts/uci_har.XXXXXXXX)
EUROSAT_DIR=$(mktemp -d artifacts/eurosat.XXXXXXXX)
printf 'UCI_DIR=%s\nEUROSAT_DIR=%s\n' "$UCI_DIR" "$EUROSAT_DIR"

.venv/bin/python -m eval.run_ablation \
  --config configs/research/imu_esp32_uci_har_research.yaml \
  --output-dir "$UCI_DIR" --plan-only

.venv/bin/python -m eval.run_ablation \
  --config configs/research/gpu_sbc_eurosat_research.yaml \
  --output-dir "$EUROSAT_DIR" --plan-only
```

**Stop for external registration.** Register each `analysis_plan.json`, its printed canonical SHA-256, `study_identity.json`, configuration, statistical rationale and robustness schedule. Retrieve the corresponding digest from the external registration for each execution. A hash of the formatted JSON file or a value recomputed from a mutable local plan cannot serve as the registered reference.

**Execute or resume one study at a time.** Set `UCI_PLAN_SHA256` or `EUROSAT_PLAN_SHA256` from that study's registration. The examples require the digest on the first execution and every interrupted resume. The runner compares the regenerated plan with the expected digest before training. Stop on mismatch or a blocked outcome (exit 2). Never overwrite or resume the historical runs with a new plan.

#### UCI-HAR

```bash
set -euo pipefail
.venv/bin/python -m eval.run_ablation \
  --config configs/research/imu_esp32_uci_har_research.yaml \
  --output-dir "${UCI_DIR:?Restore the planned UCI-HAR directory}" --resume \
  --expected-plan-sha256 "${UCI_PLAN_SHA256:?Supply the registered UCI-HAR digest}" \
  --plot-out "$UCI_DIR/ablation.png"
```

#### EuroSAT RGB

```bash
set -euo pipefail
.venv/bin/python -m eval.run_ablation \
  --config configs/research/gpu_sbc_eurosat_research.yaml \
  --output-dir "${EUROSAT_DIR:?Restore the planned EuroSAT directory}" --resume \
  --expected-plan-sha256 "${EUROSAT_PLAN_SHA256:?Supply the registered EuroSAT digest}" \
  --plot-out "$EUROSAT_DIR/ablation.png"
```

### Registered robustness evaluation

Only run the corresponding final command after successful digest-checked ablation, export acceptance and the complete validation freeze. The robustness CLI verifies the frozen panel. Its perturbation schedule must match the registration. Use validation for diagnostics.

```bash
set -euo pipefail
.venv/bin/python -m eval.robustness \
  --split test --sampling-seed 1729 --perturbation-seeds 42 123 456 --confirmation-seeds 6101 6102 \
  --config configs/research/imu_esp32_uci_har_research.yaml \
  --experiment-dirs "${UCI_DIR:?}/ablation_runs"/seed_{42,123,456,789,999} \
  --output-dir "$UCI_DIR" --plot-out "$UCI_DIR/robustness.png"
```

```bash
set -euo pipefail
.venv/bin/python -m eval.robustness \
  --split test --sampling-seed 1729 --perturbation-seeds 42 123 456 --confirmation-seeds 6101 6102 \
  --config configs/research/gpu_sbc_eurosat_research.yaml \
  --experiment-dirs "${EUROSAT_DIR:?}/ablation_runs"/seed_{42,123,456,789,999} \
  --output-dir "$EUROSAT_DIR" --max-samples 1000 --plot-out "$EUROSAT_DIR/robustness.png"
```
