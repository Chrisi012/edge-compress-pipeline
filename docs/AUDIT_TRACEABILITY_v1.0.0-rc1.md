# Repository Audit & Requirement Traceability Matrix (`v1.0.0-rc1`)

The [robustness and hardware checklist](ROBUSTNESS_ACCEPTANCE.md#acceptance-checklist-and-traceability) records current verification and blockers. The [integration addendum](RC1_INTEGRATION.md) tracks work after the audited release snapshot. The original findings and evidence below remain historical. This file is preserved as the `v1.0.0-rc1` audit snapshot; see the [scoped `v1.0.0` support matrix](ROBUSTNESS_ACCEPTANCE.md#v100-support-matrix) for items verified, simulated, and deferred to `v1.1.0+` (including the §3 gaps below).

**Audit Date**: 2026-12-17  
**Branch**: `feat/scientific-validation-release` (branched from `main` after PR #3 `64aa7ce`)  
**Target release** `v1.0.0-rc1` includes the completed five-seed UCI-HAR and EuroSAT studies. Physical ESP32 and Jetson measurements are tracked under R10.

---

## Statistical reporting addendum

The [new protocol](BENCHMARK_PROTOCOL.md#prospective-analysis-and-evidence) applies to future evaluations. R2 below records historical completion under the original unadjusted rule. The new primary family was chosen after those results were known. No five-seed study was repeated. Corrected numerical results and subject-clustered intervals are pending. The historical reports lack the per-subject prediction counts needed to reproduce those intervals.

| Requirement | Implementation | Regression evidence |
| --- | --- | --- |
| Planned families and multiplicity | `eval/research.py` and `analysis_plan.json` bind the seed panel and endpoint lists before evaluation | `test_scientific_validation.py` checks family sizes and rejects changed margins on resume |
| Paired effect sizes, bounds and practical tests | `eval/statistics.py` reports raw and adjusted probabilities, paired differences, Cohen's dz and predefined margin tests | `test_research_statistics.py` checks ties, nulls, directional bounds and Holm decisions |
| UCI-HAR subject uncertainty | `eval/subject_bootstrap.py` resamples whole subjects across arms and seeds | `test_subject_bootstrap.py` and `test_ablation.py` check paired draws and recomputed scores on mock data |
| Portable research evidence | `research_summary.json` reuses verified per-seed SHA-256 inventories | `test_selection_integrity.py` checks relocation, class counts, artifacts and blocked selection |

## 1. Repository-Wide Correctness, Maintainability & Reproducibility Audit

### 1.1 Correctness & Leakage Controls
- **UCI-HAR Subject-Wise Holdout (`data/imu_dataset.py`)**: `dataset.split_policy: official_subject_holdout` strictly locks the 9 official UCI-HAR test subjects (`[2, 4, 9, 10, 12, 13, 18, 20, 24]`, 2,947 windows) into `test` and partitions the 21 official train subjects across `train` (16 subjects, 5,524 windows), `val` (3 subjects, 1,095 windows), and `calibration` (2 subjects, 733 windows). `verify_imu_split_integrity()` asserts `subject_overlap_count == 0`, `cross_split_exact_duplicates == 0`, and full 6-class coverage across all four splits. Per-channel standardization is fit exclusively on `train`.
- **EuroSAT duplicate and geographic grouping**. The standard RGB JPEG patches omit coordinates and CRS metadata. The loader recorded `geo_metadata_available: false` and `deduplicated_stratified_fallback`. SHA-256 found no exact duplicates. The 64-bit dHash check at Hamming distance ≤ 2 found two near-duplicate pairs among 27,000 images. Neither pair crossed a split boundary. The split audit recorded 18,900 / 2,700 / 1,350 / 4,050 images in train / validation / calibration / test and `cross_split_group_overlaps: 0`. The standardizer used training images only.
- **Validation-Only Model Selection (`stages/0_train_base.py`, `stages/2_retrain.py`, `stages/3_quantize_qat.py`, `eval/run_ablation.py`)**: Every training stage selects its best epoch exclusively on `val_loader`. In multi-arm ablations, `select_best_candidate_on_validation()` ranks deployable candidates strictly on `val_macro_f1_pct` / `val_accuracy_pct` within hardware budgets, never accessing held-out `test` metrics (enforced by poison-pill unit test `test_validation_only_selection_ignores_test_metrics_and_enforces_budgets`).
- **Checkpoint Lineage & Export Integrity (`utils/artifacts.py`, `stages/export/`)**: Preserved 100% from PR #3 (`schema_version: "1.0"`, portable config fingerprints, atomic file writes, safe `weights_only=True` loading, path-traversal guards, zero remaining `BatchNormalization` nodes, and LiteRT/ORT parity checks).

### 1.2 Maintainability & Architecture Hygiene
- **Modular Structure**: Clean separation across `data/`, `models/`, `stages/` (`stages/export/`), `eval/` (`benchmark.py`, `pareto_sweep.py`, `run_ablation.py`, `robustness.py`, `statistics.py`), `utils/`, `configs/{ci,research}/`, and `docs/`.
- **Backward Compatibility**: Existing 4 standard configs (`configs/imu_esp32.yaml`, `configs/imu_esp32_uci_har.yaml`, `configs/gpu_sbc.yaml`, `configs/gpu_sbc_eurosat.yaml`) and all pre-existing test suites remain 100% compatible (`include_compact_scratch` defaults to `False` unless enabled by config or CLI flag).
- **Resumable Multi-Seed Research Execution**: `eval/run_ablation.py --resume` atomically checkpoints each finished seed under `ablation_runs/seed_<S>/seed_result.json` keyed by canonical config SHA-256 hash, pruning ratio, and compact-scratch flag.
- **Static Quality**: `ruff check .` passes with zero errors across the entire codebase; `.github/workflows/ci.yml` validates all 8 YAML configurations via `--dry-run` and executes both lightweight CI smoke pipelines (`configs/ci/imu_esp32_ci.yaml` and `configs/ci/gpu_sbc_ci.yaml`) in ~10 seconds each.

### 1.3 Reproducibility & Scientific Honesty
- **Deterministic Seeding**: Fixed training seeds (`[42, 123, 456, 789, 999]`), fixed `dataset.split_seed: 42`, and deterministic DataLoader shuffling via `make_torch_generator` / `make_worker_init_fn`.
- **Pinned Dependencies**: Exact package versions pinned in `pyproject.toml` (`version = "1.0.0rc1"`) and `requirements.txt` (including `torch==2.15.0`, `scipy==1.18.1`, `onnxruntime==1.32.0`, `ai-edge-litert==2.4.1`).
- **Conservative Statistical Claims**: Paired differences are only labeled `paired_difference_detected` when $n \ge 5$, the 95% Student-$t$ paired CI excludes zero, and two-sided $p < 0.05$. On UCI-HAR ($n = 5$), the pipeline explicitly reports that KD vs. CE (`-0.35 ± 1.29 pp`, $p = 0.5821$), Prune+CE vs. Compact From Scratch (`+2.10 ± 1.75 pp`, $p = 0.0549$), Histogram vs. MinMax PTQ (`+0.60 ± 0.54 pp`, $p = 0.0691$), and QAT vs. Histogram PTQ (`-0.33 ± 1.32 pp`, $p = 0.6045$) are **statistically inconclusive at $\alpha = 0.05$**, while QAT INT8 vs. FP32 Base shows a verified `-2.29 ± 0.38 pp` trade-off ($p = 0.0002$) in exchange for `89.6%` Flash and `87.5%` analytical peak SRAM reduction.

---

### EuroSAT evidence for RC1

The [eight-arm RTX 3050 study](HISTORICAL_RESULTS.md#eurosat-rgb-five-seed-results) used split seed 42 for all five training seeds. The local reports under `artifacts/gpu_sbc_eurosat_research_v1/` provide the following evidence.

| Evidence | Finding |
|---|---|
| `ablation_table.md` and `ablation_table.json` | CE + KD (α = 0.5, T = 4.0, eight epochs) trailed CE only by −0.54 ± 0.25 pp (95% CI [−0.84, −0.23], p = 0.0080). |
| `paired_comparisons` in `ablation_table.json` | Against Compact From Scratch, CE-only recovery gained +1.96 ± 0.92 pp (95% CI [+0.81, +3.10], p = 0.0089) and QAT INT8 gained +1.74 ± 1.03 pp (95% CI [+0.47, +3.02], p = 0.0192). These are unadjusted paired *t* tests. |
| `robustness_table.md` and `robustness_report.json` | On 1,000 images, PyTorch INT8 QAT and ORT INT8 QDQ averaged 48.64% and 48.65% perturbed Macro-F1. Both retained 52.56% to two decimals. |
| `ablation_runs/seed_<S>/06_qat_int8/export_metrics.json` | All five 33-probe FP16 checks passed the research limit of 0.15. The [128-input calibration check](DEPLOYMENT_GUIDE.md#eurosat-fp16-parity) was separate. |

## 2. Requirement Traceability Matrix

| ID | Requirement | Classification | Verification Evidence & Notes |
|---|---|---|---|
| **R1** | Controlled ablation comparing Baseline FP32, Pruning, CE Retrain, KD Retrain, Compact From Scratch, PTQ (MinMax & Hist/Perc), and QAT | **resolved** | Implemented in `eval/run_ablation.py` (8 controlled arms sharing Stage 0 & Stage 1 pruned `arch_config`). Verified by unit test (`tests/test_scientific_validation.py`) and five-seed runs on UCI-HAR and EuroSAT RGB. |
| **R2** | Five training seeds, paired comparisons, 95% CIs, Macro-F1, confusion matrices and training cost | **resolved** | Both datasets used seeds 42, 123, 456, 789 and 999. Pooled confusion matrices contain 14,735 predictions per arm for UCI-HAR and 20,250 for EuroSAT, with the same test examples repeated across seeds. See [EuroSAT selections and training costs](BENCHMARK_PROTOCOL.md#eurosat-validation-results). |
| **R3** | Strict subject-wise leakage prevention for UCI-HAR | **resolved** | Implemented `dataset.split_policy: official_subject_holdout` + `verify_imu_split_integrity()` in `data/imu_dataset.py`. Verified on real UCI-HAR (`0` subject overlap across 16/3/2/9 subjects, `0` cross-split exact window duplicates, `train`-only standardizer) and unit-tested in `tests/test_data_leakage_and_splits.py`. |
| **R4** | Duplicate detection and geographic splitting for EuroSAT when reliable metadata is available | **partially verified** | Exact SHA-256 + multi-band LSH 64-bit dHash duplicate grouping and geographic cluster splitting (`load_vision_geo_groups`, `group_stratified_vision_split`) implemented in `data/vision_dataset.py` and unit-tested with synthetic spatial metadata (`tests/test_data_leakage_and_splits.py`). Standard Zenodo `EuroSAT_RGB.zip` JPEG archive omits GeoTIFF coordinates, so the real-data config uses `geographic_or_deduplicated` and transparently records `geo_metadata_available: false` (`deduplicated_stratified_fallback`). True geographic EuroSAT splitting requires GeoTIFF/sidecar coordinates (`data.geo_metadata_path`). |
| **R5** | Sensor noise and radiometric robustness | **resolved** | Both studies evaluated six perturbation families at three severities over five seeds. [UCI-HAR](assets/robustness_uci_har.png) used 2,947 windows and [EuroSAT](assets/robustness_eurosat.png) used 1,000 images per seed. |
| **R6** | Validation-only model selection with held-out evaluation | **resolved** | UCI-HAR selected CE + KD four times and CE once (90.67 ± 1.28% test accuracy). EuroSAT selected CE only three times and INT8 QAT twice (92.74 ± 0.49% test accuracy, 92.42 ± 0.55% Macro-F1). `test_validation_only_selection_ignores_test_metrics_and_enforces_budgets` checks the selection rule. |
| **R7** | Lightweight CI experiments and separate full research configurations | **resolved** | Created `configs/ci/{imu_esp32_ci,gpu_sbc_ci}.yaml` (~10s CPU smoke pipelines, executed end-to-end and wired into `.github/workflows/ci.yml`) and `configs/research/{imu_esp32_uci_har_research,gpu_sbc_eurosat_research}.yaml` (5-seed protocols, dry-run validated). |
| **R8** | Updated README, methodology, deployment guides, benchmark protocol, limitations, and changelog | **resolved** | Created `docs/METHODOLOGY.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md`, `CHANGELOG.md`, and updated `README.md`, `AGENTS.md`, and `pyproject.toml` (`1.0.0rc1`). |
| **R9** | Tables and plots from verified outputs | **resolved** | The [UCI-HAR](assets/ablation_uci_har.png) and [EuroSAT](assets/ablation_eurosat.png) figures accompany the two studies’ `ablation_table.json` and `robustness_report.json` summaries. Host parity and on-device measurements are tracked separately. |
| **R10** | Physical ESP32/ESP32-C3 TFLM and Jetson TensorRT validation | **partial** | [Synthetic ESP32-C3](C3_USB_QUALIFICATION.md#verified-campaign) qualified for one application and device. UCI-HAR firmware, Xtensa ESP32 and Jetson remain blocked. |

---

## 3. Known Remaining Gaps Before `v1.0.0` Final Tag
1. **Optional EuroSAT GeoTIFF Spatial Metadata**: Supply `data.geo_metadata_path` from GeoTIFF Sentinel-2 footprints to enable `split_policy: geographic_strict`.
2. **Physical Hardware Telemetry**: For remaining applications capture actual ESP32/ESP32-C3 `arena_used_bytes()`, `esp_timer_get_time()` p50/p95 latency, Flash `.rodata`/`.text` size, and Jetson `trtexec` FP16/INT8-QDQ latency + accuracy parity.
