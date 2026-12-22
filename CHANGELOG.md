# Changelog

All notable changes to `edge-compress-pipeline` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [1.0.0] - 2026-12-22

Scoped release documenting verified software pipelines/CI, one physical synthetic ESP32-C3 SuperMini qualification (`measured_feasible`), and host/simulated diagnostics while deferring unverified physical targets, strict INT8/floating-output qualification, OSF `paired-v2` studies, and EuroSAT spatial metadata to `v1.1.0+`.

### Added
- **Hardware-Aware Pareto Optimization & Deployment Packaging (`eval/pareto_sweep.py`, `utils/hardware.py`, `models/liveness.py`, `models/deployment.py`, `models/compact_qdq.py`, `deployment/package.py`, `deployment/measurements.py`)**: Added graph-liveness memory profiling, non-dominated Pareto selection with strict budget checks, compact QDQ exports, portable deployment bundles, and campaign-context measurement ingestion.
- **Export Integrity, Validation Freezes & Prospective Statistics (`stages/export/quality.py`, `stages/export/integrity.py`, `stages/export/publication.py`, `eval/study.py`, `eval/research.py`, `eval/statistics.py`, `eval/subject_bootstrap.py`)**: Added signed-grid drift and INT32 bias-reference gates, study-wide validation-only selection freezes, external plan-digest registration, `paired-v2` Holm-adjusted paired inference, and subject-clustered UCI-HAR bootstrap intervals.
- **Stratified Robustness, Adaptive Screening & Spatial Separation (`eval/robustness.py`, `eval/adaptive.py`, `data/vision_dataset.py`)**: Added paired-draw stratified robustness simulations, a validation-only bounded compression/augmentation screen, and projected-footprint spatial grouping.
- **ESP-IDF v5.3.2 Firmware Fit & Physical Synthetic ESP32-C3 Qualification (`examples/esp32_imu/`, `deployment/usb_session.py`, `scripts/review_c3_usb.py`, `docs/C3_USB_QUALIFICATION.md`)**: Size-optimized live images fit the unchanged 256 KiB application Flash cap; added boot-bound native USB qualification and offline review; recorded verified `measured_feasible` qualification on one physical ESP32-C3 SuperMini running the synthetic CI model.
- **Opt-In ModelOpt Symmetric PTQ & `21a6848` Diagnostics (`deployment/modelopt_ptq.py`, `deployment/modelopt_layout.py`, `deployment/modelopt_inspection.py`, `locks/modelopt/`, `docs/MODELOPT_PTQ.md`, `docs/ROBUSTNESS_ACCEPTANCE.md`)**: Added isolated hash-locked ModelOpt symmetric Max PTQ with FP32 bias-preserving export, optional spatial TensorRT companion layout, and layer inspection; recorded independent RTX 3050 seed-42 host reproduction and simulated ESP32 QEMU MAC16 A/B and ARM64 ORT `1.32.0` CPU replay evidence.

### Changed
- Bumped package version in `pyproject.toml` from `1.0.0rc1` to `1.0.0`.
- Added the scoped `v1.0.0` support matrix (`README.md`, `docs/ROBUSTNESS_ACCEPTANCE.md`) and MIT dependency compatibility notes (`README.md`).

### Scoped Release Boundaries (Deferred to `v1.1.0+` / Blocked)
- Physical Xtensa ESP32 qualification and `CONFIG_NN_ESP32_MAC16` root-cause resolution on physical silicon (QEMU A/B remains `simulated`).
- Physical real-data UCI-HAR MCU deployment, independent repeatability, and synchronized rail energy measurements.
- Physical NVIDIA Jetson native FP32/FP16/INT8 TensorRT builds, parity, precision/fallback audit, peak memory/workspace, sustained timing, throttling, and power traces.
- TensorRT strict INT8 qualification (`verified_formats=false`, FP32 biases/outputs, unverified accumulator precision) and externally registered floating-output numerical contract (`deployment_qualified=false`, `floating_output_contract=pending`).
- Both registered OSF `paired-v2` five-seed studies (UCI-HAR and EuroSAT RGB) remain **BLOCKED**.
- EuroSAT geographic generalization (`split_policy: geographic_strict`) pending GeoTIFF/CRS spatial metadata (`data.geo_metadata_path`).

## [1.0.0-rc1] - 2026-12-17

Release candidate establishing scientific validation protocols, strict leakage controls, multi-seed statistical reporting, physical-domain robustness suites, separated CI vs. full research configurations, and comprehensive documentation/audit traceability.

### Added
- **Strict Data Leakage Prevention & Split Auditing (`data/imu_dataset.py`, `data/vision_dataset.py`, `data/__init__.py`)**:
  - Added `dataset.split_policy: official_subject_holdout` for UCI-HAR, locking the 9 official test subjects (`[2, 4, 9, 10, 12, 13, 18, 20, 24]`) strictly into held-out `test` and partitioning the 21 official training subjects disjointly across `train`/`val`/`calibration`.
  - Added `verify_imu_split_integrity()` enforcing zero cross-split subject overlap and zero cross-split exact window SHA-256 duplicates.
  - Added `detect_vision_duplicates()` combining SHA-256 exact hashing and exact-recall multi-band LSH 64-bit perceptual `dHash` Union-Find grouping (`deduplicate`, `near_duplicate_hamming`).
  - Added `load_vision_geo_groups()` and `group_stratified_vision_split()` supporting spatial grouping (`geographic_or_deduplicated` and `geographic_strict`) from NPZ keys or sidecar CSV/JSON metadata (`data.geo_metadata_path`), with transparent fallback reporting when spatial metadata is unavailable in JPEG archives.
- **5-Seed Statistical Analysis & Controlled Research Ablations (`eval/statistics.py`, `eval/run_ablation.py`)**:
  - Added `Compact From Scratch (FP32)` baseline trained with the exact pruned `arch_config` to isolate prune-and-retrain efficacy from compact architecture inductive bias.
  - Added 95% Student-$t$ confidence intervals, paired Student-$t$ and Wilcoxon signed-rank tests across 7 methodological comparisons, pooled confusion matrices, wall-clock + estimated training GFLOPs cost accounting, and strict validation-only candidate selection (`select_best_candidate_on_validation()`).
  - Added publication-ready ablation plotting (`--plot-out`) for 5-seed UCI-HAR and EuroSAT experiments.
- **Physical-Domain Robustness Evaluation Suite (`eval/robustness.py`)**:
  - Added IMU perturbations (`gaussian_noise`, `bias_drift`, `axis_scale`, SO(3) `mounting_rotation`, `transient_spikes`, `sample_dropout`) and vision radiometric perturbations (`brightness_shift`, `contrast_haze`, `gamma_shift`, `radiometric_noise`, `channel_gain`, `hot_pixels`) applied strictly to raw unstandardized held-out inputs prior to frozen train standardization.
  - Evaluates PyTorch FP32/INT8 alongside deployed LiteRT INT8 (`esp32`) and ONNX FP16/INT8-QDQ (`gpu_sbc`) graphs and generates JSON, Markdown, and PNG robustness reports.
- **Separated Lightweight CI & Full 5-Seed Research Configs (`configs/ci/`, `configs/research/`)**:
  - Added `configs/ci/imu_esp32_ci.yaml` and `configs/ci/gpu_sbc_ci.yaml` (~10s CPU smoke pipelines) integrated into `.github/workflows/ci.yml`.
  - Added `configs/research/imu_esp32_uci_har_research.yaml` and `configs/research/gpu_sbc_eurosat_research.yaml` (5 fixed seeds `[42, 123, 456, 789, 999]`, strict leakage controls, compact-from-scratch enabled).
- **Release Documentation & Audit Traceability (`docs/`)**:
  - Added [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md), [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md), [`docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md`](docs/AUDIT_TRACEABILITY_v1.0.0-rc1.md), and `CHANGELOG.md`.
- **Test Coverage**:
  - Added `tests/test_data_leakage_and_splits.py`, `tests/test_scientific_validation.py`, and `tests/test_robustness.py`.

### Changed
- Bumped package version in `pyproject.toml` from `0.8.0` to `1.0.0rc1`.
- Extended `utils/config.py` and `utils/artifacts.py` to validate split policies, duplicate/geographic options, and optional `research` blocks while keeping portable config hashes independent of local dataset/metadata paths.
- Updated `README.md` and `AGENTS.md` with verified 5-seed UCI-HAR and EuroSAT ablation/robustness results, plots, and explicit pending physical hardware validation disclosures.

---

## [0.8.0] (PR #3: `fix/correctness-reproducibility`) - 2026-12-16

### Fixed & Hardened
- Enforced complete checkpoint lineage, disabled-stage resume validation, stale metric cleanup, and export artifact integrity checks.
- Implemented portable configuration fingerprints, atomic artifact writes, safe `weights_only=True` checkpoint loading, and path-traversal protection.
- Strengthened YAML validation (dataset/model compatibility, resource budgets, quantization backend/observer consistency, BN folding checks).
- Added configurable numerical parity thresholds and fail-fast export verification.
- Modularized Stage 4 export into `stages/export/` (`onnx_export.py`, `tflite_export.py`, `firmware_export.py`, `parity.py`) while preserving all public interfaces.
- Pinned exact dependencies in `pyproject.toml` and `requirements.txt` and added comprehensive regression tests.

---

## [0.7.0] - 2026-12-15

### Added
- Real-world 2D vision benchmark (`configs/gpu_sbc_eurosat.yaml`) on **EuroSAT RGB** (27,000 Sentinel-2 64x64 patches, 10 classes).
- Checksum-verified, zip-slip-safe downloader (`scripts/download_eurosat.py`) and stratified train-only vision loader (`data/vision_dataset.py`).
- Verified FP32 / FP16 / INT8-QDQ ONNX exports and ONNX Runtime parity on EuroSAT.

---

## [0.6.0] - 2026-12-15

### Added
- Classification diagnostics (`Macro-F1`, per-class `Precision`/`Recall`/`F1`, `Confusion Matrix`) in `eval/benchmark.py`.
- Real-world **UCI-HAR** 6-axis smartphone IMU benchmark (`configs/imu_esp32_uci_har.yaml`, `scripts/download_uci_har.py`).
- Multi-seed ablation runner (`eval/run_ablation.py`).
- C++17 `sensor_params.h` & `test_sample.h` firmware headers and standalone ESP-IDF TFLM firmware example (`examples/esp32_imu/`).

---

## [0.4.2-hardening] - 2026-12-14

### Changed
- Hardened checkpoint contract (`schema_version: "1.0"`), modularized `models/profiler.py`, added quantization backend fallback (`resolve_quantization_backend`), generalized `eval/pareto_sweep.py` to `gpu_sbc`, added `ai-edge-litert` and `g++` C++17 verification tests, and integrated `ruff check .` into CI.

---

## [0.4.0-gpu-sbc] & [0.4.1-ci] - 2026-12-14

### Added
- MIT `LICENSE`.
- Active Edge GPU / SBC 2D vision profile (`configs/gpu_sbc.yaml`, `models/vision_net.py`, `data/vision_dataset.py`) with static FP32/FP16/INT8-QDQ ONNX exports.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`).

---

## [0.1.0-foundations] through [0.3.0-pareto-sweep] - 2026-12-13

### Added
- Initial repository architecture, deterministic seeding, synthetic 6-axis IMU dataset, TFLM-compatible `IMUNet`, end-to-end Stages 0–4 (`train_base`, `prune`, `retrain` with KD, `quantize_qat`, `export_edge`), automated benchmarking (`eval/benchmark.py`), and pruning Pareto stress-test sweep (`eval/pareto_sweep.py`).
