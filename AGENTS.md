# AGENTS.md

Operational guide, invariants, and verification commands for AI coding agents and CLI harnesses working on `edge-compress-pipeline`.

## Repository Map

```text
edge-compress-pipeline/
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff + 8 dry-runs + CI smoke runs + pytest)
├── configs/
│   ├── imu_esp32.yaml         # Standard ESP32 / TFLM 1D IMU profile (synthetic)
│   ├── imu_esp32_uci_har.yaml # Standard ESP32 / TFLM 1D IMU profile (real UCI-HAR)
│   ├── gpu_sbc.yaml           # Standard Edge GPU / SBC 2D vision profile (synthetic)
│   ├── gpu_sbc_eurosat.yaml   # Standard Edge GPU / SBC 2D vision profile (real EuroSAT RGB)
│   ├── ci/                    # Fast ~10s CI smoke configs (imu_esp32_ci.yaml, gpu_sbc_ci.yaml)
│   └── research/              # Full 5-seed research protocols (UCI-HAR & EuroSAT RGB)
├── data/
│   ├── __init__.py            # Factory dispatch: build_dataloaders(cfg)
│   ├── imu_dataset.py         # Synthetic & strict subject-wise real IMU loaders + split integrity audit
│   └── vision_dataset.py      # Synthetic RGB + exact/dHash deduplicated & geographic split loaders
├── docs/                      # METHODOLOGY.md, BENCHMARK_PROTOCOL.md, DEPLOYMENT_GUIDE.md, AUDIT_TRACEABILITY
├── models/
│   ├── __init__.py            # Factory dispatch: build_model(cfg, arch_config=...)
│   ├── imu_net.py             # TFLM-compatible 1D-CNN (IMUNet)
│   ├── profiler.py            # Target-agnostic MAC, params, and peak activation SRAM profiler
│   └── vision_net.py          # TensorRT/ONNX-friendly 2D-CNN (EdgeVisionNet)
├── stages/
│   ├── __init__.py            # STAGE_ORDER and STAGE_MODULES registry
│   ├── 0_train_base.py        # Stage 0: deterministic FP32 baseline training (val-only selection)
│   ├── 1_prune.py             # Stage 1: physical structured channel pruning (torch-pruning DepGraph)
│   ├── 2_retrain.py           # Stage 2: recovery fine-tuning + Knowledge Distillation from base_fp32.pth
│   ├── 3_quantize_qat.py      # Stage 3: Conv+BN folding, MinMax/Histogram/Percentile PTQ, INT8 QAT
│   ├── 4_export_edge.py       # Stage 4: transactional orchestrator for ONNX, INT8 TFLite, and C++17 export
│   └── export/                # Modular Stage 4 ONNX, TFLite FlatBuffer, firmware C++, and parity checks
├── eval/
│   ├── benchmark.py           # Cross-stage accuracy, Macro-F1, confusion matrix, footprint & latency
│   ├── pareto_sweep.py        # Multi-target pruning & quantization sweep + Pareto frontier chart
│   ├── robustness.py          # Physical IMU sensor-noise & vision radiometric perturbation suite
│   ├── run_ablation.py        # Resumable multi-seed controlled ablation + paired stats + plots
│   └── statistics.py          # Student-t CIs, paired t-test, Wilcoxon signed-rank & pooled CMs
├── utils/
│   ├── artifacts.py           # StageArtifactManager, atomic writes, lineage & contract validator
│   ├── config.py              # YAML loader and multi-target schema validator
│   ├── reproducibility.py     # set_deterministic_seed(), generator, and DataLoader worker seeding
│   └── training.py            # Shared evaluate_classifier() and load_model_from_checkpoint()
├── tests/                     # Pytest unit, leakage, statistics, robustness & E2E integration tests
└── run_pipeline.py            # Single CLI entry point orchestrating Stages 0-4 and eval/benchmark.py
```

## Standard Commands

Use `.venv/bin/python` / `.venv/bin/pytest` in local development (or `python` / `pytest` in CI):

```bash
# 1. Static lint & full test suite (MUST stay 100% green across esp32 & gpu_sbc)
ruff check .
.venv/bin/pytest -v

# 2. Multi-target config schema & dry-run validation (standard, CI, and research)
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/gpu_sbc.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/ci/imu_esp32_ci.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/ci/gpu_sbc_ci.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/research/imu_esp32_uci_har_research.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/research/gpu_sbc_eurosat_research.yaml --dry-run

# 3. Lightweight CI smoke runs (~10s each on CPU)
.venv/bin/python run_pipeline.py --config configs/ci/imu_esp32_ci.yaml
.venv/bin/python run_pipeline.py --config configs/ci/gpu_sbc_ci.yaml

# 4. Resumable 5-seed research ablations & robustness suites
.venv/bin/python -m eval.run_ablation --config configs/research/imu_esp32_uci_har_research.yaml --resume --plot-out docs/assets/ablation_uci_har.png
.venv/bin/python -m eval.run_ablation --config configs/research/gpu_sbc_eurosat_research.yaml --resume --plot-out docs/assets/ablation_eurosat.png
.venv/bin/python -m eval.robustness --config configs/research/imu_esp32_uci_har_research.yaml --experiment-dirs artifacts/imu_esp32_uci_har_research_v1/ablation_runs/seed_{42,123,456,789,999} --output-dir artifacts/imu_esp32_uci_har_research_v1 --plot-out docs/assets/robustness_uci_har.png

# 5. Pruning & quantization Pareto stress-test sweep (esp32 or gpu_sbc)
.venv/bin/python -m eval.pareto_sweep --config configs/imu_esp32.yaml

# 6. Standalone analytical architecture footprint checks
.venv/bin/python -m models.imu_net
.venv/bin/python -m models.vision_net
```

## Artifacts & Metrics to Read

Stage outputs are written under `artifacts/<experiment.name>/` (e.g. `artifacts/imu_esp32_v1/` or `artifacts/imu_esp32_uci_har_research_v1/`):

- `benchmark_table.md` — Formatted Markdown comparison across stages (and ORT runtimes on `gpu_sbc`).
- `benchmark_report.json` — Structured metrics per stage (`params`, `macs`, `disk_flash_kb`, `disk_size_mb`, `peak_sram_kb`, `test_accuracy_pct`, `test_macro_f1_pct`, `confusion_matrix`, `cpu_latency_ms`).
- `ablation_table.md` & `ablation_table.json` — Controlled multi-seed ablation summary, 95% Student-$t$ CIs, paired $t$/Wilcoxon tests, pooled CMs, validation-only selection, and training cost.
- `robustness_table.md` & `robustness_report.json` — Physical-domain IMU sensor-noise / vision radiometric perturbation curves and retention summaries.
- `pareto_table.md` & `pareto_sweep.json` — Multi-ratio compression/accuracy trade-off data from `eval/pareto_sweep.py`.
- `base_metrics.json`, `prune_metrics.json`, `retrain_metrics.json` — Per-stage training, pruning channel reductions, and KD recovery history.
- `quant_metrics.json` — PTQ observer comparison (`minmax` vs `histogram`/`percentile` scale inflation ratio), QAT best epoch, and extracted quantization parameters (`quant_params`).
- `export_metrics.json` — ONNX checker/ORT parity metrics (`ort_max_abs_diff`, `op_types`) plus TFLite `TFL3` and C byte-array sizes (`esp32` only).

## Hard Invariants & Guardrails

1. **Always Persist `arch_config` & Validate Checkpoint Contract (`utils/artifacts.py`)**:
   Every saved checkpoint (`base_fp32.pth`, `pruned_model.pth`, `retrained_model.pth`, `quantized_qat.pth`) MUST save `schema_version` (`"1.0"`) and `arch_config` (live pruned channel widths from `model.export_architecture_config()`). Downstream loaders (`load_model_from_checkpoint`, `load_quantized_model_from_checkpoint`) enforce `validate_checkpoint_contract()` to verify schema version and block/classifier channel geometry before building `build_model(arch_config)` and loading `state_dict()`.
2. **Physical Structured Pruning Guards (`stages/1_prune.py`)**:
   Use physical channel removal (`torch-pruning` `DepGraph`), never zero-masking. Enforce `min_channels` and `round_to` clamping so no `Conv1d`/`Conv2d` layer collapses below `min_channels`, and **never** prune input sensor/image channels (`C_in`) or output classifier logits (`num_classes`).
3. **Keep Both Hardware Targets Mutually Intact**:
   - **`esp32` (`configs/imu_esp32.yaml`)**: `IMUNet` must use strictly TFLM/ESP-DL compatible ops (`Conv1d`, `BatchNorm1d`, `ReLU6`, `AvgPool1d`, `Linear`). Stage 4 must emit `model.onnx`, INT8 `model_int8.tflite` (`TFL3` header verified via `verify_tflite_flatbuffer_structure()`), `model_data.h`, and `model_data.cc`, and `eval/benchmark.py` must preserve the 4-row table (`FP32 Base`, `Pruned`, `Retrained`, `INT8 Quantized`).
   - **`gpu_sbc` (`configs/gpu_sbc.yaml`)**: `EdgeVisionNet` exports static `(1, 3, H, W)` `model_fp32.onnx`, `model_fp16.onnx`, and `model_int8_qdq.onnx` verified via `onnx.checker` and `onnxruntime` with zero `BatchNormalization` nodes, while skipping `.tflite` and C-array generation. Stage 3 (`resolve_quantization_backend`) warns and falls back cleanly if `fbgemm` is unavailable on ARM64/non-x86 hosts.
4. **Data Leakage, Validation-Only Selection & Scientific Honesty**:
   - Never fit standardizers on `val`/`calibration`/`test` and never use `test` metrics for early stopping, calibration, or ablation candidate selection.
   - Preserve `official_subject_holdout` subject disjointness for UCI-HAR (`verify_imu_split_integrity`) and exact/dHash duplicate + optional geographic group isolation for EuroSAT (`detect_vision_duplicates`, `group_stratified_vision_split`).
   - Generate benchmark tables and plots exclusively from verified outputs; never claim statistical superiority unless $n \ge 5$, 95% paired CI excludes zero, and $p < 0.05$; never claim physical ESP32/TensorRT hardware validation without actual board measurements.
5. **PyTorch Quantization & ONNX Export Rules**:
   - Fuse **only** `["conv", "bn"]` inside `fuse_model()` / `fuse_modules_qat` (never fuse `ReLU6` with `Conv+BN` in eager QAT).
   - Compute `Params`, `MACs`, and peak activation memory from the structural FP32 model (`build_model(arch_config)`), because `torch.ao.nn.quantized` packed weights are hidden from `nn.Parameters`.
   - Always pass `dynamo=False` to `torch.onnx.export` for static ONNX graph exports in this environment.
   - Preserve deterministic seeding (`set_deterministic_seed`) and `stages.<name>.enabled: false` checkpoint reuse semantics.
6. **Never Commit Generated Outputs**:
   `artifacts/` (`.pth`, `.onnx`, `.tflite`, `model_data.*`, and run JSON/Markdown outputs) and `data/raw/` are gitignored. Never force-add or commit generated artifacts.

## Git Conventions

- Never commit directly to, push directly to, or force-push `main`.
- Branch from `main` using scoped names (`feat/...`, `fix/...`, `docs/...`, `chore/...`).
- Create small, atomic Conventional Commits (`type(scope): subject` plus a concise multi-line body explaining *why*).
- Verify `.venv/bin/pytest -v` passes completely before merging into `main` with `git merge --no-ff`.
