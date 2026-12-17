# AGENTS.md

Operational guide, invariants, and verification commands for AI coding agents and CLI harnesses working on `edge-compress-pipeline`.

## Repository Map

```text
edge-compress-pipeline/
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff + dry-runs + pytest on Python 3.12 CPU PyTorch)
├── configs/
│   ├── imu_esp32.yaml         # Active ESP32 / TFLM 1D IMU classification profile (esp32)
│   └── gpu_sbc.yaml           # Active Edge GPU / SBC 2D vision profile (gpu_sbc)
├── data/
│   ├── __init__.py            # Factory dispatch: build_dataloaders(cfg)
│   ├── imu_dataset.py         # Synthetic 6-axis IMU generator (T=128, 5 classes + spikes) & CSV/NumPy loaders
│   └── vision_dataset.py      # Synthetic 2D RGB generator ((3, 32, 32), 10 classes + spikes) & NumPy/NPZ loaders
├── models/
│   ├── __init__.py            # Factory dispatch: build_model(cfg, arch_config=...)
│   ├── imu_net.py             # TFLM-compatible 1D-CNN (IMUNet)
│   ├── profiler.py            # Target-agnostic MAC, params, and peak activation SRAM profiler
│   └── vision_net.py          # TensorRT/ONNX-friendly 2D-CNN (EdgeVisionNet)
├── stages/
│   ├── __init__.py            # STAGE_ORDER and STAGE_MODULES registry
│   ├── 0_train_base.py        # Stage 0: deterministic FP32 baseline training
│   ├── 1_prune.py             # Stage 1: physical structured channel pruning (torch-pruning DepGraph)
│   ├── 2_retrain.py           # Stage 2: recovery fine-tuning + Knowledge Distillation from base_fp32.pth
│   ├── 3_quantize_qat.py      # Stage 3: Conv+BN folding, MinMax/Histogram/Percentile PTQ, INT8 QAT
│   ├── 4_export_edge.py       # Stage 4: transactional orchestrator for ONNX, INT8 TFLite, and C++17 export
│   └── export/                # Modular Stage 4 ONNX, TFLite FlatBuffer, firmware C++, and parity checks
├── eval/
│   ├── benchmark.py           # Cross-stage accuracy, footprint, and PyTorch/ONNX Runtime latency report
│   └── pareto_sweep.py        # Multi-target pruning & quantization sweep + Pareto frontier chart
├── utils/
│   ├── artifacts.py           # StageArtifactManager & schema_version checkpoint contract validator
│   ├── config.py              # YAML loader and multi-target schema validator
│   ├── reproducibility.py     # set_deterministic_seed(), generator, and DataLoader worker seeding
│   └── training.py            # Shared evaluate_classifier() and load_model_from_checkpoint()
├── tests/                     # Pytest unit & end-to-end integration tests across esp32 & gpu_sbc
└── run_pipeline.py            # Single CLI entry point orchestrating Stages 0-4 and eval/benchmark.py
```

## Standard Commands

Use `.venv/bin/python` / `.venv/bin/pytest` in local development (or `python` / `pytest` in CI):

```bash
# 1. Static lint & full test suite (MUST stay 100% green across esp32 & gpu_sbc)
ruff check .
.venv/bin/pytest -v

# 2. Multi-target config schema & dry-run validation
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml --dry-run
.venv/bin/python run_pipeline.py --config configs/gpu_sbc.yaml --dry-run

# 3. Full end-to-end compression & export runs
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml
.venv/bin/python run_pipeline.py --config configs/gpu_sbc.yaml

# 4. Pruning & quantization Pareto stress-test sweep (esp32 or gpu_sbc)
.venv/bin/python -m eval.pareto_sweep --config configs/imu_esp32.yaml

# 5. Standalone analytical architecture footprint checks
.venv/bin/python -m models.imu_net
.venv/bin/python -m models.vision_net
```

## Artifacts & Metrics to Read

Stage outputs are written under `artifacts/<experiment.name>/` (e.g. `artifacts/imu_esp32_v1/` or `artifacts/gpu_sbc_v1/`):

- `benchmark_table.md` — Formatted Markdown comparison across stages (and ORT runtimes on `gpu_sbc`).
- `benchmark_report.json` — Structured metrics per stage (`params`, `macs`, `disk_flash_kb`, `disk_size_mb`, `peak_sram_kb`, `test_accuracy_pct`, `cpu_latency_ms`).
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
   - **`gpu_sbc` (`configs/gpu_sbc.yaml`)**: `EdgeVisionNet` exports static `(1, 3, 32, 32)` `model_fp32.onnx`, `model_fp16.onnx`, and `model_int8_qdq.onnx` verified via `onnx.checker` and `onnxruntime` with zero `BatchNormalization` nodes, while skipping `.tflite` and C-array generation. Stage 3 (`resolve_quantization_backend`) warns and falls back cleanly if `fbgemm` is unavailable on ARM64/non-x86 hosts.
4. **PyTorch Quantization & ONNX Export Rules**:
   - Fuse **only** `["conv", "bn"]` inside `fuse_model()` / `fuse_modules_qat` (never fuse `ReLU6` with `Conv+BN` in eager QAT).
   - Compute `Params`, `MACs`, and peak activation memory from the structural FP32 model (`build_model(arch_config)`), because `torch.ao.nn.quantized` packed weights are hidden from `nn.Parameters`.
   - Always pass `dynamo=False` to `torch.onnx.export` for static ONNX graph exports in this environment.
   - Preserve deterministic seeding (`set_deterministic_seed`) and `stages.<name>.enabled: false` checkpoint reuse semantics.
5. **Never Commit Generated Outputs**:
   `artifacts/` (`.pth`, `.onnx`, `.tflite`, `model_data.*`, and run JSON/Markdown outputs) is gitignored. Never force-add or commit generated artifacts.

## Git Conventions

- Never commit directly to, push directly to, or force-push `main`.
- Branch from `main` using scoped names (`feat/...`, `fix/...`, `docs/...`, `chore/...`).
- Create small, atomic Conventional Commits (`type(scope): subject` plus a concise multi-line body explaining *why*).
- Verify `.venv/bin/pytest -v` passes completely before merging into `main` with `git merge --no-ff`.
