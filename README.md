# edge-compress-pipeline

A modular, reproducible PyTorch repository implementing an end-to-end Edge AI model compression and deployment workflow for resource-constrained microcontrollers (ESP32 / TFLM / ESP-DL) and future edge GPU SBCs.

## Workflow Overview

```text
+--------------------+
|   YAML Config      |  configs/imu_esp32.yaml  (active)
|  (seed, budgets,   |  configs/gpu_sbc.yaml    (stub)
|   stage gating)    |
+---------+----------+
          |
          v
+--------------------+     +--------------------------+
| 0. Base Training   | --> |                          |
+--------------------+     |  artifacts/<exp_name>/   |
| 1. Struct. Pruning | <-> |  - *.pth checkpoints     |
+--------------------+     |  - *_metrics.json        |
| 2. Retrain + KD    | <-> |  - model_data.{cc,h}     |
+--------------------+     |  - benchmark_report.json |
| 3. PTQ + INT8 QAT  | <-> |                          |
+--------------------+     +--------------------------+
| 4. Edge Export     | -->  .onnx  /  INT8 .tflite  /  C byte array
+---------+----------+
          |
          v
+--------------------+
| Automated          |  Params, Flash KB, MACs, Peak SRAM Arena KB,
| Benchmarking       |  Test Accuracy (%), CPU Latency (ms)
+--------------------+
```

Each pipeline stage (`train_base`, `prune`, `retrain`, `quantize_qat`, `export_edge`) supports an `enabled: true/false` flag. When a stage is disabled or resumed, the orchestrator resolves and loads the latest upstream checkpoint from `artifacts/<experiment_name>/` so earlier stages are never needlessly recomputed.

## Directory Layout

```text
edge-compress-pipeline/
├── configs/
│   ├── imu_esp32.yaml          # Active ESP32 / TFLM IMU classification profile
│   └── gpu_sbc.yaml            # Stub profile for future edge GPU SBC targets
├── data/
│   ├── __init__.py
│   └── imu_dataset.py          # Synthetic 6-axis IMU generator + CSV/NumPy loaders
├── models/
│   ├── __init__.py
│   └── imu_net.py              # TFLM-compatible 1D-CNN + MAC & peak SRAM estimator
├── stages/
│   ├── __init__.py
│   ├── 0_train_base.py         # Baseline FP32 training
│   ├── 1_prune.py              # Physical structured channel pruning (DepGraph)
│   ├── 2_retrain.py            # Recovery fine-tuning + Knowledge Distillation
│   ├── 3_quantize_qat.py       # BN folding, MinMax/Histogram PTQ, INT8 QAT
│   └── 4_export_edge.py        # ONNX, INT8 TFLite, and ESP32 C array export
├── eval/
│   ├── __init__.py
│   └── benchmark.py            # Cross-stage accuracy, footprint, and latency report
├── utils/
│   ├── __init__.py
│   ├── artifacts.py            # Stage checkpoint & JSON metric manager
│   ├── config.py               # YAML loading & validation
│   └── reproducibility.py      # Deterministic seeding & DataLoader helpers
├── tests/
│   ├── test_config.py
│   ├── test_imu_dataset.py
│   └── test_imu_net.py
├── run_pipeline.py             # Single CLI entry point
├── pyproject.toml
└── requirements.txt
```

## Hardware Target Profiles

| Profile | Target Hardware | Runtime | Status |
| :--- | :--- | :--- | :--- |
| `configs/imu_esp32.yaml` | ESP32 (256 KB SRAM / 64 KB Arena / 256 KB Flash budget) | TFLM / ESP-DL | Active (Milestone 1+) |
| `configs/gpu_sbc.yaml` | Jetson Orin Nano (Edge GPU SBC) | TensorRT FP16/INT8 | Stub (Future Phase) |

## Quickstart

```bash
# 1. Create a Python 3.12 virtual environment and install CPU PyTorch + dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match

# 2. Run unit tests
.venv/bin/pytest -v

# 3. Inspect baseline IMUNet footprint (params, MACs, peak SRAM)
.venv/bin/python -m models.imu_net

# 4. Preview resolved pipeline execution plan without running stages
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml --dry-run
```

## Milestone Roadmap

- **`v0.1.0-foundations`**: Repository scaffolding, deterministic utilities, multi-target YAML configs, synthetic 6-axis IMU dataset (`T=128`, 5 classes + transient spikes), and TFLM-compatible `IMUNet` with MAC & peak SRAM estimator.
- **Stage 0 & Stage 1 (`feat/stage1-structured-pruning`)**: Base FP32 training and physical structured channel pruning (`torch-pruning` `DepGraph`).
- **Stage 2 (`feat/stage2-retrain-kd`)**: Post-pruning recovery fine-tuning with Knowledge Distillation.
- **Stage 3 (`feat/stage3-ptq-qat`)**: BatchNorm folding, MinMax/Histogram PTQ calibration, and INT8 QAT.
- **Stage 4 & Benchmark (`feat/stage4-export-benchmark`)**: ONNX, INT8 `.tflite`, ESP32 C byte-array (`model_data.cc`/`.h`), and cross-stage benchmarking report.
