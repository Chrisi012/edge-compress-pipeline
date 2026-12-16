# edge-compress-pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A modular, reproducible PyTorch repository implementing an end-to-end Edge AI model compression and deployment workflow for resource-constrained microcontrollers (ESP32 / TFLM / ESP-DL) and future edge GPU SBCs.

## Workflow Overview

![Workflow Overview](docs/assets/workflow_overview.jpeg)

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
│   ├── benchmark.py            # Cross-stage accuracy, footprint, and latency report
│   └── pareto_sweep.py         # Automated pruning & quantization Pareto stress-test
├── utils/
│   ├── __init__.py
│   ├── artifacts.py            # Stage checkpoint & JSON metric manager
│   ├── config.py               # YAML loading & validation
│   ├── reproducibility.py      # Deterministic seeding & DataLoader helpers
│   └── training.py             # Shared device, evaluation, and checkpoint loaders
├── tests/
│   ├── test_config.py
│   ├── test_imu_dataset.py
│   ├── test_imu_net.py
│   ├── test_pareto_sweep.py
│   ├── test_stage0_base.py
│   ├── test_stage1_2_prune_retrain.py
│   └── test_stage3_4_benchmark.py
├── run_pipeline.py             # Single CLI entry point
├── pyproject.toml
└── requirements.txt
```

## Compression Stress-Test (Pareto Frontier)

![Pareto Frontier](docs/assets/pareto_frontier.png)

Automated sweep across structured pruning ratios `0.50 -> 0.85` (`round_to=2`, `min_channels=4` floor guard) on `configs/imu_esp32.yaml`, reusing `base_fp32.pth` and executing Stages 1 → 2 (KD) → 3 (PTQ + INT8 QAT) → 4 (Export):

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

## Hardware Target Profiles

| Profile | Target Hardware | Runtime | Status |
| :--- | :--- | :--- | :--- |
| `configs/imu_esp32.yaml` | ESP32 (256 KB SRAM / 64 KB Arena / 256 KB Flash budget) | TFLM / ESP-DL | Active |
| `configs/gpu_sbc.yaml` | Jetson Orin Nano (Edge GPU SBC) | TensorRT FP16/INT8 | Stub (Future Phase) |

## Quickstart

```bash
# 1. Create a Python 3.12 virtual environment and install CPU PyTorch + dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match

# 2. Run unit & integration tests
.venv/bin/pytest -v

# 3. Inspect baseline IMUNet footprint (params, MACs, peak SRAM)
.venv/bin/python -m models.imu_net

# 4. Run full ESP32 compression & export pipeline
.venv/bin/python run_pipeline.py --config configs/imu_esp32.yaml

# 5. Run automated Pareto pruning & quantization stress-test sweep
.venv/bin/python -m eval.pareto_sweep --config configs/imu_esp32.yaml
```

## Milestone Roadmap

- **`v0.1.0-foundations`**: Repository scaffolding, deterministic utilities, multi-target YAML configs, synthetic 6-axis IMU dataset (`T=128`, 5 classes + transient spikes), and TFLM-compatible `IMUNet` with MAC & peak SRAM estimator.
- **`v0.2.0-esp32-pipeline`**: End-to-end compression workflow (Stage 0 FP32 baseline, Stage 1 DepGraph structured pruning, Stage 2 KD recovery, Stage 3 BN-folded PTQ + INT8 QAT, Stage 4 ONNX/TFLite/C-array export, and automated cross-stage benchmarking).
- **`v0.3.0-pareto-sweep`**: Automated pruning/quantization Pareto stress-test sweep (`0.50`–`0.85`), `min_channels` safety guard, and 2-panel Pareto frontier visualization.

## License

This project is released under the MIT License — see [LICENSE](LICENSE) for full details.
