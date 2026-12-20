# NVIDIA symmetric Max PTQ for EdgeVisionNet

**RC1 · opt-in · validation only.** This command starts from a trusted pruned and retrained FP32 checkpoint. It bypasses affine conversion and training. It has no test, registration, candidate-selection or deployment-publication mode. Both OSF paired-v2 studies remain **BLOCKED**.

## Isolated environment

Use Linux x86-64 or WSL2, Python 3.12 and uv 0.13.16. From the repository root, choose one fresh environment. The CUDA lock uses the PyPI CUDA 13.2 build of PyTorch 2.15.0. The optional compiled ModelOpt extension requires a compatible local CUDA toolkit. The probe used the fallback implementation with CUDA tensors.

```bash
env_dir="$HOME/.venvs/edge-modelopt-cu132"
uv venv --python 3.12 "$env_dir"
py="$env_dir/bin/python"
uv pip install --python "$py" --require-hashes -r locks/modelopt/cu132.txt
uv pip check --python "$py"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
```

For isolated CPU regression checks, use a different environment.

```bash
uv venv --python 3.12 /tmp/edge-modelopt-cpu
cpu=/tmp/edge-modelopt-cpu/bin/python
uv pip install --python "$cpu" --torch-backend cpu --require-hashes -r locks/modelopt/cpu.txt
uv pip check --python "$cpu"
"$cpu" -m pytest -q tests/test_modelopt_ptq.py
```

Both locks come from `uv pip compile locks/modelopt/requirements.in --python-version 3.12 --python-platform x86_64-unknown-linux-gnu --generate-hashes --no-annotate --no-header`. For CPU add `--torch-backend cpu -c locks/x86_64-unknown-linux-gnu.txt`. Write the selected lock with `-o`. Existing CPU locks stay independent of ModelOpt.

## Single-seed diagnostic

Use a fresh destination outside the study. Take the expected hash from the trusted producer inventory. This example pins the original seed 42 KD checkpoint from `948db76`.

```bash
"$py" -m deployment.modelopt_ptq --profile nvidia-modelopt-max \
  --config configs/research/gpu_sbc_eurosat_research.yaml \
  --checkpoint artifacts/eurosat_paired_v2_cuda/ablation_runs/seed_42/03_retrain_kd/retrained_model.pth \
  --checkpoint-sha256 c88b041c6a716f0bc1c4c77c4244d2d7c9d31059e3cca88265ed13b6b4c8f0a0 \
  --device cuda --output artifacts/native-probes/seed_42
```

The checkpoint supplies the seed and physical widths. Its producer may predate the current exporter. The command checks the trusted digest, parent lineage, upstream stage configurations, class order, normalization, sampler settings and ordered calibration/validation fingerprints. The standard vision loader reconstructs the split. Only calibration tensors enter Max observers. Validation tensors and two deterministic edge probes enter parity checks. Only labeled validation rows contribute to task metrics.

Following the [NVIDIA CNN example](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/cnn_qat), the profile applies `INT8_DEFAULT_CFG` to an evaluation copy with Conv+BN folded. It uses signed symmetric per-tensor activation scales and axis-0 weight scales for each output channel. The native reference runs with TF32 disabled. Export uses a separate CPU copy, static batch one, opset 17 and `dynamo=False` because direct CUDA tracing crashed in the feasibility environment.

The CLI reports the SHA-256 of `manifest.json`. Keep that digest independently and use `deployment.modelopt_ptq.verify_inventory(directory, digest)` before reuse. The manifest binds the parent, probes, environment, graph, scales, gates and comparisons. A successful transaction publishes only `modelopt_max_qdq.onnx` and the manifest in one directory rename. Classification rejection reports diagnostics and exits 2 without publishing a graph. Existing directories are never reused.

## Three distinct questions

1. **Serialization.** Compare native ModelOpt logits with the serialized graph through the shared single-threaded ORT CPU BASIC session. Apply the profile's existing floating-output classification guards, including 99.9% agreement for EuroSAT. Report raw maximum, mean, P95/P99, relative L1 and edge errors. The floating classifier has no output step.
2. **Task preservation.** Compare both native and serialized predictions separately with the same FP32 parent. EuroSAT requires at least 99% agreement and at most 0.5 pp loss in either accuracy or Macro-F1. Each seed stands alone.
3. **Historical affine conversion.** The original eager INT8 conversion limits of 12.75 maximum and 2.55 mean eager steps, and the 2.5 graph-step serialization limit, remain exclusive to the existing paths. Affine MinMax serves as an independent comparator here. Its output scale cannot qualify a native floating head.

**Proposed future numerical contract.** Before another study, freeze the runtime versions, graph transformations, class order, sample IDs and a set of independent calibration-only controls. Derive and register absolute maximum, P99 and mean logit limits from a documented numerical error budget for those controls, including bias requantization and pooling. Require finite outputs, compliance with all three limits per seed, the maximum bound on both edge probes, and the classification and task checks above. Confirm on untouched data before making claims. No numerical limits were fitted to the validation table below. Until approval, every native inventory records `floating_output_contract=pending` and `deployment_qualified=false`.

## Historical feasibility evidence

These are descriptive validation results from the earlier RTX 3050 probe, using 1,350 calibration and 2,700 validation images per seed. The source report `EuroSAT-ModelOpt-PTQ-probe.json` has SHA-256 `fc4116f57ad7c6452a82f268d3a3bd69038a61441910de845777bb001274b1f4`. Its checkpoint source was `948db76`. The table shows accuracy / Macro-F1 in percent. The last three columns compare ModelOpt with ORT, with absolute error in logit units.

| Seed | KD FP32 | FBGEMM MinMax | Native Max | ORT BASIC | Disagreements | Max | Mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 90.667 / 90.260 | 90.222 / 89.827 | 90.370 / 89.963 | 90.333 / 89.927 | 1 | 0.09441 | 0.01302 |
| 123 | 91.815 / 91.449 | 91.333 / 90.975 | 91.963 / 91.596 | 92.037 / 91.680 | 3 | 0.15343 | 0.01481 |
| 456 | 91.778 / 91.428 | 91.630 / 91.283 | 91.741 / 91.407 | 91.704 / 91.373 | 3 | 0.10935 | 0.01438 |
| 789 | 91.037 / 90.700 | 90.667 / 90.277 | 90.815 / 90.451 | 90.778 / 90.412 | 1 | 0.14990 | 0.01533 |
| 999 | 90.481 / 90.065 | 88.815 / 88.443 | 90.333 / 89.937 | 90.296 / 89.896 | 3 | 0.12784 | 0.01463 |

Only seed 42 was replayed for implementation verification. Its graph SHA-256 matched the earlier probe, `72fd5e73761e51e32c219f7ecc5cd112532461d27fa6b470eb2929b2fc2ecd97`. Under the current diagnostic agreement guard, three disagreements give 99.8889%, so the recorded observations for 123, 456 and 999 would fail. Pooling seeds would hide these failures.

ORT BASIC introduced INT32 convolution bias grids. Replaying only that bias change with optimizations disabled reproduced BASIC logits in the original investigation. CI checks the mechanism on synthetic data. Disabling optimization is a diagnostic control only. The graph retains FP32 initializers. The RTX TensorRT inspection found FP32 pooling and unresolved classifier precision. Compact storage, strict INT8 execution and Jetson acceptance remain unverified.
