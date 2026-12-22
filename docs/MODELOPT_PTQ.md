# NVIDIA symmetric Max PTQ for EdgeVisionNet

**v1.0.0 (opt-in diagnostic) · validation only.** This command starts from a trusted pruned and retrained FP32 checkpoint. It bypasses affine conversion and training. It has no test, registration, candidate-selection or deployment-publication mode. Both OSF paired-v2 studies remain **BLOCKED**.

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

The CLI reports the SHA-256 of `manifest.json`. Keep that digest independently and use `deployment.modelopt_ptq.verify_inventory(directory, digest)` before reuse. The manifest binds the parent, probes, environment, graph, scales, gates and comparisons. By default a successful transaction publishes only `modelopt_max_qdq.onnx` and the manifest in one directory rename. Classification rejection reports diagnostics and exits 2 without publishing a graph. Existing directories are never reused.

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

Before the bias fix, replaying all five seeds at `466e2c5` reproduced the original graph hashes and disagreement counts. Three disagreements give 99.8889%, so 123, 456 and 999 failed the 99.9% diagnostic agreement guard. Pooling seeds would hide these failures.

ORT BASIC introduced INT32 convolution bias grids. Replaying only that bias change with optimizations disabled reproduced BASIC logits in the original investigation. CI checks the mechanism on synthetic data. Disabling optimization is a diagnostic control only. The graph retains FP32 initializers. The RTX TensorRT inspection found FP32 pooling and unresolved classifier precision. Compact storage, strict INT8 execution and Jetson acceptance remain unverified.

## Corrected bias export and five-seed validation replay

ModelOpt applies a floating bias after convolution on dequantized operands. ORT 1.32.0 BASIC can replace a constant Conv bias with the nearest INT32 code on the input-scale × per-channel weight-scale grid. Pre-rounding the export bias alone reproduced the same three disagreements on seed 123. A second diagnostic preserved the discarded fraction through an extra addition and restored all three decisions.

The exporter now expresses the same operation as a two-input Conv followed by a single channel-wise FP32 Add before activation. It reshapes the original bias to `[1,C,1,1]` without changing any value. The native reference and all Q/DQ scales stay unchanged. The PR #19 accumulator projection records the maximum per-layer rounding error in the manifest for diagnosis only. A two-channel CPU regression reproduces the class reversal and its correction with BASIC enabled in both sessions.

The replay at `dfa8b36` reused the original FP32 parents and verified calibration and validation fingerprints. Native CUDA ModelOpt 0.49.0 used the fallback implementation with TF32 off. The new graph ran independently through the single-threaded ORT CPU BASIC session and strongly typed TensorRT 10.13.3.9 on an RTX 3050 Laptop GPU. Each TensorRT build used the published graph digest, batch one, TF32 off and a 512 MiB workspace. The analysis compared all three pairs directly against the same ordered validation rows, including a check against saved pre-fix native logits.

Each error cell gives maximum / mean absolute logit difference. Each runtime produced the same corrected accuracy / Macro-F1 in percent. All three pairwise comparisons had **zero top-1 disagreements for each seed**.

| Seed | Native vs ORT | Native vs TensorRT | ORT vs TensorRT | Accuracy / Macro-F1 |
|---:|---:|---:|---:|---:|
| 42 | 0.038767 / 0.00004653 | 0.022730 / 0.00003519 | 0.038768 / 0.00003883 | 90.3704 / 89.9633 |
| 123 | 0.033216 / 0.00004184 | 0.033216 / 0.00004840 | 0.030026 / 0.00002686 | 91.9630 / 91.5963 |
| 456 | 0.046516 / 0.00017301 | 0.035249 / 0.00012125 | 0.046516 / 0.00016042 | 91.7407 / 91.4066 |
| 789 | 0.029687 / 0.00006275 | 0.032587 / 0.00007332 | 0.032588 / 0.00008997 | 90.8148 / 90.4509 |
| 999 | 0.049733 / 0.00016611 | 0.049734 / 0.00013510 | 0.036349 / 0.00009282 | 90.3333 / 89.9372 |

Across 13,500 seed-image comparisons, native-to-ORT disagreements fell from 11 to 0 and mean absolute error from 0.01443412 to 0.00009805. The worst FP32-relative accuracy and Macro-F1 losses were 0.2963 and 0.2968 pp. These are repeated observations on the same 2,700 validation images. Nonzero logit errors remain. Numerical qualification is pending a prospective contract. All five engine inspections still showed FP32 global pooling and unresolved classifier coverage. Both OSF outcomes remain BLOCKED.

## TensorRT layout investigation from `04063e3`

Add `--tensorrt-layout` to the single-seed command with a fresh output directory. This also stages `modelopt_trt_qdq.onnx`. Publication requires exact finite ORT agreement with the canonical graph on every validation logit and both edge probes. The original native-to-graph and FP32 checks run first. The model still has FP32 initializers.

The global mean produces a single spatial cell. Scalar activation Q/DQ commutes with flattening this cell. A 1×1 projection there computes the same dot products as the output-major Gemm. Only the dimensions of the weights and bias change. All classifier scales remain on axis zero, the FP32 bias stays a separate Add and Flatten moves after the classifier. The PR #21 block bias path, parameters, pooling operation and MAC count are unchanged.

On seed 42, replacing global pooling with a fixed 4×4 average alone retained FP32 pool I/O. Moving classifier Q/DQ before Flatten with that fixed pool and retaining Gemm also retained FP32 pool I/O. Both global and fixed averages showed INT8 pool I/O with the 1×1 projection. This implicates the downstream layout on this builder. It does not establish a universal TensorRT restriction. The companion keeps the original global average.

### Reproduce the host diagnostic

Use the TensorRT environment with CUDA Python bindings and the same ORT CPU version. Supply the ordered, standardized FP32 NCHW validation rows from `validation_probes` as a private NumPy array, excluding the two synthetic probes. The diagnostic checks the pinned manifest, both graph hashes, validation bytes and exact ORT output digest before building.

```bash
python -m deployment.modelopt_inspection "$export_dir" \
  --manifest-sha256 "$manifest_sha256" --validation-npy "$validation_npy" > "$fresh_report"
```

The JSON records the device, plan digest, detailed inspector records, fusion ownership and operand types separately from strict format status. Missing or duplicate owners, unexpected fusions and unresolved operand types require review. The report cannot enter deployment selection.

### Paired RTX 3050 Laptop GPU observations

WSL2, CUDA ModelOpt 0.49.0 with the extension fallback, ORT CPU BASIC and strongly typed TensorRT 10.13.3.9, batch one, TF32 off, 512 MiB workspace. The replay used the five pinned KD checkpoints, 1,350 calibration rows and the same 2,700 validation rows per seed. The two ORT layouts matched exactly on 2,702 probes per seed. TensorRT comparisons below cover validation only. Each cell reports maximum absolute logit difference for this build.

| Seed | ORT vs original TRT | ORT vs companion TRT | Original vs companion TRT | Native vs companion TRT |
|---:|---:|---:|---:|---:|
| 42 | 0.03876781 | 0.03876734 | 0.00000191 | 0.02273035 |
| 123 | 0.03002644 | 0.03002739 | 0.00000191 | 0.03321552 |
| 456 | 0.04651642 | 0.04651546 | 0.00000191 | 0.03524852 |
| 789 | 0.03258801 | 0.03258801 | 0.00000191 | 0.03258705 |
| 999 | 0.03634930 | 0.03634930 | 0.00000191 | 0.04973364 |

Every listed pair had zero top-1 disagreements per seed. Originally the inspector showed FP32 pool I/O, an opaque Gemm weight and two owners of the Gemm tag. In all five companion builds the inspector reconciled 16/16 tags including Flatten. Pool I/O and classifier input and weights were INT8. All five biases and the final logits were FP32. These observations identify operand formats only. Accumulator precision, strict INT8, numerical acceptance and Jetson qualification remain unverified. This path remains diagnostic-only in v1.0.0 (strict qualification deferred to v1.1.0+), and both registered OSF BLOCKED outcomes stand.

### Seed-42 host and emulated ARM64 reproduction from 21a6848

These independent reruns used source commit `21a684828a9e8fc522ad88a0582f2d89da82a7df` without retraining, held-out scoring, or modifying thresholds. Raw evidence archives remain private outside Git.

#### RTX 3050 seed-42 reproduction

Host GPU diagnostic only (non-Jetson), private archive `rtx3050-seed42-D2dQVlFG` (`SHA256SUMS` digest `91fb9298f9f24c8facac1f6612ec6631855f45c2fa71a61898bd8d928ddb33a3`). Verification confirmed `source_sha256` `3573f1e6d0fc1e3335652f31a363f9dc916fe49cb644e973bdff4a459840a0b4` and `locks/modelopt/cu132.txt` SHA-256 `f03172cf93ced8e1aa574f7125b129768ddc3ff144d5d846efcace8075a6338f` against `21a6848`.

- **Inputs.** Pinned seed-42 KD FP32 parent `retrained_model.pth` (`c88b041c6a716f0bc1c4c77c4244d2d7c9d31059e3cca88265ed13b6b4c8f0a0`), 1,350 calibration rows (`2daaa3b186faf52166fcc88b424edca557a15b3668854c689ac6011852322e5c`), and 2,700 validation rows (`66c2a20242f15151077ea12c056861b59f7519ded00e8b4fdbbab4204ce1d296`; raw float32 array bytes `d50743cc105ff061c0622b11cc018dc5fd9bf01e78b8c6a337bfdaa04b90e233`).
- **Environment.** NVIDIA GeForce RTX 3050 6GB Laptop GPU, PyTorch `2.15.0+cu132`, `nvidia-modelopt==0.49.0` (extension fallback, TF32 off), ONNX `1.23.2`, ORT `1.32.0` (`CPUExecutionProvider/ORT_ENABLE_BASIC/1`), NumPy `2.5.5`, and TensorRT `10.13.3.9` (`strongly_typed=true`, `tf32=false`, 512 MiB workspace, batch 1).
- **Verified digests.** `manifest.json` `b88d6a85958112c348e9112f2f82d5c7c292026d03d1b24422f37d2cbe13c0c9`, `modelopt_max_qdq.onnx` `21a2a93fa92f3e31f7968cc8e94ab34947af75d8bc7465e5ae5abcfc864a06ea` (408,784 B), `modelopt_trt_qdq.onnx` `e2ed2bec1fb3c173fde0d568b27185f74847bfd6d462632c298ef50b12baeec1` (408,774 B), TensorRT plan `7809d0239450e89bc950c5641664529a0c94663c9a7ff21ae60f275adb67fa5b`, and validation ORT logits `1782eb6769379b32c8d92f3e57abb6d9f4de8b19da6ec0fa52da593000135404` (bit-exact across both graphs on all 2,700 validation rows; 2,702 probes including two edge probes).
- **Validation metrics (2,700 rows).** FP32 parent scored `90.6667%` accuracy / `90.2601%` Macro-F1. Native ModelOpt and both ORT graphs scored `90.3704%` accuracy (`-0.2963 pp`) / `89.9633%` Macro-F1 (`-0.2968 pp`), `99.2222%` top-1 agreement vs FP32 (21 disagreements; 13 reference-only, 5 candidate-only). Native vs ORT had `0/2,700` disagreements (`100.0%`), max abs diff `0.03876734`, mean `4.653178e-5`, P95 `9.536743e-7`, P99 `1.907349e-6`, and edge max `3.814697e-6`. ORT vs companion TensorRT had `0/2,700` disagreements, max abs diff `0.03876734`, and mean `4.177305e-5`.
- **Inspection and qualification status.** All 16/16 expected ONNX tags reconciled; `/global_pool/GlobalAveragePool` ran `Int8 -> Int8` (`matched`), and all convolution and classifier inputs and weights were `Int8`. All five biases and the classifier/flatten outputs remain `Float`, accumulator precision is unverified, and the report records `verified_formats=false`, `deployment_qualified=false`, and `floating_output_contract=pending`. Strict INT8 qualification, floating-output numerical qualification, and physical Jetson acceptance remain pending. This path remains diagnostic-only in v1.0.0 (strict qualification deferred to v1.1.0+), and both registered OSF paired-v2 studies remain **BLOCKED**.

#### Simulated ARM64 Ubuntu 24.04.5 CPU replay

**Evidence kind: simulated** (never physical ARM64 or Jetson evidence). Private archive `arm64-qualification-1AteXZwH` (`SHA256SUMS` digest `61e3e3686784a4f5d196b5b48f9f7af414ad3328c897089b50ed06f05bd61558`), executed from source commit `21a684828a9e8fc522ad88a0582f2d89da82a7df` under `qemu-aarch64` `10.2.1` (Debian `1:10.2.1+ds-1ubuntu3.4`, binary SHA-256 `d1e62de58bc53965da495299ed52788620f23850e59b4dfdc0fd7371d51d601a`) with the Ubuntu `24.04.5` ARM64 base rootfs (`a91d5a93010193712d346d761372b7c9db6dfcf093893161c64ca107f05914f2`), Python `3.12.3`, and pinned offline `aarch64` wheels (`onnxruntime==1.32.0`, `numpy==2.5.5`, `flatbuffers==26.12.11`, `protobuf==7.37.0`, `sympy==1.14.0`, `mpmath==1.3.0`, `packaging==26.4`).

The replay loaded the bit-identical RTX 3050 graphs above and 32 evenly spaced validation probes (`np.linspace(0, 2699, 32, dtype=int)`, bit-exact slice of `validation.npy`) with batch size 1, single-threaded `CPUExecutionProvider`, and `ORT_ENABLE_BASIC`, compared against x86-64 host ORT `1.32.0`:

| Graph | Class agreement | Max abs diff | Mean abs diff | Exact equal |
|---|---:|---:|---:|---|
| `modelopt_max_qdq.onnx` | 32/32 | `3.814697265625e-6` | `6.345799192786217e-7` | `false` |
| `modelopt_trt_qdq.onnx` | 32/32 | `3.814697265625e-6` | `6.345799192786217e-7` | `false` |

The two graphs matched each other bit-for-bit within each architecture. `qemu-aarch64` emitted ORT `cpuinfo` parse/vendor warnings. This emulated CPU-only check covers 32 probes rather than the full 2,700-row validation split and provides no GPU, TensorRT, latency, memory, thermal, or energy qualification for Jetson.

#### Reproducibility instructions

Keep archives, extracted validation arrays, and raw reports outside Git:

```bash
# 1. Host RTX 3050 seed-42 export + TensorRT inspection (fresh output dir)
"$py" -m deployment.modelopt_ptq --profile nvidia-modelopt-max \
  --tensorrt-layout \
  --config configs/research/gpu_sbc_eurosat_research.yaml \
  --checkpoint "$seed42_retrained_pth" \
  --checkpoint-sha256 c88b041c6a716f0bc1c4c77c4244d2d7c9d31059e3cca88265ed13b6b4c8f0a0 \
  --device cuda --output "$export_dir"
python -m deployment.modelopt_inspection "$export_dir" \
  --manifest-sha256 "$manifest_sha256" --validation-npy "$validation_npy" > "$fresh_report"

# 2. Verify private inventories and replay 32 probes on x86-64 host and QEMU ARM64
(cd "$rtx_dir" && sha256sum -c SHA256SUMS)
(cd "$arm_dir" && sha256sum -c SHA256SUMS)
(cd "$arm_dir/replay" && sha256sum -c INPUTS.sha256)
# Build probes with np.linspace(0, 2699, 32, dtype=int) from validation.npy.
# Run replay.py with ORT_ENABLE_BASIC, intra_op=1, inter_op=1, CPUExecutionProvider
# on host x86-64 and inside the pinned Ubuntu 24.04.5 ARM64 rootfs via qemu-aarch64
# using the offline aarch64 wheelhouse, then record evidence_kind="simulated".
```

### Prospective floating-output proposal, pending approval

Freeze the three pairwise comparisons between native, ORT and TensorRT before a new confirmation run. For each class j, define a reference sensitivity `B_j = s_x × sum_i abs(W_dq[j,i])`, where `s_x` is the classifier input scale and `W_dq` is its dequantized weight matrix. This bounds the effect of at most one input code per feature by the triangle inequality. It is a proposed ceiling, not a proof of upstream error or an output quantization step.

1. On independent calibration controls, measure the per-row maximum across classes of `abs(delta_j) / B_j`. Require exact agreement for zero-sensitivity classes. Reject nonfinite values. Register per-pair mean and nearest-rank P99 ceilings from the worst corresponding control statistics across predeclared builds, with a hard maximum of one on every row including edge probes. If controls exceed the maximum, investigate before registration.
2. Require those bounds per seed on untouched confirmation data. Reject any winner change when its reference margin over the new winner exceeds the sum of their two class bounds. Keep the 99.9% serialization agreement floor and the separate FP32 task checks above. Report disagreements by class, absolute errors and calibration ranges.
3. Freeze data identities, builds, graph hashes and limits externally before confirmation. The table above is exploratory and cannot set or satisfy these future limits. No threshold or qualification flag changes here.
