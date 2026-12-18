# Selecting a deployable model

Run the search from the repository root with the usual dependencies. Linux includes LiteRT for ESP32 validation. The experiment name controls the artifact namespace. Each invocation creates a distinct run directory.

```bash
python -m eval.pareto_sweep --config configs/imu_esp32.yaml --ratios .50 .70 .80 .85
python -m eval.pareto_sweep --config configs/gpu_sbc.yaml --ratios .50 .70 .80 .85
```

The sweep verifies a pre-existing baseline against the dataset and training configuration or trains a private baseline once. Each ratio starts from the same weights and uses the same split, sampler order and training seeds. The default alignment and channel floor come from the pruning configuration. Use `--round-to` and `--min-channels` to override them. Distinct ratios such as .501 and .504 have separate directories even when pruning yields the same geometry. Duplicate ratios are rejected.

## Selection rule

1. Stage 4 identifies the deployment artifact by SHA-256. The search evaluates the **validation** split on that binary with LiteRT or ONNX Runtime CPU. With LiteRT unavailable it reports `eager_int8_proxy` and uses PyTorch INT8. The baseline is a reference. Only exported candidates can win.
2. Enforce every configured limit on unrounded values. Missing evidence for a limit or a requested objective blocks the candidate. A measurement takes precedence over a cost estimate. CPU benchmark timing never fills a target latency field.
3. Maximize the validation metric and minimize all configured costs. A candidate dominates another if it is at least as good in every objective and strictly better in one. Remove each non-dominated front in turn. Identical vectors share a rank.
4. Choose the highest validation score in the first eligible front. Break ties by the ordered list of minimized costs, then by candidate ID. Inspect `selection.fronts` for alternative trade-offs. Rejected candidates retain reasons and have no rank.

The search never evaluates the test loader. It uses a validation sample for firmware parity and records the split in `export_metrics.json`. Checkpoint provenance still fingerprints all partitions, including the held-out data. Use the ordinary pipeline for final test reporting after fixing the configuration. The cross-stage benchmark and ablation tables are separate from optimization.

## Limits and resource evidence

Add limits to the existing `target` mapping. The first three are required in all profiles. The remaining limits are optional. The sweep accepts matching CLI overrides such as `--mac-budget 100000` and `--latency-budget-ms 5`.

| Target setting | Objective / measurement key | Default evidence |
| --- | --- | --- |
| `flash_budget_kb` | `flash_bytes` | Always caps the model file. Also caps the complete firmware image or engine plan when measured. |
| `sram_budget_kb` | `sram_bytes` | Estimated live buffers, scratch, resident weights where applicable, and reserved bytes |
| `arena_budget_kb` | `arena_bytes` | Peak live bytes plus available operator workspace as an arena or workspace proxy |
| `model_budget_kb` | `model_bytes` | Additional file cap. The stricter file limit applies. |
| `firmware_flash_budget_kb` | `firmware_flash_bytes` | ESP32 application size from telemetry. Missing evidence blocks selection. |
| `mac_budget` | `macs` | Structural convolution and classifier MACs per input |
| `latency_budget_ms` | `latency_ms` | Unknown unless measured or a throughput parameter is supplied |
| `energy_budget_mj` | `energy_mj` | Unknown unless measured or a per-MAC cost is supplied |

All `_kb` limits use 1,024 bytes. Configuration limits are inclusive. Example search settings for an ESP32 profile follow.

```yaml
optimization:
  deployment: tflite
  metric: macro_f1
  objectives: [macs, flash_bytes, sram_bytes, latency_ms]
  reserved_sram_bytes: 8192
  workspace_bytes: {CONV_2D: 1024}
  require_measured: true
  diagnostics: true
```

The memory values above illustrate the format. Replace them with board-specific allowances. The default metric is `accuracy`. Vision deployment choices are `qdq`, `trt_qdq`, `compact_qdq` and `compact_trt_qdq`. Signed profiles need `export_tensorrt_qdq: true`. The shipped vision profiles search the compact signed graph. Its ORT result is a CPU verification of the graph. TensorRT engine construction, accuracy, engine size and execution still require a device.

- **Storage.** The structural weight estimate counts INT8 kernels and INT32 folded biases. The deployment file includes metadata. The FP32 checkpoint, deployment file and final firmware image or engine can differ substantially.
- **Memory.** The structural profiler retains the adjacent-buffer baseline. The deployment profiler follows TFLite operator order or the shape-inferred ONNX graph. It allocates outputs before releasing last-use inputs, keeps graph outputs live, accounts for real element widths and includes padding, datatype transitions and materialized weight conversions. Static constants stay outside the live set. Views are conservatively counted as copies. Per-op scratch is added only while that op executes. Keys are exact graph op names, such as `CONV_2D` or `Conv`. Unknown workspace is listed explicitly and contributes zero to the estimate.
- **Runtime.** SRAM projections add any `reserved_sram_bytes` and, on GPU/SBC, folded INT8 resident weights. If only arena usage is measured, ESP32 substitutes that arena and GPU/SBC adds the measured workspace to live intermediates. A total SRAM measurement supersedes the projection. Actual fusion, workspace sharing, allocation, fragmentation and runtime overhead can change the peak in either direction.
- **Optional cost models.** Set `optimization.macs_per_ms` for MACs divided by throughput or `optimization.energy_nj_per_mac` for MACs times nJ/MAC divided by one million. These simple estimates omit fixed overhead, memory traffic and operator-specific variation. Neither parameter ships with a fabricated board value.

| Status | Meaning |
| --- | --- |
| `estimated_feasible` | All checks pass with at least one estimate or file-size proxy. |
| `measured_feasible` | Every required physical resource has a matching supplied measurement and passes. MACs remain structural. |
| `unverified` | Required evidence is missing, including estimates disallowed by strict mode. |
| `infeasible` | At least one value exceeds its limit. |

Both CLIs return exit code 2 when a deployment check fails or the sweep cannot select a candidate. Reports are retained for diagnosis. A sweep continues past rejected candidates.

For ranking, the legacy `flash_bytes` objective means `model_bytes` across all candidates. Use `firmware_flash_bytes` explicitly to rank measured firmware sizes. Checkpoint sizes are for storage accounting. Only structural weight bytes enter weight compression ratios.

## Runtime validation

Host-only rankings are provisional, even with target latency telemetry. To score the deployed runtime, pass `--runtime-validation predictions.json --device-id DEVICE` to a sweep or configure `optimization.runtime_validation` and `optimization.device_id` for an ablation. Supply a JSON object with the following fields.

| Field | Required contents |
| --- | --- |
| `target`, `runtime`, `device_id` | Exact target profile and device used for inference |
| `batch_size`, `context` | 1 and the identical campaign context including input shape shown below |
| `split`, `split_sha256` | `val` and the sweep's `validation_sha256` or run manifest's `splits.val.sha256` |
| `records` | Array of unique `artifact_sha256` and `predictions` pairs. Each prediction list contains one integer class ID per validation sample in dataset order. |

The scorer recomputes accuracy and Macro-F1 using local labels. Missing target rows block those exports to avoid mixing host and device scores. Device identity and prediction provenance rely on the operator. Supply resource measurements separately. A new parity policy requires fresh export checks before rescoring.

## Re-score hardware results

Predeclare `optimization.measurement_context` in the YAML used for collection and rescoring. Copy the seven string fields from the example `context` below, omitting `input_shape`. The pipeline derives the batch-one input layout from the dataset ([1,1,T,C] for TFLM or [1,C,H,W] for TensorRT). Use `esp32`, `esp32c3` or the exact Jetson CUDA device name and record the actual build or TensorRT version. Rotate `campaign_id` on any hardware, software, workload, protocol or environment change. Never backfill missing historical context.

Pass the complete context object including `input_shape` as `--context context.json` to the telemetry or INT8 engine runner. Use `--device-id` consistently. The `edge-p95-v1` protocol uses batch-one warm inference P95, five warmups for the firmware and ten for TensorRT. Retain the full report including run count, other percentiles, precision and parity. Convert matching reports with `python -m deployment.measurements report.json --output board-results.json`. Only matching INT8 records qualify. The operator must verify declared clocks, power mode, build and source logs. Campaign IDs provide explicit invalidation, without cryptographic attestation or automatic expiry.

Each search writes `measurement_template.json` with the target, runtime, batch size and unique artifact digests. Copy it, set a specific `device_id`, remove unmeasured records and add positive numeric fields from the board. The following fixture illustrates the schema only.

```json
{
  "target": "esp32",
  "runtime": "tflm",
  "device_id": "example-board-build-A",
  "batch_size": 1,
  "context": {
    "hardware": "esp32",
    "runtime_version": "example-tflm-build-A",
    "precision": "int8",
    "input_shape": [1, 1, 128, 6],
    "power_mode": "example-fixed",
    "clocks": "example-160MHz",
    "protocol": "edge-p95-v1",
    "campaign_id": "example-run-01"
  },
  "records": [
    {
      "artifact_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "flash_bytes": 16000,
      "sram_bytes": 32000,
      "arena_bytes": 16000,
      "latency_ms": 4.1,
      "energy_mj": 0.8
    }
  ]
}
```

Use a consistent measurement protocol for all candidates. For example, record warm p95 latency per inference, peak total memory and integrated energy per input. Identify the board, firmware or engine build, clock and power mode in the device identifier. Supply the digest of the exported input binary used to build the deployment. The importer validates identity, field types, digest uniqueness and bounds. It cannot certify the origin of supplied measurements.

```bash
python -m eval.pareto_sweep --config configs/imu_esp32.yaml \
  --rescore artifacts/imu_esp32_v1/pareto_sweep.json \
  --measurements board-results.json --device-id example-board-build-A \
  --latency-budget-ms 5 --energy-budget-mj 1 --require-measured
```

Set `optimization.measurements` and `optimization.device_id` for the same behavior in the single-run pipeline. Strict mode requires measurements for all required physical fields, including file storage, total SRAM and arena. Without strict mode, partial records can be combined with estimates. Unmatched measurement digests are listed and excluded. `measured_minus_estimate` compares corresponding costs where available. Application and plan sizes remain distinct from model storage. Re-scoring checks the saved validation record and binary hash, then recomputes memory and ranks without retraining. Keep the candidate directories together with the original report.

## Reports and diagnostics

Under `artifacts/<experiment>/pareto_runs/`, every search or re-score has its own `pareto_sweep.json`, `pareto_table.md`, `frontier.png` and measurement template. The experiment directory exposes the latest JSON and Markdown summaries. The plots project the full ranking onto individual axes. A point may be non-dominated in the full space even if one projection looks worse. Each training directory contains a configuration snapshot, candidate record, checkpoints, exports and per-stage reports. `hardware_report.json` includes the memory trace, checks and sources. Re-scoring preserves the original candidate directories.

With `diagnostics: true`, `quant_metrics.json` compares per-tensor and per-output-channel convolution PTQ on the same validation split. Unsupported backends report their failure reason. The production QAT path continues to use its original weight scheme. Layer diagnostics report MAE and maximum error relative to folded, retrained FP32. These errors include training drift. Saturation estimates reconstruct the pre-requantization value from dequantized operands and count rounded codes outside the representable range. Endpoint occupancy separately counts values at either boundary, including natural zeros. Compact exports replace constant weight quantizers with INT8 initializers and retain the dequantizers. The exporter checks both graphs and compares logits on three deterministic ORT probes before saving.
