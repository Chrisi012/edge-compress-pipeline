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
| `flash_budget_kb` | `flash_bytes` | Caps the model file, and the engine plan on GPU. ESP32 live firmware has a separate hard 256 KiB limit. |
| `sram_budget_kb` | `sram_bytes` | Estimated live buffers, scratch, resident weights where applicable, and reserved bytes |
| `arena_budget_kb` | `arena_bytes` | Peak live bytes plus available operator workspace as an arena or workspace proxy |
| `model_budget_kb` | `model_bytes` | Additional file cap. The stricter file limit applies. |
| `firmware_flash_budget_kb` | `firmware_flash_bytes` | Optional stricter ESP32 application cap. The effective limit never exceeds 262,144 bytes. A strict search requires the running image. |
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

Host-only rankings are provisional. The separate prediction file below supports legacy diagnostic rankings only. A v2 campaign already includes its own ordered predictions and rejects an additional prediction file. To score the deployed runtime, pass `--runtime-validation predictions.json --device-id DEVICE` to a sweep or configure `optimization.runtime_validation` and `optimization.device_id` for an ablation. Supply a JSON object with the following fields.

| Field | Required contents |
| --- | --- |
| `target`, `runtime`, `device_id` | Exact target profile and device used for inference |
| `batch_size`, `context` | 1 and the identical campaign context including input shape shown below |
| `split`, `split_sha256` | `val` and the sweep's `validation_sha256` or run manifest's `splits.val.sha256` |
| `records` | Array of unique `artifact_sha256` and `predictions` pairs. Each prediction list contains one integer class ID per validation sample in dataset order. |

The scorer recomputes accuracy and Macro-F1 using local labels. Missing target rows block those exports to avoid mixing host and device scores. Device identity and prediction provenance rely on the operator. Supply resource measurements separately. A new parity policy requires fresh export checks before rescoring.

## Re-score hardware results

Use **edge-p95-v2** for physical decisions. Historical v1 resource rows remain useful for provisional diagnostics only. A populated template, standalone prediction file or boot-only log cannot authorize a strict winner.

1. Package the candidate with `python -m deployment.package --config PATH --output BUNDLE --for-measurement`. This includes the complete validation split in order. Keep the bundle private if dataset terms require it. Never distribute it with Git. Record the device ID, application or engine digest, clocks, power mode and source reports.
2. Predeclare `optimization.measurement_context` with the following fields. Replace placeholders before collection. Pass the same object as JSON to the collector with the additional `input_shape` field. The optimizer independently derives [1,1,T,C] for ESP and [1,C,H,W] for vision.

```yaml
optimization:
  require_measured: true
  device_id: example-board-build-A
  measurement_context:
    protocol: edge-p95-v2
    hardware: esp32c3
    runtime_version: "1.4.4"
    precision: int8
    clocks: "<verified setting>"
    power_mode: "<verified setting>"
    campaign_id: "<unique run ID>"
    build_sha256: "<sdkconfig_sha256 from build/acceptance.json>"
```

3. Use the [live MCU collection procedure](../examples/esp32_imu/README.md#physical-validation-campaign) or [native Jetson procedure](../deployment/README.md). For Jetson use the exact CUDA device name and TensorRT version. Compute the build digest with `deployment.evidence.digest` over the planned builder dictionary using keys `version`, `workspace_limit_mib`, `tf32` (false), `fp16` (true), and `int8` (true). The runner reports this dictionary. Both collectors require the same device ID and campaign context on every graph. Rotate the campaign ID when hardware, clocks, software or protocol changes.
4. Both collectors default to `--evidence-kind unverified`. Explicitly declare `physical` only for an operator-verified device. Reports marked `estimated`, `simulated` or `unverified` cannot enter physical selection. Old reports without a declaration also fail closed. For the synthetic C3 USB protocol use the [independent offline review](C3_USB_QUALIFICATION.md#4-replay-and-decide). Its standalone campaign file cannot qualify a candidate without the original inventory and host comparison.
5. Convert reports using `python -m deployment.measurements report.json --output board-results.json`. This retains the sealed raw evidence per graph. Import replays the measurements, validates numerical gates and joins the exact binary and graph to ordered validation inputs, labels and predictions. Accuracy and Macro-F1 are recomputed locally. Conflicting contexts, duplicates or missing target evidence block strict ranking. Hashes detect drift. Operators must verify source authenticity and actual power and clock settings.

**Memory scopes.** Use the live tensor trace and its list of unknown scratch operators for estimation. The MCU cap applies to reserved arena capacity, with used bytes reported separately. The RAM check adds linked internal sections once to internal heap high water after task allocation. The latter includes stacks and queues. The arena already occupies static memory. This is a conservative high-water accounting rule, since heap-region minima need not coincide. Jetson checks the configured builder workspace ceiling separately from engine context requirements. The system-wide shared RAM sample maximum includes CPU and GPU activity. Never sum it with weights or context bytes. It is sensitive to background load and can miss short spikes. Keep continuous traces for detailed profiling.

```bash
python -m eval.pareto_sweep --config configs/imu_esp32.yaml \
  --rescore artifacts/imu_esp32_v1/pareto_sweep.json \
  --measurements board-results.json --device-id example-board-build-A \
  --require-measured
```

Set `optimization.measurements` and `optimization.device_id` for the same behavior in the single-run pipeline. Strict mode requires replayable resource and validation evidence for the same binary. A configured energy constraint additionally requires a synchronized trace. Jetson snapshots cannot supply it. Without strict mode, partial records can be combined with estimates. Unmatched measurement digests are listed and excluded. `measured_minus_estimate` compares corresponding costs where available. Application and plan sizes remain distinct from model storage. Re-scoring checks the saved validation record and binary hash, then recomputes memory and ranks without retraining. Keep the candidate directories together with the original report.

## Reports and diagnostics

Under `artifacts/<experiment>/pareto_runs/`, every search or re-score has its own `pareto_sweep.json`, `pareto_table.md`, `frontier.png` and measurement template. The experiment directory exposes the latest JSON and Markdown summaries. The plots project the full ranking onto individual axes. A point may be non-dominated in the full space even if one projection looks worse. Each training directory contains a configuration snapshot, candidate record, checkpoints, exports and per-stage reports. `hardware_report.json` includes the memory trace, checks and sources. Re-scoring preserves the original candidate directories.

With `diagnostics: true`, `quant_metrics.json` compares per-tensor and per-output-channel convolution PTQ on the same validation split. Unsupported backends report their failure reason. The production QAT path continues to use its original weight scheme. Layer diagnostics report MAE and maximum error relative to folded, retrained FP32. These errors include training drift. Saturation estimates reconstruct the pre-requantization value from dequantized operands and count rounded codes outside the representable range. Endpoint occupancy separately counts values at either boundary, including natural zeros. Compact exports replace constant weight quantizers with INT8 initializers and retain the dequantizers. The exporter checks both graphs and compares logits on three deterministic ORT probes before saving.
