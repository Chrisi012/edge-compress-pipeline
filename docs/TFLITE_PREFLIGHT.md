# Hardware preflight for external INT8 TFLite models

Run in the [repository environment](../README.md#quickstart) from the checkout root. The command inspects one model snapshot and passes only [checked graph metadata](TFLITE_INSPECTION.md) to [tensor liveness analysis](../models/liveness.py). It accepts no prior inspection report, executes no model and creates no firmware.

```bash
python -m deployment.preflight_tflite network.tflite --target esp32
python -m deployment.preflight_tflite network.tflite --target esp32c3 -o c3.json
```

Omit `-o` for JSON on stdout. Output files must be new.

| Exit | Status | Decision |
|---|---|---|
| 1 | Invalid input | A malformed model has structural status `invalid` and overall status `unsupported`. File and allowance errors go to stderr. |
| 2 | `unsupported` | Structure, reviewed runtime signature or existing resolver fails. |
| 3 | `estimated_budget_excess` | At least one known subtotal already exceeds a limit, even if other terms are unknown. |
| 4 | `unverified` | The available estimates cannot close all resource checks. Expected without overhead estimates. |
| 0 | `estimated_fit` | All checks fit under the supplied assumptions. No physical qualification. |

## Target profiles 1.0

Both [profiles](../deployment/tflm_profiles.py) use ESP-IDF 5.3.2, esp-tflite-micro 1.4.4 and ESP-NN 1.6.0 with batch-one INT8 I/O. The CLI checks the component lock digest before reporting.

| Target | Build assumption | INT8 Conv2D transient scratch |
|---|---|---|
| [esp32](../examples/esp32_imu/locks/esp32.lock) | Xtensa, optimized ESP-NN with MAC16 | Unknown. Dispatch depends on window geometry, including stride and padding outside inspection schema 1.0. [MAC16 numerical parity remains unresolved](TECHNICAL_REFERENCE.md#v100-support-matrix). |
| [esp32c3](../examples/esp32_imu/locks/esp32c3.lock) | RISC-V, optimized generic kernel | Estimated 0 bytes for this kernel only. ESP-NN 1.6.0 returns zero in `esp_nn_get_conv_scratch_size_opt`. |

**Three separate checks.** Structural status comes from the inspector. Runtime `signature_match` checks the reviewed subset of operator versions, operand types, shapes and quantization grids. TFLM looks up builtins by code. The version policy is a conservative preflight filter. Resolver registration checks the five names in [main.cpp](../examples/esp32_imu/main/main.cpp) independently.

- Reviewed and registered signatures include Conv2D v3, FullyConnected v4, AveragePool2D v2, Reshape v1 and Pad v2. Weighted operations use symmetric INT8 weights and optional INT32 bias on the input-scale × weight-scale grid. Padding and shape tensors use constant INT32 data.
- Equal-shape Add v2 and MaxPool2D v2 have reviewed INT8 signatures but lack resolver entries. Other combinations stay outside the profile.
- These checks do not evaluate every operator option, validate actual kernel dispatch, or establish that a model can replace the fixed IMU application. Its I/O, preprocessing and golden-vector contracts still apply.

## Memory and optional allowances

The [repository budgets](../configs/imu_esp32.yaml) allow 256 KiB for the model and 256 KiB of total SRAM. The **whole application** has an independent 256 KiB Flash cap. The 64 KiB arena policy and [16 KiB default reservation](../examples/esp32_imu/main/Kconfig.projbuild) both apply, so the smaller limit controls. These are project constraints.

- Application Flash is the serialized model plus all other linked image bytes. Total SRAM includes the reserved arena once plus non-arena static data, task stacks, queues and peak heap usage.
- The trace excludes constant buffers, retains branches through last use, counts outputs before releasing inputs and budgets views as copies. Each live tensor and each transient scratch allocation rounds up to 16 bytes. Arena demand is the largest simultaneous aligned activation and scratch sum plus the persistent allocation allowance. Missing terms leave totals null. Known subtotals can establish excess only. The trace is bounded at one million operator–tensor pairs.
- Zero scratch denotes a reviewed transient request estimate. In the pinned TFLM sources, INT8 fully connected avoids the INT4 unpacking buffer. The reviewed pool, add, pad and reshape paths request no transient arena buffers. Persistent kernel state, allocator bookkeeping, fragmentation and preparation headroom still need an allowance.

For a second pass, copy `model_sha256`, `inspection_sha256` and `profile_sha256` verbatim from the first report into a private JSON object. Add only justified **positive integer byte estimates** from the intended integration. Omitted values remain unknown.

| Optional field | Scope |
|---|---|
| `firmware_flash_overhead_bytes` | Non-model application image, including linking and image padding |
| `non_arena_sram_bytes` | Peak RAM outside the reserved arena |
| `persistent_arena_bytes` | Persistent allocations plus planner and preparation headroom |
| `scratch_bytes` | Object keyed by decimal operator index from `resources.liveness.unknown_scratch_indices` |

```bash
python -m deployment.preflight_tflite network.tflite --target esp32c3 --estimates allowances.json -o scenario.json
```

The report binds the exact model, inspector result, profile, optional allowances and report contents by SHA-256. Verify `report_sha256` using [the canonical digest](../deployment/evidence.py) after removing that field. Digests detect mismatches but do not validate the assumptions. Even an estimated fit leaves `hardware_qualification` and `firmware_integration` at `not_assessed`. The [existing physical C3 evidence](C3_USB_QUALIFICATION.md) applies only to its original campaign.
