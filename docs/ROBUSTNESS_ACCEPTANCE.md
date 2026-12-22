# v1.0.0 scoped acceptance and hardware status

**Scoped `v1.0.0` release.** Software pipelines/CI, one physical [synthetic ESP32-C3 application](C3_USB_QUALIFICATION.md#verified-campaign) (`measured_feasible`), and the `21a6848` host RTX 3050 diagnostic replay are verified within their stated scopes. Both optimized synthetic live builds fit the independent 256 KiB application limit. Emulated QEMU campaigns remain `simulated` (non-physical). Physical Xtensa ESP32/MAC16, real UCI-HAR MCU/energy, native Jetson, strict INT8/floating-output qualification, both OSF `paired-v2` **BLOCKED** studies, and EuroSAT geographic metadata are deferred to `v1.1.0+`. The `v1.0.0-rc1` tag is preserved.

## EuroSAT diagnosis

The historical five-seed report used the first 1,000 test images and one perturbation draw. Re-averaging the recorded ratios across 18 non-clean conditions gives **52.56%** mean retention for eager QAT INT8 (clean Macro-F1 92.5547%, mean perturbed 48.6403%). At Gaussian σ = 0.10 the **6.1717%** figure is absolute Macro-F1. ORT QDQ scored 6.1664%, base FP32 5.4979% and retrained FP32 6.1022%. The legacy evaluator could intersect runtime panels and did not retain per-image decisions. These aggregate results remain historical.

A separate, read-only diagnostic used the original training seed 42, stratified 300 validation images, and sampling and noise seed 1729. It checked the QAT checkpoint, retrained parent, affine QDQ graph, splits, labels and standardization against saved provenance. Run `python -m eval.radiometric_audit --plot artifacts/validation.svg` with the original local research data and `gpu_sbc_eurosat_research_v1/ablation_runs/seed_42/06_qat_int8` snapshot. Redirect stdout to JSON for per-class and layer details. Graph SHA-256 `2fd69627a51f9582a34ee89a43dd4ba7b389d1ca092b2df74566a63e9b21c4eb` and validation SHA-256 `66c2a20242f15151077ea12c056861b59f7519ded00e8b4fdbbab4204ce1d296` identify this comparison.

| Gaussian σ | Retrained FP32 F1 % | QAT INT8 F1 % | ORT QDQ F1 % | INT8 top-1 matches | Outside [0,1] before clipping |
|---:|---:|---:|---:|---:|---:|
| 0 | 92.203 | 92.221 | 92.221 | 300/300 | 0% |
| 0.02 | 59.275 | 59.167 | 58.870 | 299/300 | 0.4100% |
| 0.05 | 18.762 | 18.245 | 18.245 | 300/300 | 0.5573% |
| 0.10 | 9.956 | 9.956 | 9.956 | 300/300 | 1.5544% |

![Validation Macro-F1 falls across runtimes as simulated noise and INT8 saturation rise](assets/radiometric_validation.svg)

- **Scale and clipping.** The loader divides byte RGB by 255 once. Undoing the train-fitted z-score recovered [0.03137, 1], with a maximum standardized round-trip error of 4.77 × 10⁻⁷. The stress adds independent Gaussian values to RGB channel elements. σ = 0.10 is 25.5 byte levels, about 0.49, 0.73 and 0.87 training SDs (channel SDs 0.20229, 0.13666 and 0.11539). Removing clipping at 0.10 left all three F1 scores at 9.956%.
- **Range shift.** First FP32 convolution SD was 1.113 on calibration, 1.083 on clean validation and 2.205 at 0.10. Estimated INT8 saturation at input, last convolution and classifier rose from 0.269%, 0.284% and 0.233% clean to 6.600%, 4.262% and 5.567%. Calibration references were 0.179%, 0.244% and 0.282%. These are reconstructed out-of-range codes, distinct from endpoint occupancy. Existing scales were held fixed.
- **Failures.** At 0.10, eager INT8 called 282/300 images Residential. F1 was 0.727 Industrial, 0.210 Residential, 0.059 HerbaceousVegetation and zero for the other seven classes.
- **Interpretation.** The shared FP32 collapse and unclipped control support sensitivity to simulated distribution shift. The audit found no double scaling or large runtime divergence. Quantization can contribute, especially at intermediate severity. One seed cannot resolve every historical error, establish the real sensor noise distribution or demonstrate geographic generalization.

## Validation-only compression screen

Run once per synthetic CI profile, seed 42, with an explicit 0.5 percentage point maximum loss on **each** clean metric. These are engineering checks on small datasets. They provide no recommendation for the two real datasets.

```bash
python -m eval.adaptive --config configs/ci/imu_esp32_ci.yaml --output artifacts/screen-imu --clean-limit-pp 0.5
python -m eval.adaptive --config configs/ci/gpu_sbc_ci.yaml --output artifacts/screen-vision --clean-limit-pp 0.5
```

Use fresh output directories. `plan.json` fixes the search and validation probes. `screen.json` records every candidate, stress scores, timings, estimated costs and failures. Exit 2 with `no_feasible_solution` indicates no eligible export. The [methodology](METHODOLOGY.md#adaptive-screen) explains the unequal budgets.

### Paired-draw validation audit

The bounded `adaptive-v2` CPU runs used the two CI configurations above in WSL Ubuntu with two threads. Each screen trained a shared teacher, 20 recovery candidates and one QAT continuation for 44 training epochs in total. Each compared three PTQ methods with QAT. Each evaluated ten augmentation pairs at matched model compute. The following percentages are validation Macro-F1 on the same 40 windows or images. Fresh and shifted draws were evaluated after ranking.

| Host graph | Clean | Selection stresses | Fresh draws | Shifted panel | Outcome |
|---|---:|---:|---:|---:|---|
| IMU LiteRT QAT | 75.11 | 74.21 | 72.47 | 66.78 | Provisional, estimated feasible |
| Vision ORT signed QAT | 52.80 | 42.07 | 45.24 | 35.03 | Diagnostic only, recovery failed |

- The IMU augmented pruned CE parent exceeded its matched plain CE control by 0.017 pp on the ranking draws. They tied on fresh draws. The gap offers little evidence for adding augmentation.
- Every vision recovery missed at least one clean floor. The smallest maximum loss was 10.00 pp against the allowed 0.50 pp. The highest stress recovery used augmented pruning and KD (α = 0.5, T = 2). Its difference from its matched plain control changed from +1.70 pp to −0.26 pp on fresh draws. FP16 passed its diagnostic on this parent. Even though the downstream QAT graph cleared both clean floors, recovery failure still required abstention.
- Estimated training costs across the entire search were 4.859 and 16.713 GFLOPs for IMU and vision. Training stages took 2.18 and 1.50 s, searches through ranking took 3.84 and 2.81 s, and total elapsed times including confirmation were 4.27 and 3.39 s. Timings are local observations with concurrent validation jobs. These single-seed comparisons cannot establish causal gains or device performance.

The validation plan SHA-256 prefixes were `6df0661dbc29` and `79f75fdbeca8`. The QAT graph prefixes were `e1d074ad8285` and `5bcc6b00c811` respectively. The screen checks only the configured INT8 graph and any required compact source. Its partial inventory cannot stand in for the full deployment package. Standard Stage 4 still requires all configured artifacts.

### Historical single-draw screen

The following rows and FP16 failure belong to the earlier screen. They predate the revised sampling, export and confirmation checks.

| CI profile and runtime | Clean accuracy % | Clean Macro-F1 % | Mean stress Macro-F1 % | Estimated training GFLOPs |
|---|---:|---:|---:|---:|
| IMU base | 60 | 50 | 49.778 | 0.382 |
| IMU compact scratch CE | 20 | 6.809 | 6.809 | 0.116 |
| IMU pruned before recovery | 32.5 | 22.826 | 23.379 | 0.382 |
| IMU pruned CE | 60 | 53.111 | 54.095 | 0.498 |
| IMU pruned KD (0.25, 2) | 60 | 53.111 | 54.112 | 0.625 |
| IMU per-channel Histogram, eager | 60 | 53.111 | 55.048 | 0.625 |
| IMU LiteRT MinMax | 60 | 52.989 | 54.494 | 0.625 |
| IMU LiteRT Histogram | 60 | 53.111 | 53.460 | 0.625 |
| IMU LiteRT Percentile | 60 | 52.989 | 57.360 | 0.625 |
| IMU LiteRT QAT | 77.5 | 69.905 | 69.774 | 0.742 |
| Vision base | 45 | 41.268 | 48.901 | 1.346 |
| Vision augmented pruned KD (0.5, 2) | 32.5 | 23.476 | 23.926 | 2.185 |
| Vision QAT, eager | 47.5 | 39.706 | 39.381 | 2.574 |

IMU selected QAT provisionally with estimated feasibility. The 0.017 pp KD advantage over CE in the parent screen gives little reason to pay for a teacher without replication. The vision screen found no qualifying recovery. Diagnostic exports also failed the FP16 top-1 gate (97.5% vs 99.9% required). Keep the gate unchanged. Synthetic vision artifacts can exceed [0,1], so clipping contributes to that simulated stress. No held-out results informed these choices.

## Hardware evidence

The [verified USB campaign](C3_USB_QUALIFICATION.md#verified-campaign) used a different binary and model digest from the historical cross-build comparisons below. Its measurements apply only to that campaign.

### Simulated and host reproduction campaigns from 21a6848

**ESP32 Xtensa QEMU A/B (`evidence_kind: simulated`, non-physical).** Private archive `esp32-qemu-Qe2E0rhs` (`SHA256SUMS` digest `0ddbec21b78b2949c344e5c65901dbcaf3595c50b7999d4f0f6efb49b595733e`), built from source commit `21a684828a9e8fc522ad88a0582f2d89da82a7df` (19/19 bundled firmware and deployment source files matched bit-for-bit) and run in `qemu-system-xtensa` `9.0.0` (`esp_develop_9.0.0_20240606`, binary SHA-256 `ea849bf73984d0b0d87dd56ccbab587f3287d59720451dd0860cce248477e990`). Both `selftest` builds used ESP-IDF `v5.3.2`, `xtensa-esp32-elf-gcc` `13.2.0`, `espressif/esp-tflite-micro` `1.4.4`, `espressif/esp-nn` `1.6.0` (`esp32.lock` SHA-256 `48fca50633cf7ccb4962d67f92f05592cc2e7cbeca8a188e76e486c3a97a41ec`), the 6,960-byte synthetic CI FlatBuffer `5a210629598f5eef88a2a564b4b645338505dcc7ebf69c4d2bd96ae9682dd7bc`, and golden header `3f9b332fc39a2a257a123597783942722e83ae11ea94e706d029ba7344313c8e` (indices 0, 13, 26, 39; expected classes 2, 4, 1, 4). Each 4 MB merged flash image embedded its exact application binary at `0x10000`. The sole `sdkconfig` difference was `CONFIG_NN_ESP32_MAC16` (both kept `CONFIG_NN_OPTIMIZED=y`, `CONFIG_NN_OPTIMIZATIONS=1`, and `# CONFIG_NN_SKIP_NUDGE is not set`).

| `CONFIG_NN_ESP32_MAC16` | App bytes (SHA-256 prefix) | Static RAM | Arena used / cap | Golden result (2 runs each) |
|---|---:|---:|---:|---|
| Enabled (`y`) | 241,616 (`0f31de5f`) | 69,730 | 9,180 / 16,384 | **FAIL** on index 0 (`expected=2`, `predicted=2`, `max_int8_diff=38` vs tol `1`) |
| Disabled (not set) | 236,768 (`3114ea9c`) | 69,730 | 3,436 / 16,384 | **PASS** 4/4 golden vectors (`max_int8_diff=0` on every vector) |

Emulated `EDGE_BENCH` timings are non-physical and excluded from latency claims. **Root cause remains unresolved:** QEMU emulation cannot distinguish a `qemu-system-xtensa` MAC16 emulation bug from an `esp-nn` `1.6.0` MAC16 kernel defect on this model. Production `examples/esp32_imu/sdkconfig.defaults` remains **unchanged**. Physical Xtensa ESP32 A/B validation is required before changing defaults or promoting ESP32 compliance.

Reproduce offline (keep binaries and raw logs private outside Git):

```bash
# Build two isolated selftest projects from a verified commit-21a6848 bundle (ESP-IDF v5.3.2)
bash "$bundle/firmware/build.sh" esp32 selftest "$dir_mac16"
bash "$bundle/firmware/build.sh" esp32 selftest "$dir_no_mac16"
# In "$dir_no_mac16" only, unset CONFIG_NN_ESP32_MAC16 in sdkconfig and rebuild with idf.py build.
# Confirm sdkconfig.diff changes only CONFIG_NN_ESP32_MAC16.
# Merge bootloader (0x1000), partition table (0x8000), and app (0x10000) into 4 MB flash images.
# Boot each image twice in pinned qemu-system-xtensa and classify logs as evidence_kind="simulated".
```

**Host RTX 3050 and simulated ARM64 ORT replay.** See [MODELOPT_PTQ.md](MODELOPT_PTQ.md#seed-42-host-and-emulated-arm64-reproduction-from-21a6848) for the verified `21a6848` seed-42 RTX 3050 export/TensorRT inspection (strict INT8, floating-output numerical qualification, and Jetson acceptance remain pending) and the simulated Ubuntu `24.04.5` / Python `3.12.3` / ORT `1.32.0` ARM64 CPU replay (`32/32` class agreement and `3.814697265625e-6` max abs diff per graph; non-physical CPU-only evidence).

### Historical F4–F6 qualification checks on synthetic CI profiles

**VERIFIED cross-compilation.** ESP-IDF v5.3.2, `configs/ci/imu_esp32_ci.yaml`, 6,960-byte FlatBuffer `56ccf17f1e95aaf1cb05f330561f953e7325f5127036b34160c7a37631d9b357`. The table gives linked application sizes in bytes. The cap excludes bootloader and partition table. Static RAM includes the reserved arena. Dynamic heap and stack usage still require hardware.

| Target | Self-test | Live | Space left under 262,144 | Linked static RAM (live) | Live application SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| ESP32 | 241,616 | 256,608 | 5,536 | 75,538 | `09db5054c146607a` |
| ESP32-C3 | 227,184 | 243,328 | 18,816 | 67,422 | `b99ae6f854497a38` |

The original builds below reproduced the overrun. An intermediate size build with `-Os`, silent assertion checks and no error-name table reached 265,008 / 256,064 bytes. The final images limit SDK logging to warnings while retaining application telemetry, all five kernels, golden checks, acquisition, overlapping inference and validation replay. Comparing the original and final maps with `python -m esp_idf_size --archives` showed Flash attributed to `libesp_app_format.a` falling from 44,352 to 393 bytes on ESP32 and 45,034 to 374 on C3. Linker attribution includes pooled literals, so those differences cannot be assigned solely to that library. Rebuild and check every real payload independently.

**VERIFIED host parity, UNRESOLVED strict precision.** The synthetic vision CI measurement bundle ran on RTX 3050 Laptop, TensorRT 10.13.3.9. Each mode matched its ORT graph on 40/40 ordered validation decisions. The following are diagnostic plan sizes and absolute logit errors.

| Requested mode | Plan SHA-256 prefix | Plan bytes | Max absolute error |
|---|---|---:|---:|
| FP32 | `3318965466701a` | 272,940 | 1.1921e-7 |
| FP16 | `69e28e4f8119dc` | 205,444 | 0.00048828125 |
| INT8 | `6e5c748448ea2c` | 827,820 | 0.00654531 |

TensorRT reconciled the named compute nodes, but the inspector did not establish the classifier weight format in any mode. For the signed graph `f1e2db41e54c950c8f555a8686eeb3b366ab0d7a885c22de13cb447bcaa393b7`, convolution bias descriptors were floating point and global pooling consumed Half. The INT8 error was within the existing 0.01280303 bound. `python -m deployment.pooling_probe BUNDLE NEW_DIR` substituted full-field 4×4 AveragePool in a disposable copy. ORT logits were identical across all 40 examples, yet TensorRT still used Half for pooling with the same maximum error. No alternative graph was promoted. Strict inspection rejected the plans. Jetson acceptance remains **BLOCKED**.

### Historical builds and EuroSAT host diagnostics

**ESP-IDF v5.3.2, synthetic IMU CI model.** The 6,960-byte FlatBuffer SHA-256 is `a4617bc5831e05d2fd900a59a5496b3b2ac66c2d0b2ffd9f37d2d3d7a24ee6e3`. LiteRT identified PAD, CONV_2D, AVERAGE_POOL_2D, RESHAPE and FULLY_CONNECTED, all registered by the firmware. Validation vector indices were 0, 13, 26 and 39. The model has 60,536 MACs, 2,460 estimated weight bytes, 1,280 adjacent activation bytes and 1,572 estimated live bytes including known workspace.

| Live build | Application binary bytes | Over 262,144-byte Flash cap |
|---|---:|---:|
| ESP32 | 307,328 | 45,184 |
| ESP32-C3 | 309,392 | 47,248 |

These earlier images exceeded the same application cap. The optimized builds above use a different model digest.

**Host only.** A separate manifest-verified EuroSAT bundle (`eurosat-review`) ran on RTX 3050 Laptop, TensorRT 10.13.3.9, batch one, 128 MiB builder workspace limit, 10 warmups and 100 synchronized runs with resident buffers. Each plan matched all 16 validation classes predicted by its corresponding ORT graph. Context bytes describe the engine requirement. Neither context bytes nor workspace limits measure peak system memory.

| Mode and ONNX SHA-256 prefix | Max logit error | P50 / P95 / P99 ms | Inferences/s | Plan / context bytes |
|---|---:|---|---:|---:|
| FP32 `7e08c4781fe3` | 0.00000572 | 0.1129 / 0.1775 / 0.2035 | 8,021 | 1,168,260 / 131,072 |
| FP16 `673945ba2d8d` | 0.015625 | 0.0998 / 0.1253 / 0.1457 | 9,960 | 660,628 / 98,304 |
| INT8 request `0dd91db1382d` | 0.179377 | 0.1352 / 0.2013 / 0.3214 | 6,873 | 718,476 / 49,152 |

FP32 and FP16 matched visible compute formats. The INT8 error fell within two output steps plus epsilon (0.358763), but `/global_pool/GlobalAveragePool` used floating point. Exclude this mixed execution from strict INT8 acceptance. Host timings are diagnostic only. The power and clock campaign was uncontrolled.

## v1.0.0 support matrix

| Tier | Scope | Status & Boundaries |
|---|---|---|
| **Verified** | Software pipeline & CI | Stages 0–4, `eval/benchmark.py`, `eval/pareto_sweep.py`, `eval/robustness.py`, `eval/adaptive.py`, `eval/run_ablation.py`, locked Python 3.12 CPU CI (Linux/Windows), ESP-IDF v5.3.2 cross-builds (ESP32/ESP32-C3 live + C3 USB), and isolated ModelOpt CPU tests. |
| **Verified** | Physical synthetic ESP32-C3 SuperMini | `measured_feasible` / `feasible: true` on one board/boot (40/40 LiteRT matches, 236,864 B Flash < 262,144 B cap, 100,314 B SRAM under campaign contract, 5.048 ms P95 invoke, 100 live windows). Stationary recording only ([C3 qualification](C3_USB_QUALIFICATION.md#verified-campaign)). |
| **Verified** | Host RTX 3050 seed-42 diagnostic replay | Commit `21a6848` ModelOpt symmetric Max PTQ & TensorRT companion layout replay reproduced exact 2,700-row validation and ORT/TRT parity (`0/2,700` disagreements). Host diagnostic only (`deployment_qualified=false`; [MODELOPT_PTQ.md](MODELOPT_PTQ.md#rtx-3050-seed-42-reproduction)). |
| **Simulated** | ESP32 Xtensa QEMU MAC16 A/B | `evidence_kind: simulated` (`qemu-system-xtensa` 9.0.0, non-physical): `CONFIG_NN_ESP32_MAC16=y` failed (`max_int8_diff=38`), disabled passed 4/4 (`max_int8_diff=0`), each reproduced twice; root cause unresolved, `sdkconfig.defaults` unchanged. |
| **Simulated** | ARM64 Ubuntu 24.04.5 / ORT 1.32.0 CPU replay | `evidence_kind: simulated` (`qemu-aarch64` 10.2.1, non-physical): 32/32 class agreement and `3.814697265625e-6` max abs diff per graph on 32 probes; CPU-only ([MODELOPT_PTQ.md](MODELOPT_PTQ.md#simulated-arm64-ubuntu-24045-cpu-replay)). |
| **Deferred to `v1.1.0+` / Blocked** | Physical Xtensa ESP32 & MAC16 root cause | Physical Xtensa ESP32 A/B validation, memory, parity, and timing capture required. |
| **Deferred to `v1.1.0+` / Blocked** | Real UCI-HAR MCU & synchronized energy | Real-data MCU firmware qualification, repeatability, and synchronized rail energy remain uncollected. |
| **Deferred to `v1.1.0+` / Blocked** | Native NVIDIA Jetson qualification | Native FP32/FP16/INT8 builds, parity, precision/fallback audit, memory/workspace, sustained timing, throttling, and power traces remain blocked. |
| **Deferred to `v1.1.0+` / Blocked** | TensorRT strict INT8 & FP32-output contract | `verified_formats=false` (FP32 biases/outputs, unverified accumulator precision) and `floating_output_contract=pending` (`deployment_qualified=false`). |
| **Deferred to `v1.1.0+` / Blocked** | OSF `paired-v2` studies | Both registered OSF `paired-v2` five-seed studies (UCI-HAR and EuroSAT RGB) remain **BLOCKED**. |
| **Deferred to `v1.1.0+` / Blocked** | EuroSAT geographic metadata | `split_policy: geographic_strict` and regional transfer remain unverified without GeoTIFF/CRS spatial metadata (`data.geo_metadata_path`). |

## Acceptance checklist and traceability

| Status | Requirement and evidence |
|---|---|
| VERIFIED | Historical arithmetic and single-seed validation controls above. `tests/test_robustness.py` covers paired draws, sampling, class metrics and incomplete panels. |
| VERIFIED | Synthetic selection and abstention, clean floors, training-only augmentation and test isolation in `tests/test_adaptive.py`. Both CI bundles ran host inference. |
| VERIFIED | Projected footprint groups and duplicate isolation in `tests/test_data_leakage_and_splits.py`. Hardware context rejection and rescore tests in `tests/test_hardware.py` and `tests/test_deployment.py`. |
| UNVERIFIED | Geographic transfer, corrected multi-seed estimates and benefits of augmentation, KD or quantization on real data. Original JPEGs lack coordinates and CRS. |
| VERIFIED | Both synthetic live images fit the cap. Campaign replay, target validation binding, memory accounting and strict rejection paths have synthetic regression coverage in `tests/test_hardware_acceptance.py`. |
| UNRESOLVED | Vision screen rejection, incomplete precision evidence and host INT8 pooling fallback. |
| VERIFIED | [One ESP32-C3 SuperMini](C3_USB_QUALIFICATION.md#verified-campaign) passed strict replay for the synthetic CI graph, including resource checks, validation predictions and stream continuity. |
| SIMULATED | ESP32 QEMU `selftest` A/B at `21a6848` (non-physical): MAC16 enabled failed (INT8 diff 38) and disabled passed 4/4 (diff 0), each reproduced twice; root cause unresolved, production firmware defaults unchanged. |
| SIMULATED | Host RTX 3050 seed-42 ModelOpt reproduction and simulated ARM64 Ubuntu 24.04.5 / Python 3.12 / ORT 1.32.0 CPU replay at `21a6848` (32/32 class agreement, max abs diff `3.814697265625e-6`); strict INT8, floating-output contract and physical Jetson acceptance remain pending. |
| BLOCKED | Xtensa ESP32 and real-data MCU applications require their own physical campaigns. Energy requires synchronized measurements. |
| BLOCKED | Jetson unavailable. Require native FP32/FP16/INT8 builds, parity, precision/fallback review, workspace, peak memory, sustained throughput, latency, throttling, temperature and power. |
| BLOCKED | Compare like-for-like physical costs with analytical predictions and rescore on matching target validation predictions before promotion. See [deployment](DEPLOYMENT_GUIDE.md) and [campaign contract](hardware_optimization.md). |
