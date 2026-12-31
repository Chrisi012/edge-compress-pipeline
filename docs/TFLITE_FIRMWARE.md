# Generate an ESP32-C3 diagnostic from an INT8 model

The generator creates a self-contained ESP-IDF project for one model and an ordered panel of input vectors. It uses no training pipeline, sensor task, board connection or automatic quantization. Treat the entire generated directory and its compiled binaries as sensitive. They contain model weights and representative data.

## 1. Prepare representative codes

Use the [locked Linux Python 3.12 environment](../README.md#quickstart) with `ai-edge-litert==2.4.1`. The Windows base lock lacks LiteRT. Use trusted inputs in an isolated environment because generation executes the supplied graph in native LiteRT.

Read the [inspection report](TFLITE_INSPECTION.md) before choosing inputs. Save a nonempty C-contiguous INT8 array with `np.save("vectors.npy", vectors, allow_pickle=False)`. For model input `[1, H, W, C]`, supply `[N, H, W, C]` or `[N, 1, H, W, C]`. The same rule applies to dense inputs. Use NPY v1 or v2. Each row must already include the correct preprocessing, layout, scale and zero point. Use representative non-test data. The generator cannot determine whether your samples represent deployment conditions.

## 2. Generate into a new directory

```bash
set -euo pipefail
project=artifacts/c3-diagnostic
pin=$(python -m deployment.generate_tflite_firmware external.tflite \
  --inputs vectors.npy --output "$project")
printf '%s\n' "$pin"
```

Record the printed SHA-256 independently. The generator refuses to overwrite a directory. It stages the project privately before publication.

- The [preflight](TFLITE_PREFLIGHT.md) must accept the static, batch-one, single-input/single-output INT8 graph. A known excess or inconclusive liveness analysis stops generation. Unknown firmware, persistent or scratch requirements stay unknown in `preflight.json`. The model and all embedded vectors must already fit the 256 KiB application budget before running LiteRT.
- The standalone resolver registers only the distinct reviewed operations in this graph. For Add or MaxPool2D the diagnostic preflight uses a separate resolver identity, since the existing IMU application lacks those entries. Its resolver stays unchanged. Optional `--estimates allowances.json` uses the exact profile, model and inspection digests in the generated preflight. Use a fresh project for new allowances.
- LiteRT runs single-threaded without default delegates. Both I/O tensors must match the inspected shape, dtype and quantization. Each full output tensor is saved in row order. No eager or class-only fallback is available.
- `manifest.json` binds the NPY source digest, model, ordered input and output binaries, tensor metadata, resolver, preflight, build sources and component lock. Raw INT8 codes appear in `inputs.bin` and `outputs.bin`. The embedded payload concatenates the original model bytes and those two files, in that order.

## 3. Cross-build and verify offline

Use a clean shell with ESP-IDF v5.3.2 activated and the exact generated project. Restore `pin` from the external record. Check the trusted source inventory before executing any transferred build scripts. ESP-NN 1.6.0 and esp-tflite-micro 1.4.4 must be cached or available from the component registry.

```bash
cd artifacts/c3-diagnostic
printf '%s  manifest.json\n' "$pin" | sha256sum -c -
bash build.sh "$pin"
```

The build script requires a fresh project, targets ESP32-C3 and never flashes it. Preserve the printed build report SHA-256 independently as `build_pin`. Recheck the retained source and build together with standard Python.

```bash
python3 -B verify.py "$pin" --check "$build_pin"
```

Verification checks the stored payload in the application, the ELF digest in its ESP-IDF descriptor, linked static RAM, and the complete application binary against **262,144 bytes**. The report binds the project manifest, application, ELF, linker map, sdkconfig, bootloader, partition table and flash arguments. The linker map excludes the aliased C3 dummy region. Static RAM does not establish peak RAM or allocation success.

## 4. Interpret diagnostic output

For the opt-in native USB evidence protocol, use the [qualification runbook](TFLITE_QUALIFICATION.md). It requires a fresh challenge and offline replay. The following output describes the default standalone mode.

On a future operator-controlled run, firmware verifies the payload SHA-256 and checks allocation, tensor geometry and quantization. Each `BYOM_VECTOR` reports the number of output elements, changed codes and maximum absolute INT8 difference. Every code must stay within the existing one-step tolerance. Rank-two outputs also require the same first-maximum index. Spatial outputs retain all positions and channels. Failed setup, invocation or parity produces `BYOM_FAIL`. Only a complete panel can produce `BYOM_PASS`.

Hosted CI generates the independent MLP and CNN fixtures with `python -m tests.byom_fixtures artifacts/byom --qualification` and cross-builds each separately. Build evidence remains `cross_build_only`. A separate [physical campaign](TFLITE_QUALIFICATION.md#verified-fixtures) verified the two pinned example builds on one ESP32-C3 SuperMini. These diagnostics cannot inherit the [existing IMU campaign](C3_USB_QUALIFICATION.md) or change either BLOCKED OSF study.
