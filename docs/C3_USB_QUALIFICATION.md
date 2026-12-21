# ESP32-C3 SuperMini native USB qualification

**RC1 • c3usb-v1 • VERIFIED for one synthetic model on one physical ESP32-C3.** Strict offline review returned `status: measured_feasible` and `feasible: true`. The scope is the exact application, graph, device and execution context below. Both OSF paired-v2 studies remain **BLOCKED**.

## Verified campaign

On 21 December 2026 UTC, one ESP32-C3 SuperMini (revision 0.4) completed a single-boot `edge-p95-v2` campaign. The MPU-6050 was stationary on a desk with SDA on GPIO6 and SCL on GPIO7. Power came from laptop USB. The configured CPU was 160 MHz with power management disabled, 40 MHz crystal and 80 MHz Flash. Clocks and supply voltage were not independently measured.

The five-class model used the synthetic CI profile, TFLite Micro 1.4.4, batch one and INT8 input `[1, 1, 128, 6]`. The validation panel checks class agreement. The live stream checks acquisition, timing and replay consistency.

| Check | Observed result |
|---|---|
| Boot and ordering | One beacon, one tagged session from begin to end, 960 chunk credits, 40 predictions, one benchmark and 100 paired live windows and memory records |
| Numerical parity | 4/4 golden winners matched at indices 0, 13, 26 and 39. Maximum logit error was 0 INT8 steps against a limit of 1 |
| Synthetic validation | All 40 ordered input hashes matched. LiteRT and TFLM agreed on 40/40 top-1 predictions |
| Live acquisition | 6,464 contiguous samples at 100 Hz over 64.630 s from first to last timestamp. Zero drops, I²C errors or sequence gaps |
| Interval jitter | Of 6,463 intervals, 6,265 matched 10,000 µs exactly and 198 differed by 1 µs. Maximum absolute error was 1 µs |
| Preprocessing | Python and host-compiled C++ using the firmware headers agreed on all 76,800 INT8 codes (100 × 128 × 6, hop 64). Firmware did not transmit an independent code dump |
| Live replay | LiteRT replay of the recorded stream agreed with the 100 device outputs. The stationary recording produced just one predicted class and had no activity labels |

### Timing and memory

The firmware timed 100 invocations of the first golden input after 10 warmups, with both tasks allocated and acquisition paused. It reported 504,854 µs elapsed and **198.077 inferences/s**. The first row uses the firmware's reported order statistics. Individual invoke durations were not logged. The other rows use the 100 recorded live windows and nearest-rank percentiles.

| Latency in ms | P50 | P95 | P99 |
|---|---:|---:|---:|
| TFLM invoke | 5.047 | **5.048** | 5.054 |
| Last sample to result | 6.798 | 6.865 | 6.886 |
| First sample to result, including window fill | 1,276.797 | 1,276.864 | 1,276.885 |

| Resource | Bytes | Interpretation |
|---|---:|---|
| INT8 FlatBuffer | 6,960 | Included in the application |
| Linked application | 236,864 | 25,280 below the 262,144-byte application cap. Excludes bootloader and partition table |
| Tensor arena | 3,436 used / 16,384 reserved | Reservation included in static RAM. Budget 65,536 |
| SRAM under the campaign contract | 100,314 | 66,614 linked + 33,700 peak internal heap use, below 262,144 |
| Minimum free internal heap | 296,452 | From 330,152 total internal heap bytes |
| Minimum stack headroom | 3,360 acquisition / 5,816 inference | Already covered by heap accounting |

The 1,572-byte analytical live-tensor estimate excludes unknown scratch and system costs. It cannot stand in for total SRAM. Sampling jitter refers to firmware timestamps at acquisition, without an external timing reference. The profile sets no latency or energy limit. P95 is the measured latency field, and energy remains unmeasured.

### Evidence and scope

- The [original CI artifact](https://github.com/Chrisi012/edge-compress-pipeline/actions/runs/50647727879) at `04063e3` supplied the graph, model array, sensor parameters and golden header. Its 16 preview rows matched their declared indices. All 40 measurement rows and the split fingerprint were reproduced from `configs/ci/imu_esp32_ci.yaml` without retraining.
- Firmware and collector source came from `c22da13` on [PR #25](https://github.com/Chrisi012/edge-compress-pipeline/pull/25). The application and graph hashes appear in the reference build section below. The operator's application write and verification at `0x10000`, device records, running application hash, ELF, linker map, SDK configuration and lock agreed.
- All six entries in `RESULTS.sha256` verified. Replaying a private copy regenerated `report.json`, `campaign.json` and `decision.txt` byte for byte. The original acquisition hashes, 64 kit checksums and report seal also verified. Keep raw logs, device identifiers, operator records, report and campaign private. Hashes detect changes relative to the retained evidence and do not authenticate the device.
- This is one device and one boot. It establishes feasibility under the stated budgets. No activity-recognition accuracy, independent repeatability, UCI-HAR deployment, Xtensa ESP32 or Jetson qualification follows. Retain RC1.

## Failed attempts and future runs

The PR #23 capture reached the USB handshake and all four golden checks reported zero INT8 error. The 919-byte capture ends with `EDGE_VALIDATE ready\r\n\r\n` before the first credit. PR #24 captured 966 bytes with the same four passes, then a firmware abort before the first credit. Both attempts remain incomplete. Never append, trim or combine attempts. Use one fresh campaign per boot.

The successful kit and campaign ID are spent. Preserve the completed directory and its original instructions as historical evidence. For an independent repeat, prepare a new private kit with a fresh context and regenerate the outer checksums before starting. Never use the collection or report-writing commands below inside an existing attempt.

## 1. Prepare once, offline

**New C3 application required.** The PR #23 image used in both failed attempts cannot test this fix. Complete offline verification before the operator manually installs the new application. Keep the original bootloader and partition table on the previously verified PR #23 board. Extract the updated kit into a fresh directory, leave the prior kit and logs intact, and use the updated code for both collection and replay. The older parser will still reject the extra line.

Use the supplied private kit or a trusted full measurement bundle from the same existing Stage 4 export. Ordinary CI bundles carry only a preview. With the verified producer artifacts available, the packaging command is `python -m deployment.package --config configs/ci/imu_esp32_ci.yaml --for-measurement --output NEW_BUNDLE`. Do not regenerate a missing model. The kit preserves the original graph, golden buffers, standardizer, acceptance contract and ordered validation bytes. Only host and firmware tooling changed.

For an independent rebuild only, build from the bundle in ESP-IDF v5.3.2 with ESP-TFLite-Micro 1.4.4 and ESP-NN 1.6.0. Use a new directory. No build command flashes a board.

```bash
bash measurement/firmware/build.sh esp32c3 usb-qualification new-c3
bash measurement/firmware/build.sh esp32 live new-esp32
```

The C3 option selects primary USB Serial/JTAG, no secondary mirror, MPU-6050 **SDA GPIO6 and SCL GPIO7**, address 0x68, recording on. Keep the USB pins free. The UART profiles retain their existing protocol. Without a challenge the USB image waits up to 60 seconds before continuing ordinary startup. After a successful exchange it continues standalone inference.

| Reference build | Live bytes | Spare below 256 KiB | Application SHA-256 |
|---|---:|---:|---|
| C3 USB | 236,864 | 25,280 | `60d1b47711dc21795184d9d34f5ac1b199a7c088582c882a562d89f48d864e9b` |
| ESP32 UART | 256,624 | 5,520 | `e0b43d605a284138deaf7c8c0c8ec1be900829b070514194c680fd9db90e15d8` |

Both contain the 6,960-byte model `5a210629598f5eef88a2a564b4b645338505dcc7ebf69c4d2bd96ae9682dd7bc`. The golden header SHA-256 is `3f9b332fc39a2a257a123597783942722e83ae11ea94e706d029ba7344313c8e`. Rebuilding may change the app digest. Always pair the actual image with its own acceptance.json, map, lock, sdkconfig and new context.

The verified kit used firmware and host source at `c22da13`. For the review shell, use a clean checkout containing the hardened reviewer, Python 3.12 and g++ with C++17. From the repository root, set KIT to the extracted kit's absolute Linux path and use a separate virtual environment outside it.

```bash
set -euo pipefail
export KIT=/absolute/path/to/extracted-kit
export VENV="$(mktemp -d)/venv"
uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --torch-backend cpu --require-hashes -r locks/x86_64-unknown-linux-gnu.txt
source "$VENV/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B scripts/review_c3_usb.py --kit "$KIT" --kit-sha256 "${KIT_SHA256:?independent kit pin required}"
```

Set `KIT_SHA256` from the external release record for the exact `SHA256SUMS` file before preflight. Use the repository reviewer. The archived kit’s review.py predates the inventory checks. Preflight alone never qualifies hardware. The firmware directory in the measurement bundle must match the source used to build the application. Do not mix the legacy preview's collector or build with this kit.

## 2. Establish the attempt

The private kit contains `measurement/`, `esp32c3/`, `esp32/` and a single-use `context.json`. Keep all of it outside tracked files. Use the same IDF image already verified in the kit for the following commands. Use an isolated Python 3.12 environment with NumPy 2.5.5 and pyserial 3.5 on Windows. The Linux reviewer needs the repository CPU environment, LiteRT and g++.

Verify the external ZIP digest before extraction. In PowerShell, from the extracted kit, verify the internal file hashes and create a fresh sibling attempt folder. Stop on any failure.

```powershell
$ErrorActionPreference = 'Stop'
Get-Content .\SHA256SUMS | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) { throw $file }
}
$ctx = Get-Content .\context.json -Raw | ConvertFrom-Json
$run = (New-Item -ItemType Directory -Path (Join-Path .. $ctx.campaign_id)).FullName
Copy-Item -LiteralPath .\context.json -Destination $run
Get-FileHash "$run\context.json" | Format-List
```

Verify the physical device is lab-c3-01 and confirm the declared power and clock policy before collection. Record board revision, placement, device USB serial number, clock evidence, operator and UTC start and end in lab notes. The context uses `edge-p95-v2`, hardware `esp32c3`, runtime version `1.4.4`, precision `int8`, input shape `[1,1,128,6]` and the sdkconfig SHA-256 for `build_sha256`. Record the digest outside the attempt. For a retry, prepare a new kit, regenerate and externally pin its inventory before preflight with a new `campaign_id` of `c3usb-` followed by a fresh UUID's 32 lowercase hex digits. Never reuse the previous ID, even after a timeout.

## 3. Operator only, after the new image is manually installed

Close other monitors and stop any parallel tests first. Check the programming record for the new C3 application digest above. On the verified SuperMini, only the application at `0x10000` changes. Use the C3 app-only arguments and record the manual write verification. Do not mix the ESP32 and ESP32-C3 builds. Stop on any mismatch.

Use the native CDC device (VID 303A, PID 1001). Obtain its unique USB serial number from the OS. Stop if missing or ambiguous. Do not enter a COM number. Leave the USB cable attached and run the following in the same PowerShell session.

```powershell
$serial = Read-Host 'Native USB device serial number'
python -B .\measurement\usb_session.py --usb-serial $serial --context "$run\context.json" --build .\esp32c3\build\acceptance.json
if ($LASTEXITCODE -ne 0) { throw 'Failed attempt. Retain all files and use a new ID.' }
Get-FileHash "$run\raw.log","$run\discovery.log" | Format-List
```

To identify the native CDC serial number manually, the operator can use Device Manager or `python -m serial.tools.list_ports -v` in the collector environment before the attempt.

At the prompt press RST **once**, then immediately press Enter. The host opens only after this confirmation. It follows the USB identity across port changes. No reset after arming. Allow about 65 seconds for streaming alone. If any stage fails retain the entire attempt and start over.

- Firmware emits `EDGE_ARM <boot>` at approximately 500 ms intervals. Discovery lasts at most 60 seconds. Pre-session traffic goes to discovery.log. The host sends `Q`, the eight hex boot digits and the 32 hex campaign digits without a newline. Firmware requires the echo before announcing `EDGE_BEGIN`.
- All evidence carries the same `@boot.campaign` prefix through `EDGE_END`. Reconnect is forbidden after the first challenge write. The firmware retains its two-second per-character deadline. Host reads allow five seconds per record within a separate 180-second session limit.
- Require four actual golden lines (indices 0, 13, 26, 39, expected classes 2, 4, 1, 4), correct winners and errors at most one INT8 step. For each of 40 rows require one V command, 24 credits of 32 bytes encoded as lowercase hex, and one indexed prediction with SHA-256 over the 768 actual input bytes. Follow with X, one benchmark (10 warmups and 100 invokes), task memory, 6,464 contiguous samples and exactly 100 paired window and memory records.
- Tags and hashes detect stale or interleaved records. They do not authenticate a malicious endpoint. Maintain physical custody and keep the unmodified files private. Reports carry the complete raw sensor transcript.

### Why the first credit stalled

The original application SHA-256 was `3651911749c7f749b8337e6eebf97bafeff5f6d2ac64c512e5a6f351420491b5`. Its map places `app_main` at `0x42006018`. The original ELF was unavailable. Disassembly of the matching image shows the two-second read at `0x42006672`, the armed comparison with ASCII 86 at `0x420066fe` and a shared abort call at `0x42006706`. IDF reports the return address minus three, hence `0x42006707`. The PC alone cannot distinguish timeout from an invalid byte or another branch to the same call.

The first stop-and-wait prompt is exactly 64 bytes (43 tag, 19 text, 2 CRLF). The C3 FIFO auto-sends a full packet. Immediate newline flush can be a no-op until the FIFO is writable again. A host waiting for a short packet can therefore withhold ready until panic output arrives. The collector sends V only after ready. There is no credit or hex payload yet. The extra CRLF is consistent with the panic preamble. There is no USB bus trace proving physical timing or the received byte.

An offline simulation using IDF 5.3.2 transmit and fsync functions, a busy FIFO and a host completing on short packets stalled at 64 and 128 bytes. Controls at 63 and 65 bytes completed. All four completed with console fsync. See IDF `components/hal/esp32c3/include/hal/usb_serial_jtag_ll.h` lines 164–175, `components/esp_driver_usb_serial_jtag/src/usb_serial_jtag_vfs.c` (tx_char and fsync) and `components/newlib/abort.c`. The C++ regression fixture uses a simulated endpoint with the firmware command loop.

The armed firmware now flushes stdio and calls console fsync before waiting for a command or chunk. The original two-second per-character deadline still applies. A tagged `EDGE_FAIL` reports stage, zero-based row, hex digit offset, received code and read wait in microseconds. A negative digit or RX code means no digit or no byte. Flush diagnostics are best effort. Any failure ends the attempt without benchmark or live data. Preserve the logs, including unexpected bytes. A new attempt needs a new context and a manual reset.

### Empty transport lines

Both paths tolerate up to two consecutive empty LF or CRLF lines between tagged records, with a total limit of 64 per session. Empty lines stay in the raw log and sealed transcript. They never authorize a chunk or restart the five-second record timeout. Extra lines outside the session, spaces, tabs, bare CR, tagged empty messages, wrong tags and out-of-order records fail validation. If collection stops after ready, preserve the unmodified files and start a fresh attempt. Never insert an `EDGE_NEXT` by hand.

## 4. Replay and decide

Use the repository reviewer in the locked Linux environment. Keep the kit and attempt immutable during review. A trusted operator retains a separate private receipt outside both directories. Never take trust anchors from the submitted evidence alone. A checksum cannot authenticate a board, an operator or a replacement of both evidence and receipt.

| When | Record in the independent JSON receipt |
|---|---|
| Before capture | `campaign_id`, `device_id`, `context_sha256` of the predeclared kit context. Retain the kit inventory pin separately. |
| At acquisition | `raw_sha256` and `discovery_sha256` from the original bytes. Set `evidence_kind` to `physical` only after checking device custody, programming record, clock and power notes. |
| After packaging | `results_sha256` of the completed `RESULTS.sha256` inventory. |

Use lowercase SHA-256 hex strings. Keep notes and decisions outside new attempts. For a **new** physical run only, use a preflighted kit with the updated telemetry collector. Set `RUN` to the attempt directory containing the copied context and both original logs. Verify the acquisition hashes against the independent record before producing reports. Preserve all failed attempts.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
python "$KIT/measurement/telemetry.py" "$RUN/raw.log" \
  --device-id lab-c3-01 --evidence-kind physical \
  --build "$KIT/esp32c3/build/acceptance.json" \
  --context "$RUN/context.json" --output "$RUN/report.json"
python -m deployment.measurements "$RUN/report.json" --output "$RUN/campaign.json"
(cd "$RUN" && set -C && sha256sum context.json raw.log discovery.log report.json campaign.json > RESULTS.sha256)
sha256sum "$RUN/RESULTS.sha256"
```

For **archived PR #25** skip all generation. Use the original six-entry results inventory including `decision.txt`. The operator receipt additionally contains `legacy_evidence_sha256` from the retained report seal and a `notes` object mapping each original sidecar name (`flash-verify.txt`, `flash-write.txt`, `programming-notes.txt`, `lab-notes.txt`) to its independently retained checksum. This path requires the untagged legacy report and byte-exact reproduction of the old decision. It cannot override a simulated origin.

For either review use the completed external receipt and the previously recorded kit pin.

```bash
python -B scripts/review_c3_usb.py --kit "$KIT" --kit-sha256 "$KIT_SHA256" \
  --receipt "$RECEIPT" "$RUN"
```

Require exit zero, `validation_disposition=matched` and `measured_feasible`. Any disagreement across the 40 ordered validation rows rejects the attempt and reports the indices. Investigate separately without editing evidence. Review rechecks application and build inputs, boot identity, the complete transcript, golden parity, live classes, C++ preprocessing, continuity, memory, timing and the 256 KiB whole-image cap. The decision applies only to this synthetic workload and physical context. No energy claim without synchronized measurements.
