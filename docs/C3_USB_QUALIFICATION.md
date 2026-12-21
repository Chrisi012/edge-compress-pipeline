# ESP32-C3 SuperMini native USB qualification

**RC1 • c3usb-v1 • physical acceptance BLOCKED.** The PR #23 capture reached the USB handshake and all four golden checks reported zero INT8 error. The 919-byte capture ends with `EDGE_VALIDATE ready\r\n\r\n` before the first credit. PR #24 captured 966 bytes with the same four passes, then a firmware abort before the first credit. Both attempts remain incomplete. Never append, trim or combine attempts. Use one fresh campaign per boot.

This procedure covers the five-class **synthetic** IMU model, 100 Hz, 128 samples, hop 64 and 40 ordered validation inputs. It cannot certify a UCI-HAR deployment, scientific performance, ESP32 hardware or either OSF paired-v2 study. Both registered outcomes remain BLOCKED.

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

The retry kit uses firmware and host source at `c22da13`. For the review shell, use a clean checkout containing that host fix, Python 3.12 and g++ with C++17. From the repository root, set KIT to the extracted kit's absolute Linux path and use a separate virtual environment outside it.

```bash
set -euo pipefail
export KIT=/absolute/path/to/extracted-kit
export VENV="$(mktemp -d)/venv"
uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --torch-backend cpu --require-hashes -r locks/x86_64-unknown-linux-gnu.txt
source "$VENV/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
(cd "$KIT" && sha256sum -c SHA256SUMS)
python "$KIT/review.py"
```

The kit's review.py is a copy of `scripts/review_c3_usb.py`. For another kit run `python scripts/review_c3_usb.py --kit "$KIT"`. The firmware directory in the measurement bundle must match the source used to build the application. Do not mix the legacy preview's collector or build with this kit.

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

Verify the physical device is lab-c3-01 and confirm the declared power and clock policy before collection. Record board revision, placement, device USB serial number, clock evidence, operator and UTC start and end in lab notes. The context uses `edge-p95-v2`, hardware `esp32c3`, runtime version `1.4.4`, precision `int8`, input shape `[1,1,128,6]` and the sdkconfig SHA-256 for `build_sha256`. Record the digest outside the attempt. For a retry, copy the template into a new directory with a new `campaign_id` of `c3usb-` followed by a fresh UUID's 32 lowercase hex digits. Never reuse the previous ID, even after a timeout.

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

From the repository checkout in Linux or WSL, set KIT and RUN to the extracted kit and completed attempt absolute paths. Use the same source revision as the collector. Keep the Windows log byte-for-byte, check its hash against the operator's record and compare the predeclared context. For a fresh retry, use the separately pinned new context. Run with the locked CPU environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
(cd "$KIT" && sha256sum -c SHA256SUMS)
python "$KIT/measurement/telemetry.py" "$RUN/raw.log" \
  --device-id lab-c3-01 --build "$KIT/esp32c3/build/acceptance.json" \
  --context "$RUN/context.json" --output "$RUN/report.json"
python -m deployment.measurements "$RUN/report.json" --output "$RUN/campaign.json"
python "$KIT/review.py" "$RUN" | tee "$RUN/decision.txt"
(cd "$RUN" && sha256sum context.json raw.log discovery.log report.json campaign.json decision.txt > RESULTS.sha256)
```

Run `python "$KIT/review.py"` without a run directory for offline kit verification only. The final review checks the source panel, build and raw transcript, C++ versus Python preprocessing, host disagreements and the repository's strict resource assessment. Review all disagreements separately. Preserve the 256 KiB whole-app cap, reserved vs used arena, linked RAM plus heap high-water accounting, stack minima, latency tails, both end-to-end delay series and continuity counters. The prior P95 and jitter observations are descriptive. No energy claim without synchronized measurements. A clean host replay alone is insufficient for release.
