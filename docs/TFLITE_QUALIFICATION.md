# ESP32-C3 BYOM qualification runbook

## Verified fixtures

Both INT8 diagnostics from [`226fc4d`](https://github.com/Chrisi012/edge-compress-pipeline/tree/226fc4d0e6ac32394ea3a02acc74a531f7807d8e) passed on one USB-powered ESP32-C3 SuperMini (revision 0.4), one boot per fixture. Each used three inputs. All output codes were within one INT8 step of independently regenerated LiteRT 2.4.1 references.

| Fixture | Exact codes | Application Flash | Arena used | Peak internal SRAM | Invoke P50 / P95 / P99 |
|---|---:|---:|---:|---:|---:|
| MLP | 3/3 | 183,680 B | 604 B | 76,548 B | 14 / 14 / 15 µs |
| CNN | 20/24 | 189,904 B | 508 B | 76,548 B | 14 / 15 / 15 µs |

Four CNN codes were one step below the reference. Timings cover 100 calls after ten warmups on the first input. Peak SRAM combines 59,348 B of linked static RAM, including the 16 KiB arena, with 17,200 B of peak heap use.

The review checked the externally pinned inventory, both builds, complete captures and operator notes. The restoration log records a successful digest comparison of the full 4 MiB flash against the original backup. Private captures and backup remain off-repository.

This result covers only these builds and inputs. Offline replay alone leaves physical status pending. Other models, boards and live sensor workloads need separate checks. The Python tools below perform no flashing or serial I/O.

## Prepare and check the kit

Use a dedicated ESP32-C3 with native USB Serial/JTAG and 4 MB flash. Record the board, its independently known factory base MAC, power source, operator, date and kit digest. Keep captures private. Use separate directories for each model, board and attempt. Never edit a log or reuse a challenge.

1. Check the ZIP SHA-256 against its independently delivered value (`Get-FileHash .\kit.zip` with the actual filename). Extract into a fresh directory. From its root, verify `SHA256SUMS` with `sha256sum -c SHA256SUMS` on Linux or the PowerShell block below. Stop on any mismatch.
2. Select `mlp` first. Use PowerShell and Python 3.12. Record the build pin outside the kit. The offline check recomputes the app, ELF, linker map, SDK configuration, bootloader, partition table, flash arguments and source hashes. The manifest also binds the original model and ordered input and LiteRT output codes.

```powershell
Get-Content SHA256SUMS | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -ErrorAction Stop).Hash -ne $expected) { throw $file }
}
$fixture = "mlp"
$project = "$fixture/project"
$build = (Get-Content "$fixture/build.sha256").Trim()
python -B "$project/replay.py" $build check
if ($LASTEXITCODE) { throw "Stop before programming" }
```

## Manual programming and capture

Only the hardware operator should perform this section. Back up the current flash and record its digest before replacing any image. Stop if the target is wrong, secured, contains irreplaceable data or lacks a known recovery path. Close serial applications. Use a manual ESP32-C3 programmer with the exact settings in the fixture's `project/build/flash_args`. For this kit use DIO, 80 MHz and 4 MB. Select all three files from **one** build directory.

| Offset | File |
|---|---|
| `0x0` | `bootloader/bootloader.bin` |
| `0x8000` | `partition_table/partition-table.bin` |
| `0x10000` | `byom.bin` |

Verify the programmed bytes with the programmer. Close it and reset once. Re-identify the native USB port after enumeration. Use a terminal at 115200 8N1 with flow control, local echo, timestamps and reset-on-open disabled. Wait for repeated `BYOM_ARM <boot> <device>` lines. The 12 lowercase hex digits of device must match the independently recorded base MAC without punctuation. Allow five minutes from boot to send the challenge.

Set up an empty directory outside the kit. Enter the independently recorded device MAC and the observed boot identifier.

```powershell
$attempt = Join-Path $HOME ("byom-" + $fixture + "-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $attempt
$device = (Read-Host "Expected device MAC (12 hex)").Trim().ToLowerInvariant()
$boot = (Read-Host "Boot (16 hex)").Trim().ToLowerInvariant()
python -B "$project/replay.py" $build prepare $device $boot "$attempt/plan.json"
```

Record the printed plan SHA-256 independently **before** sending anything. Start **raw received bytes only** logging at a line boundary while beacons repeat. Log to `capture.bin` in the attempt directory. Include at least one full beacon and exclude ROM startup text. Paste just the 49-character line beginning with `Q` as one burst, with no newline, within five seconds of the first character. Keep the port open. Save through the newline after the tagged `END` in `capture.bin` in the attempt directory. Stop logging. Preserve the plan and raw capture immediately and record the capture SHA-256 separately.

```powershell
(Get-FileHash "$attempt/capture.bin").Hash.ToLowerInvariant()
$planPin = (Read-Host "Recorded plan SHA-256").Trim().ToLowerInvariant()
$rawPin = (Read-Host "Recorded capture SHA-256").Trim().ToLowerInvariant()
$result = python -B "$project/replay.py" $build verify "$attempt/plan.json" $planPin "$attempt/capture.bin" $rawPin
if ($LASTEXITCODE) { throw "Reject attempt and retain evidence" }
$result | Set-Content -Encoding utf8 "$attempt/replay.json"
Get-Content "$attempt/replay.json"
```

Repeat from the kit root with `$fixture = "cnn"` and a fresh boot and plan. Keep the pins, board record, build, plan, capture and replay together. Never concatenate attempts.

## Evidence contract

- Every armed record carries the boot and campaign token. The firmware hashes the running application and the embedded payload. The verifier binds the factory MAC, pins, model, ordered input hashes, indexed output chunks and transcript digest. Only LF and CRLF line endings are supported. The raw pin covers original bytes.
- Compare all signed INT8 elements to the pinned LiteRT 2.4.1 references. Maximum absolute error is one step. Rank-two outputs also require the same first maximum. Expect three inputs per fixture, three total output codes for MLP and 24 for CNN.
- Input zero is used for ten warmups and 100 timed invocations. Replay computes nearest-rank P50/P95/P99 in microseconds from all durations. Console logging is outside the timing loop. No BYOM latency limit has been added.
- The 16 KiB reserved arena is included in linked static RAM. Report used arena separately. Peak internal SRAM under the project convention adds the internal byte-addressable heap high-water usage (total less minimum free) to linked static RAM. This conservative accounting can combine heap minima reached at different times. Both the application binary and peak internal SRAM must stay within their respective 256 KiB limits.
- A complete replay reports `offline_replay_passed`. Hashes detect changes relative to trusted pins. They cannot authenticate the physical origin of a file. Hardware status stays pending until an operator reviews the actual device runs and provenance.

## Recovery

On a reset, disconnect, timeout, unexpected line, `BYOM_FAIL` or mismatch, stop and retain the entire failed attempt. Never trim, patch or resume a stream. Check the USB identity, power, build pins and terminal settings. Reconnect only before arming a **new** boot. If the application does not start, use the board's documented download mode (usually hold BOOT, tap RESET and release BOOT). Restore the verified backup or reprogram the checked matching image set manually. Avoid mass erase. Start again with new paths and a fresh token.

## Rebuild from source

In the locked Linux environment, run `python -m tests.byom_fixtures artifacts/byom --qualification` in a clean checkout. For an external model, add `--qualification` to the standalone generator. In each fresh project with ESP-IDF 5.3.2 activated, run `bash build.sh "$(cat ../manifest.sha256)"` for the fixtures or pass the generator's recorded manifest digest. Save the new build report digest separately. Each rebuild requires its own pins and new campaign.
