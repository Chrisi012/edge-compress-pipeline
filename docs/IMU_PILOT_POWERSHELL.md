# Manual acquisition · PowerShell 7

Read [the prospective protocol](IMU_PILOT.md) first. Use the private kit on Windows x64 with Python 3.12 and WSL Ubuntu. No hardware commands run during setup or review. Only the explicit `capture` subcommand opens a port. Keep private captures, identifiers, notes and backups outside the kit and Git.

**Replay correction.** The original smoke attempt failed (0/10). The old host path bypassed standardization. Replaying the exact C++-verified INT8 codes matched 10/10 windows diagnostically. Keep all original attempts sealed. Use the separate kit and fresh root below and repeat SMOKE before collecting sessions. Never write a new review into an old attempt.

## 1. Offline preflight

Compare the archive SHA-256 with the independent delivery pin before extraction. Extract into a fresh folder if the verified copy is unavailable. Use the same PowerShell window throughout. The kit includes Windows wheels and hashed environment lists. Use a fresh virtual environment if setting up on a second machine.

```powershell
$ErrorActionPreference = 'Stop'
$Kit = Join-Path $HOME 'Downloads/edge-imu-pilot-v1-replay-fix'
(Get-FileHash "$Kit.zip").Hash
Set-Location $Kit
Get-Content SHA256SUMS | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file).Hash -ne $expected) { throw $file }
}
$EnvDir = Join-Path $env:LOCALAPPDATA 'edge-imu-pilot-v1'
$Py = "$EnvDir/Scripts/python.exe"
if (!(Test-Path $Py)) {
    py -3.12 -m venv $EnvDir
    & $Py -m pip install --no-index --find-links wheels --require-hashes -r windows.txt
    if ($LASTEXITCODE) { throw 'Windows environment failed' }
}
$Root = Join-Path $HOME 'edge-hardware-tests/imu-pilot-v1-replay-fix'
$LinuxRoot = (wsl.exe -d Ubuntu -- wslpath -a ($Root.Replace('\','/'))).Trim()
$LinuxPy = (wsl.exe -d Ubuntu -- printenv HOME).Trim() + '/.cache/edge-imu-pilot-1e31afa/bin/python'
& $Py -B pilot.py $Root check
if ($LASTEXITCODE) { throw 'Windows preflight failed' }
wsl.exe -d Ubuntu --cd $Kit -- $LinuxPy -B pilot.py $LinuxRoot check
if ($LASTEXITCODE) { throw 'Linux preflight failed' }
```

Check both printed application digests against `usb/build/acceptance.json`. On this workstation the WSL environment is prepared. To recreate it, use Ubuntu with g++ and uv from the extracted kit directory.

```bash
uv venv --python 3.12 "$HOME/.cache/edge-imu-pilot-1e31afa"
uv pip install --python "$HOME/.cache/edge-imu-pilot-1e31afa/bin/python" --require-hashes -r linux.txt
```

## 2. Operator-only hardware preparation

Record protocol approval, the kit checksum, power, device identity and operator notes privately. With power off, confirm SuperMini GPIO6 SDA, GPIO7 SCL, common ground, 3.3 V logic and MPU6050 address 0x68. Use the native USB data port. No automated programming or erase procedure is supplied.

Before any manual programming, verify the target and preserve a checked full backup and recovery path. Stop if uncertain. For the matching 4 MB SuperMini only, follow `usb/build/flash_args` using one build set (DIO, 80 MHz). Bootloader goes at 0x0, partition table at 0x8000 and application at 0x10000. Verify all three writes independently. Save programming logs. Never mix CI or historical binaries. Close other monitors.

## 3. Smoke and collection

Record the native USB serial string exactly as reported by the OS, including punctuation. The collector matches one 303A:1001 interface. Use one pseudonym for the entire pilot.

```powershell
$Device = Read-Host 'Native USB serial number'
$Subject = 'P01'
function Start-PilotTake([string]$Slot, [string]$FreezePin) {
    $extra = @()
    if ($FreezePin) { $extra = @('--freeze', $FreezePin) }
    & $Py -B pilot.py $Root capture $Slot --subject $Subject --serial $Device @extra
    if ($LASTEXITCODE) { throw 'Stop and preserve the attempt' }
}
function Test-PilotTake([string]$Slot) {
    $pin = (Read-Host "External seal SHA-256 for $Slot").Trim().ToLowerInvariant()
    wsl.exe -d Ubuntu --cd $Kit -- $LinuxPy -B pilot.py $LinuxRoot review $Slot --pin $pin
    if ($LASTEXITCODE) { throw 'Review failed. Preserve the raw files' }
}
```

Run each line separately. Before every take, recheck the mount and record conditions. At the prompt reset once, wait for USB enumeration and press Enter within 30 seconds. Do not reconnect or reset again. Wait about 60 seconds for discovery to expire. Follow the cues. No operator should type into the USB console.

```powershell
Start-PilotTake SMOKE
```

SMOKE alone sends `?\r\n` after the unarmed ready prompt. Expect the usual two-second wait plus startup and benchmarking, no validation credits, no abort and ten live windows. Verify the four golden checks, reported timing and application digest during review. A successful stream implies the identity check passed. The firmware does not print the ID on success.

Record the printed `seal.json` digest independently before review. Retain each whole folder, including discovery, the original byte log, plan, seal and review. The log starts at the first beacon, which is also the last discovery record. Record all cues missed or other deviations without editing files.

```powershell
Test-PilotTake SMOKE
```

Optional separate negative smoke check before data collection, outside all study slots. With power disconnected, unplug the sensor. Use a manual read-only console on a new boot. After discovery and validation time out, expect `EDGE_FAIL stage=imu_init op=who_am_i_read` and no stream. Save that log separately. Reconnect only with power off. A mismatched identity must report expected and observed codes. Use the mock tests for wrong IDs and malformed validation bytes. Never short the bus or substitute arbitrary devices.

For each rotation session, allow 32 seconds of stationary calibration and three 32-second blocks. Wait for START before moving. Leave at least ten minutes and remount between sessions. All data sessions are receive-only. Run each review with the corresponding recorded seal.

```powershell
Start-PilotTake D1
Test-PilotTake D1
```

Repeat separately for D2, D3 and then V1. Do not automate the sequence. A quality failure, disturbed mount, wrong movement, timeout or lost port stops the campaign. Preserve failures and investigate offline. No replacement takes or edits under the same plan.

## 4. Freeze before confirmation

After review, create a private `freeze.txt` under `$Root`. Record the protocol and kit digests, operator, date, decisions, deviations, validation disposition and authorization to proceed unchanged. Retain the output digest externally. Do not open confirmation waveforms or analyze results until both sessions are sealed.

```powershell
wsl.exe -d Ubuntu --cd $Kit -- $LinuxPy -B pilot.py $LinuxRoot freeze
if ($LASTEXITCODE) { throw 'Freeze blocked' }
$FreezePin = (Read-Host 'External freeze SHA-256').Trim().ToLowerInvariant()
```

On a later day collect C1 and C2 separately with the frozen digest. Review once after both captures, using their independent pins.

```powershell
Start-PilotTake C1 $FreezePin
# Remount, wait and document the second setup.
Start-PilotTake C2 $FreezePin
Test-PilotTake C1
Test-PilotTake C2
```

Archive all files read-only with external digests. If returning the board to its previous state, the operator should manually restore and verify the complete original backup and retain the verification log. Technical replay checks cannot prove the identity of the physical operator, actual movement or mount independence.

## Reconstruct the kit from source

Use the unmodified `imu-deployment` archive from [main CI 52961093706](https://github.com/Chrisi012/edge-compress-pipeline/actions/runs/52961093706) as `bundle/`. Retain its manifest. In an ESP-IDF 5.3.2 Linux shell run `bash bundle/firmware/build.sh esp32c3 usb-qualification usb` followed by `python scripts/check_c3_usb_build.py bundle usb` from the checkout. Retain the matching app, bootloader, partition table, flash arguments, ELF, linker map, configuration, component lock and build reports under `usb/`. Keep the original kit since CI archives expire.

Place `deployment/imu_pilot.py` at the kit root as `pilot.py` beside `bundle/`, `usb/` and both pilot documents. The Windows acquisition environment uses NumPy 2.5.5 and pyserial 3.5. The Linux reviewer uses the LiteRT 2.4.1 subset of the Linux CPU lock and a C++17 compiler. Recreate the dependency lists and Windows wheel hashes for the selected platforms. Generate `SHA256SUMS` over every other kit file, then independently pin the ZIP. A rebuild requires a fresh campaign and pins.
