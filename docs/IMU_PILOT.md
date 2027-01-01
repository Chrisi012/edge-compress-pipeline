# Real IMU pilot v1 · prospective protocol

**Prepared, no device data collected.** The question is whether one ESP32-C3 SuperMini and one MPU6050 can record repeatable, labelled bench rotations with intact timing. The operator moves a rigid fixture. This is separate from the OSF studies and the synthetic IMU qualification. Neither classifier accuracy nor deployment feasibility is an endpoint.

The [PowerShell runbook](IMU_PILOT_POWERSHELL.md) uses the [post-merge build inputs](https://github.com/Chrisi012/edge-compress-pipeline/actions/runs/52961093706) at `1e31afa`. The app uses GPIO6 SDA, GPIO7 SCL and native USB. It waits out the unarmed 60-second discovery period. There is no Q challenge or V validation panel. The five-class synthetic model is only a load and replay check. Its predictions never assign movement labels.

## Fixture and independent sessions

Mark the sensor's physical +X and +Y directions on a rigid, nonconductive carrier. Keep +Z up at rest. Secure the board and cable with enough slack for small rotations. Mark neutral and ±25° on a guide. Use the same board, mount design, operator pseudonym, USB power and room conditions. Log setup, ambient conditions, UTC, orientation, resets and deviations. Let the powered assembly settle for two minutes before the first capture and after a power cycle.

For every session remove and remount the assembly, recheck the axes and make a fresh boot. Record each session as a separate uninterrupted file. Space sessions at least ten minutes apart. Put confirmation on a later day. This tests repeatability for one setup, not generalization to new people or boards.

| Slot | Role | Order of rotations |
|---|---|---|
| SMOKE | Excluded, stationary | None |
| D1 / D2 / D3 | Development | XYZ / YZX / ZXY |
| V1 | Validation | XZY |
| C1 / C2 | Untouched confirmation | YXZ / ZYX |

Each order contains **roll** about sensor X, **pitch** about Y and **yaw** about Z. Start level, rotate smoothly to +25°, back through neutral to −25°, then return to neutral. Aim for one cycle every two seconds using a visible timer. Keep the other axes still. Follow the on-screen cues. Do not label by the observed signal or model output.

## Timing, calibration and labels

The original `raw.log` contains firmware-reported samples before host processing. These are scaled readings, not register dumps. Fields follow `EDGE_IMU,timestamp_us,sequence,ax,ay,az,gx,gy,gz`. The timestamp is the ESP timer in microseconds since boot immediately before the I²C read. Sequence numbers start at one. Acceleration includes gravity in g. Gyroscope readings are in °/s. The signed sensor mapping is [+1,+2,+3]. Host UTC times bound the attempt but are not synchronized sample clocks.

Use 100 Hz, 12,800 samples (128 seconds), 128-sample windows and hop 64. All sample ranges below are inclusive.

1. Rest flat for samples 1–3,200. Discard 1–512 from calibration. Estimate each gyro axis bias as the arithmetic mean of samples 513–2,560. On 2,561–3,200 calculate the independent stationary check mean minus this bias. Save both vectors in °/s. This is a within-session stability check.
2. Keep the bias as metadata only. The optional correction for a future, separately approved analysis would subtract that session's three offsets from corresponding raw gyro channels before any rotation or unit conversion. This pilot applies **no correction**. Never pool offsets across sessions or change the accelerometer, scaler, firmware or replay.
3. Three 32-second blocks follow. Each gives 512 preparation samples, 2,048 motion samples and 640 return-to-rest samples. The motion ranges are 3,713–5,760, 6,913–8,960 and 10,113–12,160. Ignore 128 samples at each motion boundary for reaction time. Keep only the 27 whole windows per movement listed in `review.json`. Rest and transitions have no class. Cues approximate physical onset. Preserve deviations in the operator notes.

## Predeclared pilot decisions

These are proposed acquisition screens, separate from existing acceptance gates. Record approval and the kit digest before collection. Do not adjust them from confirmation observations.

- **Smoke.** Check a fresh unarmed boot, four golden checks within the original one-step tolerance, no aborted startup after the noise probe, a benchmark and ten continuous live windows (704 samples). The measured host wait includes setup and benchmarking. It cannot certify the exact two-second firmware timeout. Host deadline and wrong-identity fault tests remain separate.
- **Integrity.** Require the correct build and original seals, independent boots, unique signals, exactly 199 complete live windows per movement session, no gaps, drops or I²C errors, maximum interval error ≤5,000 µs, no near-rail sample (absolute acceleration <1.99 g and gyro <249 °/s), and unchanged 256 KiB application and SRAM limits. The half-period rule matches the existing discontinuity guard. Require all host Python/C++ INT8 codes and all replayed live winners to agree. A disagreement blocks the pilot and must be investigated separately from signal quality.
- **Stationary.** Over samples 513–3,200 require per-axis acceleration means within 0.1 g of [0,0,1] and population SD ≤0.03 g. Require each gyro SD ≤0.5 °/s, absolute bias ≤5 °/s and absolute check residual ≤0.5 °/s. These screen for tilt, movement and drift. They are operational choices, not sensor specifications.
- **Motion.** A ±25° sinusoid at 0.5 Hz gives about 56 °/s RMS angular speed. Require gyro population SD of 25–90 °/s on the commanded axis and at least twice each other axis over the retained interval.
- **Decision.** All checks and operator adherence must pass for every required session. Report failed and incomplete attempts. A failed gate stops progression. Preserve the campaign and document any new protocol separately. Never replace a failed confirmation take, optimize on it or count overlapping windows as independent observations.

Only D1–D3 may inform exploratory choices. V1 checks a fixed candidate procedure. Freeze decisions and report hashes before collecting C1 or C2. Keep both captures sealed until both exist. Review each once against the same frozen criteria. No fitting, model selection or accuracy comparisons are part of this pilot. Any future classifier must group all windows from each session together and fit preprocessing only on development sessions.
