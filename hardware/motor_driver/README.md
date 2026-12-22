# Motor driver (Makerbase XDrive Mini)

Each of the 12 joints has one Makerbase (MKS) XDrive Mini. It is not an official ODrive; it runs a custom firmware based on ODrive 0.5.1.

> Do not flash official ODrive firmware and do not run `odrivetool dfu` without a file. Always name the firmware file from this folder.

## Specification (as used on this robot)

| Item | Value |
|---|---|
| Axes | 1 (one motor per board) |
| Firmware | custom, based on ODrive 0.5.1 (`firmware/CustomFirmware.*`) |
| Added feature | encoder value sent automatically (CAN, 50 Hz) |
| Encoder | onboard AS5047, SPI absolute, 14 bit (16384 cpr). Offset calibration at every boot |
| Interface | CAN 250 kbit/s (ODrive CAN Simple protocol), USB for setup |
| Node ids | hip-pitch, knee 0x10–0x17; hip-roll 0x18 0x19 0x20 0x21 |
| Bus voltage trips | undervoltage 18 V, overvoltage 56 V (battery 6S 22.2 V) |
| Current limit | 20 A (`current_lim`), measuring range 60 A (`requested_current_range`) |
| Brake resistor setting | 2 Ω |
| Setup tool | `odrivetool` (Python package `odrive==0.5.1.post0`) |

The ratings of the board itself (maximum current and voltage) are the manufacturer's. The table shows the settings of this robot.

## Files

| File | Content |
|---|---|
| `firmware/CustomFirmware.hex` | firmware for `odrivetool dfu` |
| `firmware/CustomFirmware.bin` | firmware for `dfu-util` (recovering a board that does not boot) |
| `firmware/CustomFirmware.elf` | the same firmware as ELF |
| `config/hip_roll.txt` | settings of the hip-roll actuator (5010 360KV, 36:1) |
| `config/hip_pitch.txt` | settings of the hip-pitch actuator (DJI 6010 130KV, 20:1) |
| `config/knee.txt` | settings of the knee actuator (DJI 6010 130KV, 16:1) |
| `config/backups/*.json` | the `odrivetool backup-config` files those settings were read from |
| `config/odrive_config.txt` | command list from an older memo (reference only, its gains are out of date) |

The setting files are command lists to type line by line in `odrivetool`. Values that differ between the three actuator types are collected in the "DIFF" block at the top of each file; everything below it is identical in all three.

## Settings per actuator

Different:

| Item | hip-roll (5010) | hip-pitch (6010) | knee (6010) |
|---|---|---|---|
| Velocity gain `vel_gain` | 0.00507 | 0.00593 | 0.00926 |
| Gear ratio N | 36 | 20 | 16 |
| Velocity limit `vel_limit` | 200 | 200 | 200 (from the hip-pitch driver) |
| Regeneration current limit `dc_max_negative_current` | −8 A | −8 A | −8 A (from the hip-pitch driver) |
| Phase resistance `phase_resistance` | 0.211 Ω | 0.200 Ω | 0.200 Ω |
| Phase inductance `phase_inductance` | 65 µH | 94 µH | 94 µH |
| Pole pairs `pole_pairs` | 7 | 10 | 10 |
| Node ids | 0x18 0x19 0x20 0x21 | 0x10 0x12 0x14 0x16 | 0x11 0x13 0x15 0x17 |

Identical:

| Item | Value |
|---|---|
| Position gain `pos_gain` | 33.3 |
| Velocity integrator gain | 0 |
| Current limit / measuring range | 20 A / 60 A |
| Torque constant setting | 0.04 |
| Calibration current | 5 A |
| Encoder | SPI absolute (AS5047), 16384 cpr, bandwidth 3000 |
| Homing trajectory limits | velocity 70, acceleration 250, deceleration 170 |
| Voltage trips | 18 V / 56 V |
| Brake resistor | 2 Ω |
| CAN | 250 kbit/s |
| At boot | encoder offset calibration, then closed loop |

Notes:

- The three velocity gains are the values in use, confirmed by the builder (2026-12-09). Position gain 33.3 and integrator gain 0 are the same on all drivers.
- Phase resistance and inductance are measured by the driver during calibration. Hip-pitch and knee use the same motor, so they are the same.
- No backup of a knee driver exists. Its velocity limit and regeneration current limit are copied from the hip-pitch driver; check them on a knee driver.
- Backups: `xdrive_node0x18_FRroll.json` and `xdrive_node0x19_FLroll.json` hold the hip-roll settings. `xdrive_node0x12_RRhip.json` holds the hip-pitch settings in use (gain 0.00593, 10 pole pairs). `xdrive_node0x12_RRhip_old.json` is an older save of the same driver from before the per-type gains (gain 0.00507, 7 pole pairs, velocity limit 140, regeneration limit −3 A); do not restore it.

## How the gains were chosen

The gains were calculated from the PD controller of the simulation (Kp 20 N·m/rad, Kd 0.6 N·m·s/rad at the joint), so every joint has the same nominal stiffness and damping as in training:

```
pos_gain = Kp / Kd = 20 / 0.6 = 33.3 (1/s)
vel_gain = 2π · Kd · torque_constant / (N² · Kt)
```

- `torque_constant` is 0.04 N·m/A on all drivers. It is a generic setting, not the motor's constant.
- Kt is the real torque constant, 8.27 / KV: 0.0636 N·m/A for the 6010 130KV, 0.0230 N·m/A for the 5010 360KV.
- The firmware converts the torque command into current with 0.04, so the real torque is larger or smaller by Kt / 0.04 (6010 × 1.59, 5010 × 0.575). The formula takes that into account.

| Joint | N | Kt | vel_gain | Joint stiffness / damping |
|---|---|---|---|---|
| hip-roll | 36 | 0.0230 | 0.00507 | 20.0 N·m/rad / 0.60 N·m·s/rad |
| hip-pitch | 20 | 0.0636 | 0.00593 | 20.0 / 0.60 |
| knee | 16 | 0.0636 | 0.00926 | 20.0 / 0.60 |

If `torque_constant` is changed to the real Kt, the velocity gains must be recalculated (multiply by Kt / 0.04).

## Relation to the simulation

The simulation uses the same single PD pair for all joints (Kp 20, Kd 0.6), and the driver gains above reproduce it nominally. The real loop still behaves differently (delay, friction, backlash, current loop), so the model was also matched to the robot through measured behaviour:

- chirp tests in the air fixed friction, delay, backlash and rotor inertia per joint type ([`../../docs/cheondung_actuator_fit_log.local_copy.md`](../../docs/cheondung_actuator_fit_log.local_copy.md));
- the walking comparison of 2026-12-07 put the effective damping of hip-pitch and knee at about 0.25 × the nominal Kd ([`../../docs/cheondung_touchdown_diag_2026-12-07.md`](../../docs/cheondung_touchdown_diag_2026-12-07.md));
- training since S2R11 randomizes that damping factor (hip-pitch and knee 0.2–0.5, later 0.3–0.8; hip-roll 1.0).

These are fitted effective values of the whole loop, not driver settings.

## Setup and recovery (short)

1. Connect one driver only by USB.
2. Save its present settings first: `odrivetool backup-config xdrive_before.json`
3. Restore settings: `odrivetool restore-config config/backups/xdrive_node0x12_RRhip.json`, then set the node id and run `odrv0.save_configuration()`
4. Without a backup, type the lines of `config/hip_roll.txt`, `hip_pitch.txt` or `knee.txt` for that joint type.
5. Reinstall the firmware: `odrivetool dfu firmware/CustomFirmware.hex`
6. For a board that does not boot, enter DFU mode and run `dfu-util -a 0 -s 0x08000000:leave -D firmware/CustomFirmware.bin`

## Protecting the firmware

In December 2026 one driver stopped answering: a part of its firmware flash (the interrupt vector table) had been zeroed. The likely cause is a flash write during a power cut; this is not proven. Writing the firmware and the settings again repaired it.

Since then two things are set in the option bytes of the STM32F405 on the four hip-roll drivers:

- **Brown-out reset at 2.7 V** (off from the factory): the chip stops in time when the supply drops.
- **Write protection of sectors 0–5**, which hold the firmware. The settings are in sectors 10–11 and stay writable.

`robot/drive_tools/xdrive_protect.sh` does both, with a backup before and a check after. Know this before you use it:

- Writing option bytes restarts the driver. With battery voltage connected, the start-up calibration **turns the motor**.
- Never change the second option byte (`AA`, no read protection). The value `CC` locks the chip for good.
- A protected sector accepts a write without an error but does not change. After writing firmware, read it back and compare. To install new firmware, remove the protection first.

## Licence

The firmware binary is a third-party build based on ODrive 0.5.1 (MIT licence, ODrive Robotics) and is not covered by the licences of this repository.
