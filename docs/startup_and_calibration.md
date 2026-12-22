# Start-up, zeroing and first run

This page describes what happens from power-on until the robot walks, as implemented in `robot/pi/can_do_rl_f.py` (version RL64), and what to check on a newly built or repaired robot. It is written from the code. The robot code is tied to this robot's wiring, node ids and end stops; do not run it unchanged on another machine.

## How the zero positions are found

No joint zero is stored anywhere. At every start the program drives each joint against its mechanical end stop and takes that as the reference (homing).

| Level | What is calibrated | When |
|---|---|---|
| Motor driver | Encoder offset (electrical angle) | By the driver itself at every power-on, then it enters closed loop (driver setting, see [`../hardware/motor_driver/README.md`](../hardware/motor_driver/README.md)) |
| Joint zero | Motor position at the end stop | By the Pi program at every start (below) |
| IMU | Nothing in this program; mounting direction is a setting (`H30_MOUNT_R` in `rl_imu_h30.py`) | — |

End stop detection uses only the encoder speed: the joint is pushed with a position target that runs at most 0.6 turn ahead of the measured position, and the stop counts as reached when the speed stays below 30 % of the peak speed for 10 samples (0.3 s after the start is ignored). A joint that never moves is treated as already at the stop.

## Sequence

A buzzer and one push button on the robot are used. "Long press" is longer than 1 s, "short press" 0.2–1 s.

| Step | What the program does | Signal | Your action |
|---|---|---|---|
| 1 | Power on. The drivers calibrate their encoders (the motors move a little) and enter closed loop. The Pi boots and `quad.service` starts the program | — | Keep the legs free to move |
| 2 | Hip-pitch and knee drivers go to damping until their homing (RL60). Start check: every driver must answer and report no error, and the IMU must send data. It waits and repeats until all are fine, then beeps for 3 s and waits 1 s | Continuous beeping while something fails; error 7 on the controller, one line per failing part | Fix it, the check continues by itself. Keep clear after the long beep: homing starts |
| 3 | Hip-roll homing: the four hip-roll joints move to their end stops; the zero is set 0.8 motor turn back from the stop | 3 short beeps when done | Look at the legs. Long press = accept (long beep). Short press = repeat this homing (2 beeps) |
| 4 | Hip-roll joints go to 0. Leg homing: the knees are moved clear, then hip-pitch and knee run to their end stops; the zero is set 0.15 motor turn back. The result is compared with the previous homing of the same power-on; 4° or more apart gives warning 6 (belt skipped or leg blocked) | 3 short beeps when done | Long press = accept (long beep). Short press = repeat |
| 5 | Scan of all 12 drivers: must be in closed loop without errors | On failure: beeping, error 8 on the controller, the program stops here | Fix the driver and restart the program |
| 6 | The legs fold out to the standing pose and the drivers switch to direct position control | 2 longer beeps | Hold the robot or keep it on a stand while it stands up |
| 7 | Waits for the button | Beeps when the press is taken | Press the button (0.4 s) to start the policy |
| 8 | Policy mode, 50 Hz. The targets are faded in over 0.5 s. Starts only when the body is upright (tilt below about 25°) and sensor data is fresh | 2 short beeps. Refused for the tilt: error 5; no sensor data: error 6 | Drive with the controller. After error 5 put the robot level and press start again (button or controller), no new homing |
| 9 | Stop | Long beep | Press the button again (release first, then hold for 0.2 s; shorter presses are ignored), or tap stop twice on the controller. The drivers switch to damping |
| 10 | Stopped. The program stays alive | — | The homing button on the controller starts again from step 2 |

The policy also stops by itself when the body tilts more than about 60°, when sensor data is missing, when the battery falls below 20.0 V, or on the other conditions listed with the error codes in [`cheondung_telemetry_protocol_2026-12-01.md`](cheondung_telemetry_protocol_2026-12-01.md). Warnings (W1–W6) do not stop it. The charge shown on the controller (0 % = 20.5 V) does not stop it either.

## Checks on a new or repaired robot

Do these with `quad.service` stopped and the robot on a stand, before the first full start.

1. **Drivers.** Each driver has the settings of its joint type and its own node id ([`../hardware/motor_driver/README.md`](../hardware/motor_driver/README.md)).
2. **Bus.** `python3 robot/pi/can_check.py` shows whether all 12 drivers send encoder values. `python3 robot/pi/imu_h30_test.py` checks the IMU (its IMU part in `can_check.py` is for the old sensor on CAN).
3. **Node to joint.** `python3 robot/pi/node_wiggle.py 0x018` moves that node a little so you can see which joint it is. The program expects hip-pitch and knee on `0x010`–`0x017` in the leg order RL, RR, FL, FR, and hip-roll on `0x018` RL, `0x019` RR, `0x020` FL, `0x021` FR.
4. **Directions.** In homing, each joint must run towards its end stop, not away from it. The direction per joint is the `ccw_list` in `can_do_rl_f.py`.
5. **IMU direction.** With the robot level the gravity reading must point down (the policy refuses to start otherwise); `H30_MOUNT_R` in `rl_imu_h30.py` describes how the sensor is mounted. `python3 robot/pi/imu_h30_steps.py robot` checks the signs while you tilt the robot by hand (motors without torque).
6. **First start.** Run the whole sequence on the stand with the feet off the ground, and stop with the button.

A passive mode exists for checking sensors and joint mapping without sending anything after stand-up: set `RUN_MODE = 'check'` at the top of `can_do_rl_f.py`.

## Not covered here

- Exact end-stop positions and the angles assumed at the stops are constants in `can_do_rl_f.py` (`start_list1`, `start2`, `dist_list1`, `dist_list2`) and belong to this robot's mechanics.
- The module `fuc_io` (buzzer and button on GPIO 23) is not in the repository yet.
- Setting up the Pi itself (CAN HAT overlays, `quad.service` unit file) is not documented yet.
