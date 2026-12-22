# Robot code

## `pi/` — Raspberry Pi 4B (control)

| File | Role |
|---|---|
| `can_do_rl_f.py` | Entry point. Driver check → homing → stand up → policy mode. `CTRL_VER` shows the version (now RL64) |
| `rl_ctrl.py` | 50 Hz control loop: observations, policy, command handling, safety stop, logging, telemetry to the controller |
| `rl_io.py` | CAN input and output: encoders in, joint targets out, joint angle ↔ motor angle, IMU mounting |
| `rl_imu_h30.py` | Reader for the H30 IMU on USB (YESENSE protocol, 460800 baud, 200 Hz) |
| `imu_h30_test.py`, `imu_h30_steps.py`, `imu_h30_fake.py` | IMU checks: stand-alone test, guided hand tests with pass / fail, simulated sensor for the self-test. Do not run them while the controller runs |
| `rl_policy.py` | Runs an exported policy (`policy_*.npz`) with numpy only |
| `rl_odo.py`, `rl_slip.py` | Leg odometry, slip detection |
| `leg_body_guard.py` | Joint limits that keep the legs from hitting the body |
| `face.py` | Face display |
| `can_check.py`, `node_wiggle.py` | Bus and node check tools |
| `merge_rl_parts.py` | Joins log pieces left behind when the power was cut |
| `cmd_term.py` | Sends commands from a terminal on the Pi, handled like controller commands. It makes the robot move |
| `rl_bat_ina228.py`, `bat_ina228_test.py` | Battery gauge (INA228 or INA238 on I2C1): counts the used charge, gives charge in % (0 % = 20.5 V), minutes left, voltage and current. Used since RL64; without the sensor the program runs as before. The test script has a self-test without hardware and a timed read |
| `bat_fit.json` | Values of this robot's pack for the gauge, made by `training/analysis/logan/bat_fit.py` from a walking log (so far only the resistance) |
| `motor_r_check.py` | Winding resistance and temperature of one motor at standstill, from the rise of the battery current. **Not tried on a motor yet.** The motor twitches and its joint goes limp: robot lying or hanging, `quad.service` stopped |
| `rtemp_probe.py` | Read-only test whether the winding temperature can be computed over CAN (result: not with this drive firmware) |
| `policy_flat1_32199.npz` | The walking policy on the robot now |
| `policy_s2r9b_29600.npz` | The walking policy before it |
| `policy_emote_*.npz`, `policy_tilt_*.npz` | Gesture policies (greeting, sitting, waving) and the body-tilt policy |

- Driver nodes: hip-pitch and knee `0x010`–`0x017` (hip-pitch, knee for RL, RR, FL, FR in that order); hip-roll `0x018` RL, `0x019` RR, `0x020` FL, `0x021` FR (RL27 to RL53 had them the other way round). CAN1 at 250 kbit/s, encoders sent automatically at 50 Hz.
- IMU: H30 on USB since RL55. Before that an MW-AHRS on CAN0. Its mounting direction is `H30_MOUNT_R` in `rl_imu_h30.py`.
- Controller UART: receives `m,vx,vz,vr,tr,tp,ty,a,h` frames, sends `<T,...>` status, `<E,code,text>` error, `<W,code,text>` warning and `<P,phase,2,charge,minutes>` phase lines. Formats: [`../docs/cheondung_telemetry_protocol_2026-12-01.md`](../docs/cheondung_telemetry_protocol_2026-12-01.md), [`../docs/controller_bridge_link.md`](../docs/controller_bridge_link.md).
- On the Pi a systemd service (`quad.service`) starts `can_do_rl_f.py` at boot. The sequence from power-on to walking is in [`../docs/startup_and_calibration.md`](../docs/startup_and_calibration.md).
- **Missing file**: the `fuc_io` module imported by `can_do_rl_f.py` (auxiliary I/O such as LEDs) is not in this repository yet. The original from the Pi will be added.

## `bridge_esp32/` — Bluetooth bridge

`main.py` for a XIAO ESP32-C3 running MicroPython. BLE towards the phone (Nordic UART service, device name `QUAD`), UART at 115200 towards the Pi.

## `jetson/` — Jetson Nano (depth)

| File | Role |
|---|---|
| `depth_pipeline.py` | D415 + D405 depth → preprocessing (reduce by 8, 80×46, out-of-range set to the far limit) → TensorRT encoder → 32 values sent to the Pi by UDP (20 Hz) |
| `depth-pipeline.service` | Autostart service for that program |
| `depth_pre.py` | The preprocessing itself (numpy only), one reference for the Jetson and the simulation |
| `depth_record.py` | Recorder: both cameras at 30 fps reduced to 80×60, colour and depth pictures for films, clock comparison with the Pi, saved every 5 s. Limits the D405 exposure (4 ms, up to 16 ms in the dark), which removed most of the noise while walking |
| `depth_auto.py`, `depth-auto.service` | Records by itself while the walking policy runs (the Pi sends its phase by UDP) and restarts the USB when the cameras vanish |
| `usb_restart.py` | Restarts the Jetson's USB controller and cuts the port power for 4 s; a reboot alone does not bring the cameras back |
| `usb_blackbox.py`, `usb_hunt.sh`, `usb_hunt_guard.sh` | Tools for finding the cause of the USB hang (kernel and USB trace before a hang, repeated recordings with a temperature limit) |
| `depth_exposure_test.py` | D405 exposure test |
| `robot_link_addr.sh`, `robot-link-addr.service` | Keeps the fixed address so the link to the Pi works without a router |
| `make_test_encoder.py` | Builds a temporary encoder (ONNX) for speed tests |
| `depth_snapshot.py`, `depth_grab_test.py`, `depth_rate_test.py` | Camera checks |
| `load_test.sh` | Load test of the pipeline with supply voltage and current |
| `rs_build.sh` | Builds librealsense 2.54.2 on JetPack 4.6 |

- Environment: L4T R32.7.1, Python 3.6, TensorRT 8.2 (CUDA memory through ctypes, without pycuda).
- The service files use `/home/user/depth` as an example: put your own account there.
- Wired addresses inside the robot: Pi `10.0.0.1`, Jetson `10.0.0.2`. The packet format is in the header of `depth_pipeline.py`; the plan for the Pi side is in [`../docs/pi_depth_link_plan.md`](../docs/pi_depth_link_plan.md).
- The encoder is a placeholder with random weights; the policy does not use its output yet.

## `pi_tools/`

`drives_closed_loop.py` (writes the present position as the target and switches the drivers to closed loop), `latent_recv_test.py` and `depth_link_log.py` (receive test and logger for the Jetson packets).

## `depth_tools/` — camera recordings (run on the PC)

| File | Role |
|---|---|
| `rec_check.py` | Check of a recording: lost frames, delay, usable pixels, clock against the Pi log. `load()` returns the arrays |
| `rec_video.py` | Film of a recording: colour above, depth below, with the time in the walking log (needs ffmpeg) |
| `live_view.py` | Live pictures of both cameras in the browser of the PC, fetched through ssh |
| `walk_stats.py`, `expo_compare.py` | Usable cells and camera mounting angle while walking; comparison of two D405 exposure settings |

The recordings are not in the repository.

## `drive_tools/` — motor drivers (run on the PC)

For **one** MKS XDrive Mini connected by USB. They need the Python package `odrive`; the boot-mode scripts also need `pyusb` and dfu-util 0.11.

| File | Role |
|---|---|
| `xdrive_read.py`, `xdrive_can_props.py` | Print state, errors and settings (read only) |
| `xdrive_state.py` | State, settings backup, switch to boot mode |
| `xdrive_restore.py` | Write a settings backup, compare and save |
| `xdrive_dfu.py`, `flash_cmp.py` | Read or write the firmware in boot mode, compare it with the file |
| `xdrive_protect.sh`, `xdrive_wrp_test.py` | Brown-out reset and firmware write protection, and its test. Read [`../hardware/motor_driver/README.md`](../hardware/motor_driver/README.md) first |
