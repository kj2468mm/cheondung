# Robot code

## `pi/` — Raspberry Pi 4B (control)

| File | Role |
|---|---|
| `can_do_rl_f.py` | Entry point. Driver check → homing → stand up → policy mode. `CTRL_VER` shows the version (now RL33) |
| `rl_ctrl.py` | 50 Hz control loop: observations, policy, command handling, safety stop, logging, telemetry to the controller |
| `rl_io.py` | CAN input and output: encoders and IMU in, joint targets out, joint angle ↔ motor angle |
| `rl_policy.py` | Runs an exported policy (`policy_*.npz`) with numpy only |
| `rl_odo.py`, `rl_slip.py` | Leg odometry, slip detection |
| `leg_body_guard.py` | Joint limits that keep the legs from hitting the body |
| `face.py` | Face display |
| `can_check.py`, `node_wiggle.py` | Bus and node check tools |
| `merge_rl_parts.py` | Joins log pieces left behind when the power was cut |
| `policy_s2r9b_29600.npz` | The walking policy on the robot now |
| `policy_emote_*.npz`, `policy_tilt_*.npz` | Gesture policies (greeting, sitting, waving) and the body-tilt policy |

- Driver nodes: hip-pitch and knee `0x010`–`0x017` (hip-pitch, knee for RL, RR, FL, FR in that order); hip-roll `0x021` RL, `0x020` RR, `0x019` FL, `0x018` FR. CAN1 at 250 kbit/s, encoders sent automatically at 50 Hz.
- IMU: CAN0 at 500 kbit/s.
- Controller UART: receives `m,vx,vz,vr,tr,tp,ty,a,h` frames, sends `<T,...>` status and `<E,code,text>` error lines. Formats: [`../docs/cheondung_telemetry_protocol_2026-12-01.md`](../docs/cheondung_telemetry_protocol_2026-12-01.md), [`../docs/controller_bridge_link.md`](../docs/controller_bridge_link.md).
- On the Pi a systemd service (`quad.service`) starts `can_do_rl_f.py` at boot. The sequence from power-on to walking is in [`../docs/startup_and_calibration.md`](../docs/startup_and_calibration.md).
- **Missing file**: the `fuc_io` module imported by `can_do_rl_f.py` (auxiliary I/O such as LEDs) is not in this repository yet. The original from the Pi will be added.

## `bridge_esp32/` — Bluetooth bridge

`main.py` for a XIAO ESP32-C3 running MicroPython. BLE towards the phone (Nordic UART service, device name `QUAD`), UART at 115200 towards the Pi.

## `jetson/` — Jetson Nano (depth)

| File | Role |
|---|---|
| `depth_pipeline.py` | D415 + D405 depth → preprocessing (reduce by 8, 80×46, out-of-range set to the far limit) → TensorRT encoder → 32 values sent to the Pi by UDP (10 Hz) |
| `depth-pipeline.service` | Autostart service for that program |
| `robot_link_addr.sh`, `robot-link-addr.service` | Keeps the fixed address so the link to the Pi works without a router |
| `make_test_encoder.py` | Builds a temporary encoder (ONNX) for speed tests |
| `depth_snapshot.py`, `depth_grab_test.py`, `depth_rate_test.py` | Camera checks |
| `rs_build.sh` | Builds librealsense 2.54.2 on JetPack 4.6 |

- Environment: L4T R32.7.1, Python 3.6, TensorRT 8.2 (CUDA memory through ctypes, without pycuda).
- Wired addresses inside the robot: Pi `10.0.0.1`, Jetson `10.0.0.2`. The packet format is in the header of `depth_pipeline.py`; the plan for the Pi side is in [`../docs/pi_depth_link_plan.md`](../docs/pi_depth_link_plan.md).
- The encoder is a placeholder with random weights; the policy does not use its output yet.

## `pi_tools/`

`drives_closed_loop.py` (writes the present position as the target and switches the drivers to closed loop), `latent_recv_test.py` and `depth_link_log.py` (receive test and logger for the Jetson packets).
