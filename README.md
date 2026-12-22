# Cheondung (천둥)

A 12-DOF quadruped robot designed and built from scratch, together with all the code used to make it walk with reinforcement learning.
The repository holds the hardware (CAD, URDF), the code that runs on the robot (Raspberry Pi, Jetson Nano, ESP32), the training code (Isaac Lab), the analysis tools and the engineering notes.

"Cheondung" is Korean for "thunder".

<p align="center">
  <img src="media/cheondung_walk.gif" width="48%" alt="Cheondung walking with the learned policy">
  <img src="media/cheondung_indoor_run.gif" width="48%" alt="Cheondung running fast across an indoor lobby">
</p>

<p align="center">
  <img src="media/cheondung_run.gif" width="48%" alt="Cheondung running in a straight line on a road">
  <img src="media/cheondung_push.gif" width="48%" alt="Cheondung staying on its feet when shoved by hand">
</p>

<p align="center">
  <img src="media/cheondung_rear.jpg" width="48%" alt="Cheondung rear view">
</p>

Videos: [`media/`](media) — [1](media/video_2236.mp4) · [2](media/video_2273.mp4) · [3](media/video_2400.mp4) · [4](media/video_2403.mp4) · [5](media/video_2406.mp4) · [6](media/video_2410.mp4)

## At a glance

| Item | Value |
|---|---|
| Degrees of freedom | 12 (hip-roll, hip-pitch, knee per leg) |
| Mass | 11.1 kg (with battery) |
| Standing height | about 240 mm (245 mm from the hip axis to the foot tip) |
| Motors | hip-pitch, knee: DJI 6010 130KV ×8; hip-roll: 5010 360KV ×4 |
| Reduction | hip-pitch 20:1 (planetary 5:1 + belt 4:1), knee 16:1 (cycloid), hip-roll 36:1 (cycloid 18:1 + belt 2:1) |
| Motor drivers | Makerbase (MKS) XDrive Mini ×12 (firmware based on ODrive 0.5.1), CAN 250 kbit/s |
| IMU | Wheeltec / Yesense H30, USB, 200 Hz |
| Control computer | Raspberry Pi 4B + Waveshare 2-CH CAN HAT+ (policy at 50 Hz) |
| Perception computer | Jetson Nano 4 GB + Intel RealSense D415 and D405 (depth, in preparation) |
| Remote control | web page on a phone (Web Bluetooth) → ESP32-C3 bridge → UART → Pi |
| Battery | Vega 6S LiPo (22.2 V) 5200 mAh 35C, current sensor (INA238) in the battery line |
| Materials | reducer parts PPA-CF, leg link frames PA12-CF, everything else PLA, feet TPU 85A (all 3D printed) |
| Training | Isaac Lab 3.0, rsl_rl PPO, teacher–student, actuator model fitted to chirp tests on the robot |

## Connections

![Hardware connection diagram](hardware/wiring_diagram.svg)

- The Pi reads the joint encoders and the IMU at 50 Hz, runs the policy and sends joint position targets.
- The motor drivers close the position loop.
- Photo of the wiring and component placement inside the body: [`media/cheondung_internal_wiring.jpg`](media/cheondung_internal_wiring.jpg).
- The Pi is powered through the CAN HAT from battery voltage; a 5 V buck converter feeds the Jetson and the Ethernet splitter. The router is for development only. Details of every link: [`hardware/README.md`](hardware/README.md).
- The Jetson reduces two depth images to 32 numbers and sends them to the Pi. Today the link, the inference path and an automatic recorder exist; the walking policy does not use these values yet.
- The wiring photo was taken before the IMU was changed (December 2026).

## Folders

| Folder | Content |
|---|---|
| [`hardware/`](hardware) | Assembly CAD (STEP), drive train, electronics, part specifications, motor driver firmware and settings |
| [`media/`](media) | Photos and walking videos |
| [`description/`](description) | URDF, meshes, actuator data (29 links, 12 driven joints, 16 mimic joints of the parallel linkage) |
| [`robot/pi/`](robot/pi) | Control code that runs on the Pi and the deployed policy files |
| [`robot/bridge_esp32/`](robot/bridge_esp32) | Bluetooth ↔ UART bridge (XIAO ESP32-C3, MicroPython) |
| [`robot/jetson/`](robot/jetson) | Depth camera pipeline (capture → preprocessing → TensorRT → send to the Pi), service files |
| [`robot/pi_tools/`](robot/pi_tools) | Check and test scripts for the Pi |
| [`robot/depth_tools/`](robot/depth_tools) | PC scripts for the camera recordings (check, film, live view) |
| [`robot/drive_tools/`](robot/drive_tools) | PC scripts for one motor driver on USB (state, settings, firmware protection) |
| [`training/isaaclab_cheondung/`](training/isaaclab_cheondung) | Isaac Lab task (environments, rewards, actuator model, terrain, curriculum) |
| [`training/isaaclab_scripts/`](training/isaaclab_scripts) | Evaluation, export and job queue scripts |
| [`training/analysis/`](training/analysis) | Robot log analysis, simulation–robot comparison, result tables |
| [`docs/`](docs) | Design, test and result notes |

The controller web page lives in its own repository: [kj2468mm/quad-ctrl](https://github.com/kj2468mm/quad-ctrl)

## How it was trained

1. **Actuator model.** The joints of the real robot were driven with chirp signals and the simulation was fitted to those logs (friction, delay, backlash, rotor inertia). See [`docs/cheondung_actuator_fit_log.local_copy.md`](docs/cheondung_actuator_fit_log.local_copy.md).
2. **Teacher–student.** A teacher that sees the terrain is trained first and then distilled into a student that uses proprioception only.
3. **Rounds against robot logs (S2R rounds).** Walking logs from the robot are compared with simulation replays by touchdown speed, approach angle, swing height and speed tracking. Whatever differs goes back into the rewards and the randomization, and the policy is trained again. The changes of each round are listed in [`docs/version_history.md`](docs/version_history.md).

4. **Separate policies.** One policy for everything did not work: softness on flat ground and climbing ability pulled against each other. The plan is now four policies — normal walking, low stairs, high steps up, steps down.

## Where it stands (2026-12-23)

| Policy | State |
|---|---|
| Normal walking | Flat1 32199 is on the robot since 2026-12-22 (before: S2R9b 29600). On an indoor floor it moved as in simulation and recovered from side pushes. Flat2 reaches about 1.2 m/s in simulation but tracks slow commands worse; Flat3, which should repair that, is in training |
| Low stairs | reaches about 12 cm stairs and 18–20 cm single ledges (simulation) |
| High steps up | goal: continuous 25 cm stairs on a 0.31 m tread. Not reached; most robots climb 20 cm steps, the limit is about 23 cm (simulation) |
| Steps down | goes down continuous stairs up to about 24 cm, no tip-overs up to 20 cm (simulation) |
| Depth cameras | the link runs and walks are recorded automatically to build the camera model for simulation. The Jetson's USB controller sometimes hangs (recovered automatically, cause not found). The training of the camera policy is paused |

## How to use

See the README of each folder.

- Putting the training code into Isaac Lab: [`training/README.md`](training/README.md)
- Robot code layout: [`robot/README.md`](robot/README.md)
- Start-up sequence, zeroing and first-run checks: [`docs/startup_and_calibration.md`](docs/startup_and_calibration.md)
- Hardware: [`hardware/README.md`](hardware/README.md)

## Status and warnings

- This is a personal project in progress. The code holds no paths of the development PC; the Isaac Lab location and the log folders are set by environment variables or a settings file ([`training/README.md`](training/README.md)).
- The robot code is tied to this robot's wiring, node numbers and zero positions. Running it unchanged on another machine is dangerous.
- The notes in `docs/` were written while working, so later changes may have overtaken them. For the current state, go by the last rows of `docs/version_history.md`.

## Licence

Open source. The exact scope is in [`LICENSES/`](LICENSES/README.md).

| Part | Licence |
|---|---|
| Code (`robot/`, `training/`) | BSD-3-Clause |
| Hardware (`hardware/`, `description/`) | CERN-OHL-P-2.0 |
| Documents, photos, videos (`docs/`, `media/`) | CC BY 4.0 |

Models of purchased parts inside the assembly STEP (RealSense cameras, Raspberry Pi, Jetson Nano, motors and so on) belong to their manufacturers and are not covered. The same holds for the motor driver firmware build.

## Credits

- The training code follows the structure of the velocity-tracking task of [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause) and keeps the licence notices of those files.
- The reinforcement learning implementation is [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
