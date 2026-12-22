# Hardware

## Connections

![Hardware connection diagram](wiring_diagram.svg)

Details that the picture does not show:

| Link | Detail |
|---|---|
| Battery → power switch | A MOSFET switch sits in the battery line; everything below is fed from its output. |
| Battery current sensor | Matek I2C-INA-BM in the battery line (0.2 mΩ shunt; the fitted chip is an INA238). It measures the current of the whole robot |
| Current sensor ↔ Pi | I2C1: 5V → pin 2, SDA → pin 3, SCL → pin 5, G → pin 6, address 0x45. Needs `dtparam=i2c_arm=on` in the Pi's `config.txt`. The same pins would be needed by the face display (SPI3) |
| Battery → motor drivers | Battery voltage (22.2 V nominal) directly to all 12 drivers. No BMS |
| Battery → CAN HAT → Raspberry Pi | Battery voltage into the HAT's power terminal (DC 7–36 V input). The HAT converts it and feeds the Pi through the 40-pin header. The Pi has no other supply |
| Battery → 5 V buck converter | One converter feeds the Jetson Nano (barrel jack) and the Ethernet splitter (USB-C) |
| CAN HAT ↔ 12 motor drivers | `can1`, 250 kbit/s, ODrive CAN Simple protocol. Node ids: hip-pitch and knee 0x10–0x17, hip-roll 0x18 0x19 0x20 0x21. The Pi sends position targets at 50 Hz; each driver sends its encoder value at 50 Hz on its own (custom firmware feature) |
| Pi ↔ IMU | USB (serial, 460800 baud). The H30 streams acceleration, angular rate and orientation at 200 Hz. Until December 2026 an MW-AHRS on `can0` was used; `can0` is free now |
| CAN HAT ↔ Pi | 40-pin header: SPI to the two MCP2515 CAN controllers, 5 V supply |
| Motor driver → motor | Three motor phases. The encoder (AS5047) is on the driver board behind the motor, so there is no encoder cable |
| Pi ↔ XIAO ESP32-C3 | UART `/dev/ttyAMA3`, 115200 baud. Command frames to the Pi at 30 Hz, status and error lines back |
| XIAO ESP32-C3 | Bluetooth ↔ UART bridge running MicroPython (`robot/bridge_esp32/main.py`). BLE Nordic UART service, device name `QUAD`. It frames the controller's text lines with a checksum for the Pi and forwards the Pi's lines as BLE notifications |
| ESP32-C3 ↔ controller | Bluetooth LE. The controller is a web page on a phone (Web Bluetooth), repository [kj2468mm/quad-ctrl](https://github.com/kj2468mm/quad-ctrl) |
| Pi ↔ Jetson Nano | Gigabit Ethernet through the splitter, which works as a switch. Fixed addresses Pi 10.0.0.1, Jetson 10.0.0.2. The Jetson sends a 149-byte UDP packet with 32 depth values to port 5606 at 20 Hz; the Pi answers on port 5607 |
| Splitter ↔ router | For development only (ssh, file copy, internet). The robot runs without it: the Pi–Jetson link was tested with the router unplugged, also from boot |
| Jetson ↔ cameras | USB 3, both cameras at 640 × 480 depth, 30 fps |

### Inside the body

<img src="../media/cheondung_internal_wiring.jpg" width="60%" alt="Cheondung body with the top cover removed: wiring and component placement">

Top cover removed, for checking the wiring and where each part sits (photo of 2026-12-10, before the IMU was changed). From top to bottom of the
picture: the battery bay with the power and function buttons, the power wiring (XT connectors, crimped leads) above
the control boards, the Jetson Nano, the Ethernet splitter, and the D415 depth camera (the long silver housing
across the front end). The old IMU
(MW-AHRS v2, the orange module) is mounted on the removed cover lying to the right.

## CAD

- `cad/cheondung_end_f.step.zip` — full assembly STEP (design state of 2026-12-20, `cheondung_end_f_1220_links.step`, about 153 MB unpacked). Units mm, x forward / y left / z up, standing pose. Includes the Raspberry Pi 4, the Jetson Nano, the IMU housing and the battery current sensor board inside the body.
  The bodies are grouped by URDF link: 34 components in the root = `base`, 4 legs x `hip` / `thigh` / `crank` / `rodBE` / `shank` / `rodCF` / `foot`, `battery_pack` / `battery_lever` / `battery_latch`, and the two parts added after 2026-12-12 as components of their own (`H30_IMU_metal_housing`, `I2C_INA_BM_current_sensor`; both belong to `base`). STEP carries no joints.
- The URDF and the per-link meshes are in [`../description/`](../description). How the links were split and the masses assigned: [`../docs/cheondung_urdf_links_2026-11-18.md`](../docs/cheondung_urdf_links_2026-11-18.md).

## Drive train

| Joint | Motor | Reduction | Build |
|---|---|---|---|
| hip-pitch (thigh) | DJI 6010 130KV | 20:1 | planetary 5:1 (sun 10T, planet 15T, ring 40T) → 13T pulley → belt → 52T (4:1) |
| knee | DJI 6010 130KV | 16:1 | two-disc cycloid (16 lobes / 17 pins) → crank → parallel linkage. Motor angle = hip-pitch + knee |
| hip-roll | 5010 360KV | 36:1 | cycloid 18:1 → 16T → belt → 32T (2:1) |

- Joint names: hip-roll (sideways), hip-pitch (thigh) and knee. The code, the URDF and the older documents in `docs/` call the first two "roll" and "hip".
- The leg is a parallel linkage, so the knee motor sits inside the hip module (less mass at the end of the leg).
- The cycloid reducers are 3D printed. Measured play: hip-roll about 7.7°, knee about 5°, hip-pitch about 0.7°.

## Mass

11.1 kg in total (measured). One complete leg module weighs 1.575 kg (measured without the hip-roll bearings; the four legs differ by less than 10 g). The model `cheondung_mass1220.urdf` uses that: body 4.80 kg, 1.575 kg per leg. The first model `cheondung.urdf` had 5.93 kg and about 1.29 kg.

## Materials

| Part | Material |
|---|---|
| Reducer parts (gears, cycloid discs, pulleys) | PPA-CF, printed |
| Leg link frames | PA12-CF, printed |
| Everything else (body and so on) | PLA, printed |
| Feet | TPU 85A, printed |
| Parallel pins, bearings | steel |

## Electronics

| Part | Detail |
|---|---|
| Motor drivers | Makerbase (MKS) XDrive Mini ×12 (firmware based on ODrive 0.5.1 with automatic encoder messages), CAN 250 kbit/s. Specifications, firmware and settings: [`motor_driver/`](motor_driver) |
| Control | Raspberry Pi 4B + Waveshare 2-CH CAN HAT+ (drivers on `can1`). The HAT's power terminal (DC 7–36 V) takes battery voltage and feeds the Pi |
| IMU | Wheeltec / Yesense H30 (USB, 200 Hz). Mounted label up, turned 90° about the vertical axis, USB connector towards the robot's left |
| Battery gauge | Matek I2C-INA-BM (INA238). Measured: about 1.7 A standing, 3.7 A at 0.5 m/s commands, short peaks of 8 A; pack with leads 28 mΩ |
| Perception | Jetson Nano 4 GB, Intel RealSense D415 (front) and D405 (near range, mounted rotated 90° about the optical axis) |
| Internal network | gigabit Ethernet splitter (Pi ↔ Jetson) |
| Control link | XIAO ESP32-C3 (BLE ↔ UART) |
| Power | Vega 6S LiPo 22.2 V 5200 mAh 35C, 751 g, two swappable packs. Drivers and Pi (CAN HAT) on battery voltage; Jetson and Ethernet splitter on the 5 V buck converter |

## Part specifications

Values as far as they are known. "Estimated" means not measured.

### Actuation

| Part | Qty | Mass | Note |
|---|---|---|---|
| DJI 6010 130KV BLDC (hip-pitch, knee) | 8 | 230 g | 10 pole pairs |
| 5010 360KV BLDC (hip-roll) | 4 | 80 g (measured) | 7 pole pairs |
| Makerbase (MKS) XDrive Mini driver | 12 | about 30 g (estimated) | mounted behind the motor. Current limit 20 A, see [`motor_driver/`](motor_driver) |

| Joint | Reduction | Range (rad) | Torque (at 20 A, provisional) | No-load speed (22.2 V) |
|---|---|---|---|---|
| hip-roll | 36:1 | ±0.611 | 16.6 N·m | 23.2 rad/s |
| hip-pitch | 20:1 | −2.025 to 1.885 | 25.6 N·m | 15.1 rad/s |
| knee | 16:1 | −0.768 to 1.187 | 20.5 N·m | 18.9 rad/s |

Torque and speed are the calculated values used in the URDF, not measured limits. Rotor inertia and the rest: [`../description/config/actuators.yaml`](../description/config/actuators.yaml).

### Dimensions

| Item | Value |
|---|---|
| Distance between front and rear hip axes | 301.5 mm |
| Hip axis to foot tip (standing) | 245 mm |
| Foot tip radius | 12.7 mm |
| Hip-roll axis to leg plane | about 84 mm |

### Bearings and pins

| Part | Qty |
|---|---|
| 6810 | 4 |
| 6809 | 10 |
| 6807 | 2 |
| 30×47×4 | 4 |
| 6806 | 4 |
| 6803 | 13 |
| 6801 | 8 |
| 689 | 40 |
| Cycloid ring pin Ø4 (steel) | 136 |
| Parallel-linkage pin Ø7.3 × 90.8 (steel) | 8 |
| Brass standoff 6×8 | 24 |
| Carbon tube (body) | 3 |

### Electronics and other parts

| Part | Mass | Note |
|---|---|---|
| Battery, Vega 6S LiPo 22.2 V 5200 mAh 35C | 751 g (measured) | 115 Wh, no BMS, up to about 120 min per pack |
| Raspberry Pi 4B | 45 g | |
| Waveshare 2-CH CAN HAT+ | — | 2 CAN channels (MCP2515 + SN65HVD230, isolated), DC 7–36 V input that also powers the Pi |
| Jetson Nano developer kit (4 GB) | 138 g | JetPack 4.6.1 |
| Intel RealSense D415 | 64 g | front camera, table below |
| Intel RealSense D405 | 58 g | near-range camera, table below |
| IMU (Wheeltec / Yesense H30) | — | metal case, USB-C, 9 axes; the magnetometer is not used |

### Cameras

| Item | D415 | D405 |
|---|---|---|
| Principle | active infrared stereo | stereo (near range, no infrared projector) |
| Depth field of view (manufacturer) | about 65° × 40° | about 87° × 58° |
| Maximum depth resolution | 1280 × 720 | 1280 × 720 |
| Setting used on this robot | 640 × 480, 30 fps | 640 × 480, 30 fps |
| Range used on this robot | 0.30 – 3.0 m | 0.07 – 1.0 m |
| Depth unit | 1 mm | 0.1 mm |
| Connection | Jetson USB 3 | Jetson USB 3 |

Field of view and maximum resolution are the manufacturer's figures, not measured on this robot. Both cameras face forward.

Not listed yet: rated current and torque of the motors, belt data (pitch, width, length), screws, model and rating of the 5 V converter.

## What is published

Only the assembly STEP above is published as CAD. Per-part files and a bill of materials with suppliers are not included.
