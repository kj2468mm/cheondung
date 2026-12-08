# Cheondung — depth cameras on the Jetson Nano: poses and plan (2026-12-01)

## Camera poses (KJ confirmed 2026-12-01: "exactly right, base the code on this")

Source: camera bodies in the assembly STEP (`d415.step`, `d405.step`, CAD mm). Converted to the URDF base frame: origin = hip-plane centre (CAD 158.95, −54.5, 308.7 mm); x forward (depth-camera end), y left, z up. Standing pose q = 0 puts the ground 245 mm below the hip plane.

| | D415 | D405 |
|---|---|---|
| Mount | front edge of the top plate | between the front legs, below the D415 |
| Origin in base frame [mm] | (231.2, 20.1, 83.4) = left IR imager (depth origin) on the front face | (214.4, 0.0, −7.4) = front-face centre (lens not modelled) |
| Optical axis | (0.932, 0.001, −0.363), 21.3° below horizontal | (0.643, 0, −0.766), 50.0° below horizontal |
| Lens height standing | ≈ 328 mm | ≈ 238 mm |
| Depth FOV H × V | 65° × 40° | 87° × 58° |
| Ground seen (from base centre, standing) | +0.60 m outwards (axis hits the ground at +1.07 m) | +0.26 to +0.85 m (good range ≤ 0.5 m, so about +0.26 to +0.65 m) |
| Notes | IR baseline 55.0 mm, RGB 15 mm from the left IR (both match the D415). Left IR is on the robot's left | The connector face points up (KJ). The image roll about the optical axis comes from the S1 floor calibration |

Rotation base ← camera optical frame (columns: x image right, y image down, z forward). Upright mounting is assumed; check the D405 roll in S1.

```
R_415 = [[ 0.0009, -0.3629,  0.9318],
         [-1.0000,  0.0000,  0.0010],
         [-0.0004, -0.9318, -0.3629]]
R_405 = [[ 0.0000, -0.7659,  0.6429],
         [-1.0000,  0.0000,  0.0000],
         [ 0.0000, -0.6429, -0.7659]]
p_base = R · p_cam + t        (t = origin above, in m)
```

**What this means for the policy scan.** The scan covers base −0.5 to +0.5 m. Standing, the D415 sees none of it directly: everything comes from a map that is filled while the terrain is still 0.6 m or more ahead. The D405 covers the front half of the grid live.

Figures: `cheondung_camera_poses.png`, `cheondung_camera_nose.png` (session outputs, 2026-12-01).

## Target output (same as the sim height scan, rough_env_cfg.py)

- **Grid:** 1.0 × 0.6 m at 0.1 m = 11 × 7 = 77 points, centred on the base, yaw-aligned only.
- **Value:** h = clip(z_base − z_ground − 0.5, −1, 1).
- **Rate:** 50 Hz.
- **Must match:** the point ordering and sign of the Isaac GridPatternCfg.

## Structure (decided)

- **Cameras:** D415 first. Add the D405 after S3.
- **Roles:** the Pi keeps real-time control (CAN, IMU, policy). The Nano only does perception.
- **Link:**
  - Wired Ethernet UDP through the Anyport AP-GLAN12SP 1:2 splitter (needs 5 V USB-C power).
  - Test it with temporary addresses (Pi 10.0.0.1, Nano 10.0.0.2) and ping.
  - If the two output ports are isolated, cable the Pi and the Nano directly.
- **Pi → Nano at 50 Hz:** time, roll/pitch/yaw, leg odometry vx/vy/wz, base height. Neither camera has an IMU.
- **Nano pipeline:**
  1. Capture with pyrealsense2 (depth 424×240 @ 30, decimation/spatial/temporal filters).
  2. Turn depth into camera points.
  3. Transform camera → base → gravity-aligned yaw frame, using the Pi IMU interpolated to the frame time.
  4. Update a 2.5D map in the odometry frame: 3 × 3 m, 2–5 cm cells, height + confidence + decay. Re-reference the height to the stance-foot plane.
  5. Sample the 77 points at the current odometry pose. This compensates the depth latency (about 60–70 ms).
  6. Fill empty cells and send a valid mask.
- **Nano → Pi:** UDP packet (seq, capture time, 77 floats, mask).
  - The Pi keeps the latest map.
  - If the map is older than 200 ms, the Pi switches to the blind policy and sends a new warning code (e.g. E10 depth stale).
- **Policy:** a new scan student (proprioception + noisy scan), warm-started from the current S2R student. Add the real map errors to training: noise, drift, missing cells, older rear cells, 50–150 ms latency, dropouts.

## Stages

| stage | work | pass |
|---|---|---|
| S0 | Nano: JetPack 4.6, librealsense from source (RSUSB + CUDA), check both cameras' fps, power 5 V 4 A, heat | 30 fps on both |
| S1 | Extrinsics: CAD values above + floor plane fit (also fixes the D405 image roll) | floor height ±1 cm |
| S2 | Single-frame height map → UDP → PC viewer (pyqtgraph) | flat floor / box / stairs look right |
| S3 | Pi state stream + map fusion with odometry | stair heights stay stable while walking |
| S4 | Pi receiver + logging only (blind policy) | real map logs → noise model |
| S5 | Sim noise from S4 → train the scan student → deploy with fallback | better on stairs, safe switch on dropouts |
