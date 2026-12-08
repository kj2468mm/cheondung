# Cheondung URDF: link split, drive train, mass, URDF, training (2026-11-18 to 11-19)

Reference CAD: the assembly STEP (523 solids, battery included). Units mm, x forward / y left / z up. The CAD is in the standing pose (foot = 244.9 mm below the hip, x −27.5).

## Drive train (teeth counted in the STEP, matches the reduction ratios in the code)
- **Hip pitch (thigh q1)**: 6010 (at K, 71 mm behind A) → planetary 5:1 (sun 10T, planets 15T ×2, ring 40T) → 13T pulley → belt → 52T ring on the inner thigh plate (454) (4:1) → **20:1** (`/18` in the code).
- **Knee**: 6010_2 (coaxial with A) → two-disc cycloid 16:1 (16 lobes / 17 pins) → output pins (512) → crank A–B. The crank is parallel to the shank lever D–E, so the motor angle equals the absolute shank angle (q1+q2). **16:1** (`/22.5` in the code).
- **Roll**: 5010 (inside the body) → cycloid 18:1 (18 lobes / 19 pins) → 16T pulley → belt → 32T pulley (199, bolted to the module end plate 328) (2:1) → **36:1** (`/10` in the code).
- Belt compliance applies to hip pitch and roll. The knee is geared directly, followed by the parallel linkage.
- Note: answers and pictures before 11-18 that said "thigh motor directly at A / knee motor at K driving a belt" were wrong. The above is correct.

## Links (7 per leg + base = 29)
- base: body, 5010 ×4, roll reducers and 16T pulleys, roll bearings (outer ring in the body bulkhead), battery 522, IMU 144, D415 142, D405 148.
- hip: 6010 (hip) + 6010_2 (knee), planetary gear, cycloid ring pins and housing, 32T roll pulley, module plates, brass standoffs.
- thigh: inner plate 454 (with the 52T ring), outer plate 455, braces 389/390, 6810 bearing 322, bearings at C and D.
- crank: crank plates 440/370/464, cap 461, reducer output 512, cycloid discs 510/511 (turning at output speed).
- rodBE (two steel parallel pins Ø7.3×90.8), shank (with lever E, bearing G, cap D), rodCF (hubs C and F), foot.
- A bearing belongs to the link that holds its outer ring.

## Mass model (matched to the measured total of 11.1 kg)
- Printed parts: top plate no. 153 (PLA, no inserts) 111.94 g / 141.8 cm³ → k = 0.637. Densities used: leg frames and hip modules 1.06 (entered as PAHT-CF at the time; the leg link frames are PA12-CF), body PLA 1.24, gears / cycloid discs / pulleys PPA-CF 1.25. Mass = k·ρ·V.
- 256 featureless cylinders: short hollow ones = 85 bearings (0.68 × a steel ring of the same size; 6810×4, 6809×10, 6807×2, 30×47×4 ×4, 6806×4, 6803×13, 6801×8, 689×40); solid ones = steel parallel pins (136 cycloid ring pins Ø4, 8 B–E pins Ø7.3); 24 tubes 6×8 around the 6010 motors = brass standoffs (8.5); 3 long tubes in the body = carbon (1.55).
- Components: 6010 230 g ×8, 5010 80 g ×4 (measured), battery 751 g (measured), D415 64, D405 58 (data sheets), IMU ≈17 (estimated), Pi 4B 45 + Jetson Nano dev kit 138 → added to cover 47, MKS XDrive Mini ≈30 g ×12 (estimated, behind the motors).
- The 2,081 g the CAD does not explain (screws, wiring, boards and so on) went into the base (KJ's decision), spread like the printed and metal parts of the base. Reason: the armature (J·N²) dominates the joint inertia far more than an error in the leg mass.
- Result: base 5.934 kg, 1.284 kg per leg (hip 846, thigh 195, crank 70, rodBE 65, shank 63, rodCF 7, foot 38 g). Total COM (123.9, −54.6, 334.2) mm = 35 mm behind the midpoint of the front and rear hips (x 159), 25.5 mm above the hip axis plane.

## Pins (FR, xz in mm; rear legs x −301.5)
A (309.7, 308.7), B (285.2, 300.3), C (330.6, 248.2), D (345.5, 204.7), E (321.0, 196.3), F (240.7, 217.3), G (255.7, 173.8), K (238.7, 308.7), ground contact (282.2, 63.8).
Roll axis parallel to x, y −104 (right) / −5 (left), z 308.7. Leg plane y −188.2 / 79.3 → l4 = 84.2 (83.25 in the code).
- Foot tip arc: radius 12.7 mm, centre = (26.5, −97.4) mm from G → G to arc centre 100.9 mm ≈ l3 = 100 in the code. So l3 of the code refers to the centre of the foot arc.

## URDF (cheondung_description.zip)
- 29 links, 12 actuated joints (`*_roll_joint` about x, `*_hip_joint`, `*_knee_joint` about y), 16 mimic joints: crank +knee, rodBE −knee, rodCF +knee, foot −knee.
- q = 0 = CAD standing pose. Frame axes as in the CAD. Base origin = midpoint of the front and rear hip axes (158.95, −54.5, 308.7) mm.
- Collision: boxes for base / hip / thigh / shank, a sphere at the foot tip (r 12.7 mm). Crank and rods have no collision.
- Joint limits (11-19, derived from the IK clamps of the Pi code): roll ±0.611, hip −2.025 to 1.885, knee −0.768 to 1.187 rad. Provisional effort (20 A): hip 25.6, knee 20.5, roll 16.6 N·m; no-load speed (22.2 V): hip 15.1, knee 18.9, roll 23.2 rad/s.
- Check: yourdfpy FK = exact parallel-linkage kinematics; at q = 0 the bottom of the foot sphere is 245.0 mm below the hip plane.
- Checked by KJ in the Isaac Sim 6.2 GUI (PhysX) on 11-19: moving the knee moves crank, rods and foot together and the foot stays level → mimic works.

## Code joint angles ↔ URDF joint angles (zero points) — derived from `_ik_send` of the Pi code, to be confirmed on the robot
- CAD pose = wpos0 71.0°, wpos1 90.0°, wpos2 0° (assuming code x = forward).
- q_hip = wpos0 − 71.0°, q_knee = 90.0° − wpos1, q_roll = −wpos2 (right) / +wpos2 (left).
- Motor turns: hip = home ± (109.0 − q_hip°)/18, knee = home ∓ (178.0 − q_hip° − q_knee°)/22.5, roll = home ± (35 − wpos2)/10 (signs by ccw_list).
- Code clamps: wpos0 −45 to 179, wpos1 22 to 134, wpos2 −35 to 35°.

## Training (Isaac Lab 3.0, release/3.0.0, Isaac Sim 6.2, Python 3.12)
- Package `cheondung_lab.zip` → copy the `cheondung` folder into `isaaclab_tasks/core/velocity/config/`. Task `Isaac-Velocity-Flat-Cheondung`.
- Robot: URDF converted directly with UrdfFileCfg (fix_base False, no drive on the mimic joints). Path from the `CHEONDUNG_URDF` environment variable or the cfg default.
- Actuators: hip / knee = `CoupledKneeDCMotor` (PD in motor space + torque–speed limit, knee motor = hip + knee, joint torque τ_hip = t_h + t_k). Roll = DCMotor. Armature, diagonal approximation: hip 0.059, knee 0.023, roll 0.026. Kp 20, Kd 0.6. Stall = 3 × effort, provisional.
- Observations (policy): angular velocity, gravity direction, command, positions and velocities of the 12 joints, previous action. Only the critic also gets the body linear velocity. 50 Hz (dt 5 ms × 4).
- Command range: 60 % of the Go2 default (±1.0) → vx, vy, yaw all ±0.6 (KJ's decision, to be adjusted at the end).
- Physics: PhysX (the engine in which mimic was confirmed). On reset the mimic joints are set together with the knee.
- Decisions: the encoders will be sent periodically instead of by RTR; raising the CAN bit rate is difficult. Battery 6S, top speed to be measured.

## Output files (/mnt/user-data/outputs, session container)
- `cheondung_description.zip`, `cheondung_lab.zip`, `cheondung_mass_properties.csv`, `cheondung_links.zip`
- Images: `cheondung_urdf_check.png`, `cheondung_links_overview.png`, `cheondung_links_test_pose.png`, `cheondung_leg_joints_annotated.png`, `cheondung_hip_roll_3d.png`, `cheondung_bearings.png`, `part_153.png`, `outer_plates.zip`

## CAD notes
- Body 126 (0.42 cm³) floats 180 mm above the robot → left out of the links.
- The RL outer thigh plate (269, 55.1 cm³) is a different version from the others (44.1); the RL crank plate and cap are one solid.
- Only RR has a hip belt idler (bearing 482 + hub 483).
- The knee cycloid ring pins are modelled as 13 in the right modules and 17 in the left.
- On STEP export the body frame (47) has to be flipped to read correctly.

## Inputs still needed (KJ)
- ODrive current_lim, vel_limit, pos_gain, vel_gain, vel_integrator_gain, torque_constant, phase_resistance
- Maximum joint speed measured at 6S
- (optional) measured weights of the 6010, the XDrive Mini and the MW-AHRSv1
