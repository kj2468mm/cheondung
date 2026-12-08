# Cheondung — robot log analysis, 2026-12-01 (Pi RL31–RL33, walking policy S2R9b 29600, tilt TY1 7300)

The logs are rl_log_20261130_172029 … 212508. Pi time is UTC, so these runs were at 02:20–06:25 KST.

## Walking (04:01, 11 min; 04:13, 2 min)

**Speed**
- The top controller command is 0.80 m/s. After CMD_SCALE 1.3 and the cap, the policy input is 1.00 m/s.
- Held speed (leg odometry) is 0.93 m/s. The best 2 s average is 1.00 m/s; the peak (0.5 s average) is 1.10 m/s. Backward reached −0.54 m/s.
- Tracking is 0.80–0.93 of the policy input. It was ≈ 0.75 on 11-23.
- Against the controller value the robot is 10–17 % faster (because of CMD_SCALE 1.3). A CMD_SCALE of about 1.12 would make the two match; not done.

**Heading and turning**
- Yaw hold while going straight: mean error ≈ 1°, p95 ≤ 4°. The correction averages 0.03 rad/s and never reached its limit.
- Turning in place tracks at ratio 1.0 (1.27 → 1.29, 1.61 → 1.64 rad/s).

**Body sway** (straight, p2p per 1 s window, median)

| speed | yaw | roll | pitch |
|---|---|---|---|
| 0.15–0.45 m/s | 2.6–2.9° | 2.9–3.0° | 3.7–4.6° |
| 0.7–1.0 m/s | ≈ 5° | **9.7°** | 6–8° |

- Yaw sway runs at the gait frequency (2.1–2.4 Hz).
- Roll sway doubles above 0.7 m/s. This is the main open walking issue (S2R10c candidate).
- At speed the body pitches about 6° nose up (log sign).

**Hip currents (RL31 logged the hips only)**
- rms 2.2–2.8 A, p99 6–8 A, max 13.3 A.
- The 60 s I² peak was 3.4 A rms.

**Knee currents (RL33, from 06:25, tilt only)**
- RR knee is the highest: rms 3.6 A, p99 8.1 A.

## E3 stops — FL hip (0x014) + FL knee (0x015) drop out together

- **Stops:** 4 stops (02:42 emote, 06:03 / 06:05 / 06:25 tilt). Each time only these two encoders froze, at the same step. The other 10 joints, the IMU and FL roll (0x019) were unaffected.
- **Near misses:** 3 more joint dropouts of 60 ms during walking, below the stop threshold (0.1 s + 3 ticks).
- **Other legs:** 0 events on FR / RL / RR.
- **Not a reboot:**
  - At 06:05 the FL hip missed Get_Iq answers for about 150 ms, then answered again.
  - A reboot would take far longer and would include the startup encoder offset calibration.
- **Likely cause:** an intermittent CAN / GND / power connection in the harness shared by the two FL hip-module drives.
  - If the knee board that died earlier was FL (0x015), the same harness may be involved (no BMS; hot reconnects can cause surges).
- **Check:** robot on a stand. Wiggle the FL harness while running `candump -td can1,289:7FF,2A9:7FF`. Gaps above 0.05 s mark the bad spot. Also compare the `ip -details -statistics link show can1` error counters before and after.

## Late-morning session (rl_log_20261201_010147 … 011449, 10:01–11:00 KST)

| log | length | end |
|---|---|---|
| 010147 | ≥ 40 s (parts only) | no final save → process ended abnormally; last ≈ 20 s lost |
| 010249 | 44.8 s | **E3 from the IMU**: all three IMU streams stopped together (177 ms gap); encoders and control loop normal; ≈ 95 ms IMU hiccups 3 s before |
| 010433 | ≥ 520 s (parts only) | no final save again; no dropout inside the saved part |
| 011449 | 45.4 min | **E3 from FL knee (0x015) alone**, walking at 0.86 m/s: Get_Iq answers stopped 0.14 s before the stop, knee motor angle frozen 6 ticks; FL hip and FL roll kept answering |

- Knee joint = knee motor − hip coupling: with the knee motor frozen, q_knee + q_hip stayed at 5.70°, so the logged knee angle still moved. Freeze checks must use the motor angle (q_knee + q_hip), not the joint angle.
- No near misses (motor frozen ≥ 4 ticks) inside any of the four logs.
- So the FL leg is again the only leg with encoder dropouts, but this time the knee alone (morning: hip + knee).

## Control loop stall that grows with run time (new, 011449)

- Every ≈ 250–500 s the whole Python process stalls (control loop, IMU reader, CAN reader together). The stall grows with run time:

| t [s] | 196 | 449 | 702 | 955 | 1209 | 1530 | 1944 | 2449 |
|---|---|---|---|---|---|---|---|---|
| ctrl step [ms] | 140 | 275 | 385 | 519 | 664 | 820 | 1036 | **1328** |

- At 2449 s the robot had no control update for 1.3 s (it was in an emote then; at 196 s and 1530 s it was walking at ≈ 0.5 m/s).
- Same times in the 010433 run (196.5 / 449.4 s), so it depends on run time, not on motion.
- Likely cause: Python full (generation 2) garbage collection. The in-memory log keeps ≈ 15 lists per step plus IMU / Iq record tuples (≈ 3 M tracked objects after 45 min). Each full collection walks all of them.
- Fix candidate (not done): `gc.freeze()` at loop start and after each part save, so old log objects are no longer scanned. Optionally store per-step rows as tuples / numpy rows.
- Part saves every 20 s also cost 30–70 ms control steps and 100–140 ms Get_Iq gaps (constant, not growing).
- Not the cause of today's E3 stops (control steps were 20 ms at both stops), but a stall after resume can produce a false E3 and is unsafe while walking.

## Swing foot height (hold item 2 — real vs sim)

**Method**
- rl_odo FK on the logged joint angles, put in the gravity frame.
- Height measured against the two lowest feet; one apex per swing.
- Applied the same way to the sim log sim_log_s2r9b2id2_29600_r (same policy).
- In the sim, this method reads about 14 mm above the true foot height, so compare real against sim with the same method.

Apex medians (FK method) [mm]:

| policy vx | | FL | FR | RL | RR |
|---|---|---|---|---|---|
| ≈ 0.5 | real | 37.7 | 44.6 | 44.1 | 37.2 |
| 0.46 | sim | 35.6 | 32.0 | 30.6 | 32.0 |
| 1.0 | real | 56.4 | 68.1 | 49.4 | 34.2 |
| 1.0 | sim | 42.1 | 45.0 | 27.7 | 34.7 |
| ≈ −0.5 | real / sim | 38.7 / 37.0 | 39.6 / 35.3 | 37.9 / 37.6 | 42.6 / 46.2 |

**Reading**
- The robot lifts its feet higher than the sim: FR / RL +13 mm forward; FL / FR / RL +14–23 mm at boost; backward about the same.
- This matches the actuator fit finding that the real knee is faster than modelled (lower armature or higher stiffness).
- RR is the exception at boost: same height as the sim, and a short swing (0.14 s against 0.22–0.26 s).
- Standing baseline (3rd / 4th foot above the lowest two): real 9 / 13 mm, sim 2 / 9 mm. Treat the numbers as ±5 mm.

**Uses (on hold, KJ 07:27)**
1. Pick the knee actuator variant whose sim logs (A035, K3, HK …, already on the PC) reproduce the real apex. No training needed.
2. Then train against that model so the policy lifts less and the knees work less (knee heat).
3. Real stair tests: the robot has 1–2 cm more clearance than the sim.
4. Check the RR leg (friction / backlash / knee drive).

## Tilt changes the same morning

- **TY2:** checkpoints 8799 / 8300 kept in cheondung_versions/v51_tilt_ty2_ckpt. Not adopted: yaw reaches only ≈ 12° of 21°. The robot keeps TY1 7300.
- **RL34 reverted:** slow Pi-side tilt follow (0.6 / 0.8 s ramp + 0.15 s filter) was too slow, so the Pi stays on RL33.
- **Controller v51:** a tilt speed button cycles fast 0.125 / 0.3 s, normal 0.3 / 0.5 s (default) and slow 0.5 / 0.8 s, from 0 to full roll-pitch / yaw.
- **Corrupted Pi file:** the Pi's rl_ctrl.py was found truncated at 07:04, so the service would not start. Re-upload RL33 and run `sync` before any power-off.
