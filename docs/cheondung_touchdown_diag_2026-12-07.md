# Cheondung — touchdown diagnosis, robot vs sim (2026-12-07)

KJ 2026-12-07: walking forward, the front feet seem to hit the ground instead of being set down smoothly (sketch: the foot comes down and back into the ground; wanted: the foot sweeps forward and down onto the ground). Before adding a landing reward, check whether the sim policy also lands hard or only the robot does. Policy: S2R9b 29600 (on the robot).

## Method (scripts /home/claude/logan/land.py, land2.py)

- Foot positions and velocities from the logged encoder joint angles and joint speeds, with the rl_odo link parameters (A, D, G, foot sphere offset, hip x / y offsets; the same constants as the Pi). Velocity = FK Jacobian × qd. Gravity frame.
- land.py: speeds relative to the two lowest feet. land2.py: relative to the stance diagonal of the trot (FL / RR swing → FR + RL stance, and the reverse), which is cleaner.
- Touchdown: a swing (> 8 mm above the stance level) ends when the foot drops below 3 mm.
- The sim log (sim_log_s2r9b2id2_29600_r, identified Id2 actuator model, 32 envs) is analysed with the same FK method. Its true foot height and contact give a check.
- Robot logs: rl_log_20261130_190147, 191318; 20261201_054816, 064631, 011449. Steady forward commands only.

## Touchdown speed vz [m/s], median (p90), land.py

| policy command | | FL | FR | RL | RR |
|---|---|---|---|---|---|
| 0.45–0.70 | robot (FK) | 0.35 (0.63) | 0.35 (0.62) | 0.54 (0.82) | 0.50 (0.66) |
| | sim (FK) | 0.26 (0.35) | 0.22 (0.29) | 0.34 (0.44) | 0.27 (0.38) |
| | sim (true) | 0.31 (0.42) | 0.30 (0.39) | 0.37 (0.51) | 0.33 (0.47) |
| 0.90–1.05 | robot (FK) | 0.72 (1.00) | 0.60 (0.91) | 0.17 (0.99) | 1.00 (1.30) |
| | sim (FK) | 0.33 (0.59) | 0.49 (0.65) | 0.47 (0.78) | 0.34 (0.72) |
| | sim (true) | 0.57 (0.82) | 0.72 (0.90) | 0.46 (0.66) | 0.48 (0.79) |

- Robot sample counts: 570–870 per leg at 0.45–0.70; only 49–62 per leg at 0.90–1.05, so that row is rough.
- The FK method reads 0.05–0.25 m/s below the true sim speed (50 Hz sampling, 60 ms window). Compare robot with sim FK, not with sim true.

## Approach path and angle at touchdown (land2.py, policy 0.45–0.70)

Approach angle = direction of the foot velocity just before touchdown: 90° = straight down, below 90° = still moving forward (sweeping), above 90° = moving backward.

| | FL | FR | RL | RR |
|---|---|---|---|---|
| robot angle | **138°** | **144°** | 140° | 131° |
| robot forward speed at touchdown [m/s] | −0.34 | −0.49 | −0.53 | −0.41 |
| robot forward overshoot past the touchdown point | +12 mm | +17 mm | +20 mm | +15 mm |
| sim angle | **24°** | **41°** | 107° | 82° |
| sim forward speed at touchdown [m/s] | +0.51 | +0.17 | −0.09 | +0.04 |
| sim forward overshoot | none | +1 mm | +4 mm | +4 mm |

- Figure: touchdown_paths.png (session output; median paths −120…0 ms).
- **Robot:** each foot swings forward past its touchdown point by 12–20 mm, reaches that farthest point about 40–60 ms before contact, then comes back and down. It lands while being pulled backward at 0.3–0.5 m/s. This is the motion in KJ's left sketch.
- **Sim, same policy:** the front feet are still moving forward or have stopped when they touch down (24° and 41°). They sweep onto the ground, as in KJ's right sketch. The rear feet come down about vertically.
- So the behaviour KJ wants is what the policy does in sim. On the robot the swing runs ahead of the sim (faster knee, higher apex, see robot logs 2026-12-01), so the foot overshoots and is already retracting when it lands.
- Foot travel after touchdown is not reported: the stance reference switches diagonals at the same moment, so that number is not reliable.

## Knee current at touchdown (robot, |Iq| peak in −20…+100 ms vs median 80–250 ms before) [A]

| | FL | FR | RL | RR |
|---|---|---|---|---|
| peak (p90) | 3.9 (5.5) | 3.7 (4.6) | 2.7 (3.5) | 3.4 (4.5) |
| before | 2.5 | 2.5 | 1.4 | 1.9 |

(0.45–0.70 only; the 0.90–1.05 segments had too few current samples.)

## Reading

- **Main cause: sim-to-real gap in swing timing.** On the robot the same policy lands 1.4–1.6× faster vertically (median, ~2× at p90) and with the foot moving backward instead of forward. The front-foot difference in approach angle (138–144° vs 24–41°) is the clearest sign of what KJ sees.
- The sim policy itself lands at about 0.3 m/s (true), not especially soft, so a landing reward can still help once the model matches.
- Vertically the rear feet land harder than the front (0.50–0.54 vs 0.35 m/s), but the front feet show the largest change in direction (sweep in sim, pull-back on the robot).

## Step 1 result: actuator variants, policy 29600 (2026-12-07, eval only)

16 sim logs (autoq 20261207_0325_00..15, 32 envs, `sim_log_s2r9b29600_<V>_r.npz`), same FK touchdown metrics as above (scripts /home/claude/logan/varcmp.py, tgtcmp.py, lagcmp.py). Policy command 0.45–0.70, stance-diagonal reference. Distance d = RMS over 4 legs of (angle/30°, overshoot/5 mm, vz/0.1 m/s, apex/5 mm) against the robot. Same variant + same seed reproduces exactly (Id2 = earlier log).

| | d | FL ang | FR ang | RL ang | RR ang | overshoot FL/FR/RL/RR [mm] | vz FL/FR/RL/RR [m/s] |
|---|---|---|---|---|---|---|---|
| robot | – | 138° | 141° | 140° | 131° | 13 / 18 / 22 / 15 | 0.42 / 0.37 / 0.62 / 0.55 |
| IdHK2 (hip+knee stiffness ×2) | 2.01 | 97° | 120° | 125° | 132° | 4 / 6 / 4 / 6 | 0.27 / 0.20 / 0.28 / 0.21 |
| IdS2 (all stiffness ×2) | 2.01 | 74° | 114° | 129° | 124° | 3 / 7 / 5 / 5 | 0.27 / 0.21 / 0.27 / 0.22 |
| IdLC6HK2 | 2.06 | 110° | 103° | 124° | 130° | 6 / 5 / 4 / 5 | 0.27 / 0.20 / 0.26 / 0.20 |
| Id2K3 | 2.24 | 67° | 93° | 112° | 96° | 3 / 4 / 4 / 3 | 0.26 / 0.22 / 0.31 / 0.25 |
| Id2 (current eval model) | 2.59 | 24° | 41° | 106° | 82° | 0 / 1 / 5 / 4 | 0.27 / 0.22 / 0.31 / 0.27 |
| Id | 3.23 | 8° | 81° | 83° | 13° | 0 / 2 / 0 / 0 | 0.21 / 0.13 / 0.23 / 0.12 |

(Others in between: IdH15K2 2.33, IdHK15 2.44, Id2A035 2.52, IdH125K2 2.57, IdA05 2.63, IdK15KA07 2.73, Id2H075 2.74, IdK2 2.77, IdV0 2.88, IdKA05 2.91.)

- Stiffer hip + knee (HK2 / S2) moves the approach angle most of the way to the robot (rear legs match, front 74–120° vs 138–141°). Overshoot (3–7 vs 13–22 mm) and touchdown speed (0.20–0.28 vs 0.37–0.62 m/s) stay far off. **No variant reproduces the robot touchdown.**

### Joint tracking, q vs target (cross-correlation peak lag, amplitude ratio; walking 0.45–0.70)

| | roll lag / amp | hip lag / amp | knee lag / amp |
|---|---|---|---|
| robot | 60 ms / 0.42 | 100 ms / 1.00 | 100 ms / 0.54 |
| Id2 | 0 / 0.42 | 80 / 0.75 | 60 / 0.32 |
| IdHK2 | 0 / 0.46 | 60 / 0.90 | 40 / 0.45 |
| IdV0 | 0 / 0.52 | 100 / 1.18 | 110 / 0.42 |

- The robot follows the targets with a larger amplitude (stiffer, like HK2) **and** a longer lag (~40–60 ms more than HK2). No single variant has both: raising stiffness shortens the lag, removing viscous friction lengthens it but overshoots the hip amplitude.
- At 60 ms before touchdown the robot target is already 46–72 mm behind the measured foot (foot still swinging forward while the policy retracts it); in sim the target is level with or ahead of the foot. Consistent with extra delay on the robot.
- Sim command delay: 0–4 physics steps (0–20 ms) in training, 1 step (5 ms) in the Id eval models (chirp fit). The chirp fit ran without the policy loop; the walking lag points to ~40 ms missing in the full loop (candidates: encoder CAN auto-send every 20 ms → stale observation, Pi loop / CAN timing).

### Reading

- Main hypothesis now: robot = stiffer hip/knee + ~2 policy steps (≈40 ms) more loop latency than the sim. The delayed foot keeps swinging forward after the policy starts retracting, overshoots, and is pulled back as it lands.
- Next check (eval only): variants HK2 + command delay 20 / 40 / 60 ms (and/or observation delay 1–2 steps), same metrics. If one matches, train the landing step on it with a wider delay range.

## Step 1b: model matched to the robot (2026-12-07 04:16–07:55, eval only, no training)

KJ 04:16: keep trying until the sim matches the robot well, without moving away from the earlier robot-identified values. Constraints used: chirp joint RMSE (3 chirp logs, must not get worse than Id2/Id3), stance sag / body height, drive torque (no stiff-gain variants: they raised drive torque), plus the touchdown metrics. Scripts: /home/claude/wrep (make_walkrep, wrep_score, chirp_ana, fullcmp, stance, gait, legload) and /home/claude/logan/lagcmp.py.

### What the extra tests showed

- **Walking replay (new):** robot joint targets from 3 walking logs (30 s each, `C:\IsaacLab\scripts\walkrep_*.npz`) fed through the sim actuators on a fixed base (cheondung_chirp_replay.py, one env per parameter set). With Id2 the body-frame foot path (forward overshoot, approach angle) already looks like the robot's; only the descent is about 25 ms early and the joint RMSE is hip 4.6 / knee 6.6°. So most of the closed-loop gap was not the swing actuator alone.
- **Stance sag:** commanded − measured stance height robot 25.1 mm, Id2 32.4 mm (body 261 vs 266 mm). Knee load-proportional gear friction 0.3–0.45 fixes it without more drive torque (friction holds the back-driving load, like the roll).
- **Timing:** on the robot the target goes below the stance level 100 ms before touchdown, in Id2 40 ms. Lower drive damping plus a little more loop latency reproduces it.
- **Chirp only covers 0.1–2.5 Hz**, so armature and damping at swing frequencies are not pinned by it; higher armature made things worse (open and closed loop).

### Chosen model: Id3K45Kd025D5OL1 (task `Isaac-Velocity-Rough-S2R8Id3K45Kd025D5OL1-Cheondung`)

Changes against Id2 (armature 0.5, viscous / stiction / backlash, Kp unchanged):
- knee load-proportional gear friction c 0 → 0.45 (roll 0.65, hip 0.15 unchanged)
- hip / knee Kd (drive velocity gain) × 0.25
- command delay 1 → 5 physics steps (5 → 25 ms)
- joint observation latency fixed at 1 policy step (20 ms; training randomizes 0–1; robot encoder frames arrive every 20 ms)

| policy 29600, cmd 0.45–0.70 | d | angle FL/FR/RL/RR | overshoot [mm] | vz [m/s] | apex [mm] | target↓→TD | sag |
|---|---|---|---|---|---|---|---|
| robot | – | 138/141/140/131 | 13/18/22/15 | 0.42/0.37/0.62/0.55 | 39/48/45/37 | 100 ms | 25.1 |
| **Id3K45Kd025D5OL1** | **0.80** | 83/140/134/125 | 7/13/18/12 | 0.40/0.32/0.48/0.43 | 40/47/46/36 | 80 ms | 24.5 |
| Id3K45Kd035D8 (40 ms delay) | 0.86 | 77/133/137/132 | 7/15/19/15 | 0.38/0.32/0.45/0.43 | 45/47/46/37 | 80 | 23.8 |
| Id2 (before) | 2.61 | 24/41/106/82 | 0/1/5/4 | 0.27/0.22/0.31/0.27 | 36/32/31/32 | 40 | 32.4 |

(d now also includes target↓→TD and sag; robot vs robot between two log groups gives d ≈ 0.5–0.6, so 0.80 is close to the robot's own spread.)

Other checks for the chosen model:
- joint tracking (q vs target, walking): hip 80 ms / amplitude 1.04, knee 80 ms / 0.51 (robot 100 / 1.00, 100 / 0.54; Id2 80 / 0.75, 60 / 0.32)
- chirp RMSE (3 logs): −5 % against the Id3 base (Id2 + knee friction); the 40 ms delay variants were +18…+27 % and were dropped for that reason
- walking replay (open loop): joint RMSE hip 3.0 / knee 4.7° (Id3 4.5 / 6.6), descent timing 0 ms (Id3 −27 ms)
- drive torque (sim, walking): hip median / p90 3.13 / 5.80 N m (robot hip Iq × 1.28: 2.88 / 5.39; Id2 2.97 / 5.16; HK2 4.00 / 8.25); knee 2.15 / 4.41 (Id2 2.37 / 5.01)

Residuals:
- **FL** is still sweeping in the sim (83° vs 138°). The sim policy is asymmetric in every model (Id2 FL 24° vs FR 41°), and the robot FL knee sags more than FR in stance (−29.6 vs −22.5° error), so it may be leg-specific hardware; not modelled.
- Rear touchdown speed 0.43–0.48 vs 0.55–0.62 m/s; overshoot about 70–80 % of the robot's.
- Kd × 0.25 is an effective value: the ODrive config ratio (pos_gain 20 → Kd/Kp 0.05 s) would suggest more damping, not less. Treat it as a fit of the real loop (vel estimate, current loop, Kt scaling), not a measured gain.

Env changes (eval only, backup cheondung_versions/v63_touchdown_eval): `_s2r8_id(..., kd=, delay=)`, `_ID3`, `_joint_obs_lag()`, 40 `CheondungS2R8Id3*EnvCfg` classes + gym ids. All sim logs `C:\IsaacLab\scripts\sim_log_s2r9b29600_Id3*_r.npz`.

## S2R11 result (2026-12-07 13:55, eval only)

Run cheondung_student_s2r11/2026-12-07_10-19-50, 29600 → 31599 (2000 it, no errors). Training log: touchdown cost −0.196 (it 29900, ramp done) → −0.150 (31599, −24 %), tracking reward 1.17 → 1.18, base_contact 5–7 % (unchanged), feet_impact −0.046 → −0.027.

Sim_log on the matched env S2R8Id3K45Kd025D5OL1 (robot proxy), cmd 0.45–0.70:

| | angle FL/FR/RL/RR | overshoot [mm] | vz [m/s] | apex [mm] | sag | v/cmd 0.5 | v/cmd 1.0 | v/cmd −0.5 |
|---|---|---|---|---|---|---|---|---|
| robot | 138/141/140/131 | 13/18/22/15 | 0.42/0.37/0.62/0.55 | 39/48/45/37 | 25.1 | – | – | – |
| 29600 | 83/140/134/125 | 7/13/18/12 | 0.40/0.32/0.48/0.43 | 40/47/46/36 | 24.5 | 0.97 | 0.78 | 0.99 |
| S2R11 30600 | 79/56/95/90 | 2/6/5/4 | 0.25/0.23/0.27/0.29 | 36/30/28/31 | 30.2 | 0.84 | 0.65 | 0.82 |
| S2R11 31599 | 66/65/45/74 | 3/5/1/5 | 0.28/0.25/0.18/0.22 | 37/30/26/28 | 32.0 | 0.86 | 0.57 | 0.79 |

Terrain (stairs_check, S2R8 env, 600 robots), 29600 → 31599: flat fwd ratio 0.83 → 0.72, flat back 0.79 → 0.72, stairs_up fwd 0.56 → 0.49, stairs_down fwd 0.80 → 0.67 with 6 % falls (was 0), slope_up fwd 0.74 → 0.64; push 1.0 flat fwd 0.78 → 0.68, falls 1–4 %. (The S2R8 env has the old actuator ranges, so part of this is out of distribution for S2R11; the matched-env tracking drop is the cleaner number.)

Reading:
- Landing goal reached in the robot-proxy sim: every leg now lands moving forward or straight down (45–74°, was 125–140° on FR/RL/RR), overshoot 1–5 mm, touchdown speed −30…−60 %.
- Costs: forward speed at 1.0 m/s −27 % (0.78 → 0.57 of the command), 0.5 m/s −11 %, swing apex 10–20 mm lower on FR/RL/RR, stairs worse (down 6 % falls), stance ~7 mm lower (sag 32 mm).
- Not a robot candidate as is. Next (needs KJ): S2R11b with touchdown weight −0.5…−1.0, a swing-apex floor so the feet do not stay low, and a control run (same actuator ranges, no touchdown term) to separate the cost of the harder actuator ranges from the cost of the touchdown term.

## S2R11b / S2R11c result (2026-12-07 22:00, eval only) and S2R11d / e (started 22:40)

KJ 16:35: keep the old numbers while the touchdown improves; change the rewards and keep training until it works.
S2R11b = touchdown −0.75 + swing apex floor (3.5 cm / −0.2); S2R11c = control (S2R11 actuator ranges only, no landing term). Both from 29600, 1500 it (model_31099). Matched env:

| | angle FL/FR/RL/RR | overshoot [mm] | vz [m/s] | apex [mm] | v/cmd 0.5 / 1.0 / −0.5 | flat fwd | stairs up / down (fell) | push fwd |
|---|---|---|---|---|---|---|---|---|
| 29600 | 83/140/134/125 | 7/13/18/12 | 0.40/0.32/0.48/0.43 | 40/47/46/36 | 0.97/0.78/0.99 | 0.88 | 0.59 / 0.85 (4 %) | 0.82 |
| S2R11 31599 | 66/65/45/74 | 3/5/1/5 | 0.28/0.25/0.18/0.22 | 37/30/26/28 | 0.86/0.57/0.79 | 0.79 | 0.54 / 0.74 (8 %) | 0.74 |
| S2R11b 31099 | 87/35/82/62 | 1/2/0/0 | 0.28/0.29/0.30/0.29 | 51/42/41/44 | 0.72/0.64/0.86 | 0.69 | 0.52 / 0.73 (8 %) | 0.67 |
| S2R11c 31099 | 82/87/79/50 | 1/6/1/0 | 0.27/0.32/0.40/0.28 | 42/34/37/34 | 0.81/0.63/0.83 | 0.76 | 0.55 / 0.78 (4 %) | 0.73 |

Checkpoints of c on the matched env: 29700 0.84/0.73/0.87 (angles 83/133/105/120), 29850 0.89/0.69/0.89, 30100 0.76/0.56, 30500 0.80/0.59. The training tracking reward stayed at 1.15–1.22 in all runs.

Reading: the control c lands softly too, so most of the landing change comes from training on the matched actuator ranges, and the speed loss appears within the first 100 it without any landing term → it comes from the new ranges (low-Kd corner, longer delay), not from the touchdown cost. The apex floor (b) restores swing height (41–51 mm) but stance sags more.

Next (queued 22:40, 1000 it each from 29600): S2R11d = ranges widened to contain both the old S2R8 ranges and the matched model (Kd x U(0.2, 1.0), delay 0–6, knee c 0.05–0.6) + touchdown −0.5 + apex floor 3 cm / −0.1; S2R11e = S2R11 ranges + tracking 2.5 (lin) / 1.5 (yaw) + the same light landing terms. Backup v66_s2r11de. Note: `--checkpoint <dir>/.` does not resolve in this Isaac Lab (load_checkpoint becomes the path); eval jobs need explicit model paths.

## S2R11d / e results (2026-12-08 01:55) and S2R11f / g / h

| matched env | angle FL/FR/RL/RR | overshoot [mm] | v/cmd 0.5 / 1.0 / −0.5 | flat fwd | stairs up / down (fell) | push fwd |
|---|---|---|---|---|---|---|
| 29600 | 83/140/134/125 | 7/13/18/12 | 0.97/0.78/0.99 | 0.88 | 0.59 / 0.85 (4 %) | 0.82 |
| S2R11d 30599 (wide ranges) | 47/96/92/113 | 3/7/4/5 | 0.83/0.70/0.89 | 0.78 | 0.53 / 0.78 (8 %) | 0.72 |
| S2R11e 30599 (tracking 2.5/1.5) | 114/106/121/81 | 6/5/8/3 | 0.80/0.75/0.86 | 0.76 | 0.59 / 0.79 (4 %) | 0.74 |

- Widening the ranges to include the old ones did not keep the speed. Stronger tracking (e) fixed 1.0 m/s and stairs up but not 0.5 m/s.
- Reason found: the tracking reward exp(−err² / 0.25) is nearly flat for small errors (0.1 m/s short at 0.5 m/s still pays 0.96), so the fine-tuned policies give up moderate speed for the other terms.
- Queued: S2R11f (ranges near the matched model without the hardest corner: Kd x 0.3–0.8, gain 0.9–1.2, delay 2–5, knee c 0.2–0.6, + e tracking), S2R11h (S2R11 ranges + a sharp second tracking term std 0.1, w 1.5), S2R11g (control: old ranges + light landing terms). Backups v67_s2r11fg, v68_s2r11h.

## Next steps

1. ~~Actuator variants vs robot touchdown~~ — done (Step 1).
2. ~~Model match~~ — done (Step 1b): Id3K45Kd025D5OL1.
3. **Started 2026-12-07 10:19 (KJ 10:13): S2R11** — task Isaac-Velocity-Rough-StudentS2R11-Cheondung, run cheondung_student_s2r11/2026-12-07_10-19-50, from 29600, 2000 it (last model_31599.pt, ~5.2 s/it, ~2.9 h). Kd only x U(0.2, 0.5) hip/knee (new actuator option kd_scale_range), delay 3-6 steps, knee load friction 0.3-0.6, touchdown_velocity (down^2 + backward^2 just before contact) -2.0 ramped over 300 it; per env and joint draws. Backup cheondung_versions/v64_s2r11_touchdown. Original plan text: train from S2R9b 29600 on the matched model with the landing terms (touchdown speed penalty, near-ground downward speed penalty, penalty on backward foot speed at touchdown or reward for approach angle below 90°, swing height floor). Randomize around the matched centres (Kd 0.2–0.5, delay 3–6 steps, obs lag 0–1, knee c 0.3–0.6) instead of fixing them.
4. Before / after on the robot: approach angle, overshoot, vz per leg, target↓→TD, speed tracking at 0.5 and 1.0 m/s.
5. Optional: FL leg check on the robot (knee sag / friction), since FL is the one leg the model does not reproduce.
