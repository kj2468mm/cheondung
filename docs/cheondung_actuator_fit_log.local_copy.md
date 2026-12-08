# Cheondung actuator dynamics identification — fit log

Chirp logs (Pi RUN_MODE 'chirp', 50 Hz) compared with a replay in Isaac Lab (`scripts/cheondung_chirp_replay.py`, fixed body, gravity direction from the log).
Sweep 1 = fitting (amplitude ×1.0), sweep 2 = validation (held out, amplitude ×0.6). RMSE is joint angle sim − robot in degrees, averaged over the legs.

## ★ Values identified from the chirps (2026-11-25)
Centre of three results: manual (m5c_d1), CMA-ES A, CMA-ES B. On logs not used for fitting the three are statistically tied (validation RMSE difference ≤ 0.02°).
| Joint | Viscous [N·m·s/rad] | Static friction F_s [N·m] | Range of the three results (viscous / static) |
|---|---|---|---|
| Roll | 0.14 | 0.49 | 0.10–0.16 / 0.46–0.50 |
| Hip | 0.44 | 0.41 | 0.42–0.46 / 0.40–0.43 |
| Knee (motor coordinates) | 0.18 | 0.17 | 0.16–0.20 / 0.10–0.24 |
- Delay 1 step (5 ms), gain 1.0 (Kp 20), tanh Coulomb 0, Stribeck 0, stiction spring k_s 100 / c_s 1.0.
- Backlash: cannot be identified from chirps → ruler measurements (roll ~7.7°, knee ~5°, hip ~0.7° full width).
- Total validation RMSE against the nominal model 2.54° → 0.95° (mean of 3 logs, −63 %).
- ⚠ Limit: chirps in the air fix only ratios (F/Kp, damping/Kp) — the absolute Kp and the armature are not identified. The walking check exposed the knee as a problem (below).

## ⚠ Correction (2026-11-25): replays of rounds 1–5a had gravity reversed → fixed
- Isaac Lab 3.0 orders quaternions as (x, y, z, w). The replay script built (w, x, y, z), so upright logs were replayed upside down and lying logs upright.
- Evidence: the sign of the resting offset was opposite to the robot in every joint and both postures. The leg's centre of mass is outside the roll axis → upright, the feet must sag inwards, and the robot shows that.
- After the fix the offsets agree in sign and size. The "roll RMSE floor of ~2.6°" was a product of the bug.
- Same bug: foot tip height in `cheondung_sim_log.py` (error ≈ 5.3 cm × sin of the foot pitch) → fixed. The foot lift height comparison (on-hold item 2) has to be measured again.
- The training code uses Isaac math_utils → not affected. The replay script now checks the gravity direction at start.

## Logs
| Log | Posture | Use |
|---|---|---|
| rl_chirp_20261124_181326 | upright (feet in the air) | manual fit, CMA-ES fit A |
| rl_chirp_20261124_175736 | lying | cross validation, CMA-ES fit B |
| rl_chirp_20261124_175932 | lying | independent validation (used in no fit) |
| rl_log_20261124_* (5 logs) | walking (policy S2R5 20899, Pi time UTC) | walking-level check (forward / back 0.46, boost ±1.0, side 0.4–0.6, turn 1.6) |

## Rounds 1–3 (181326, gravity still reversed)
Best of round 3 (best_r3): viscous 0.25 / 0.6 / 0.2, Coulomb (tanh) 0.4 / 0.2 / 0, delay 2 steps. Roll gain 0.5 and knee viscous 0.8 rejected.

## Finding: missing low-frequency gain = stick band (judged from robot data alone)
| Joint | Sweep 1 amplitude → gain → loss | Sweep 2 amplitude → gain → loss |
|---|---|---|
| Roll | 5.7° → 0.82 → 1.0° | 3.3° → 0.64 → 1.2° |
| Hip | 11.4° → 0.93 → 0.8° | 6.6° → 0.89 → 0.7° |
| Knee | 9.7° → 0.88 → 1.2° | 5.8° → 0.80 → 1.2° |
- The loss is constant regardless of amplitude → a band where friction holds the joint. Same upright and lying.
- Cause (sim): the tanh with `friction_vel_eps = 0.1 rad/s` covers the whole chirp speed range, so Coulomb friction acts like viscous friction. The training environment had the same.
- Action: stiction (elasto-plastic) model added (actuators.py `stiction_range`, off by default). No chattering in a one-joint numerical test.

## 5a' to 5c (manual, after the gravity fix, 3 logs)
- 5a': static friction 0.5 reproduces the roll low-frequency gain at both amplitudes at once, which the tanh model cannot → hypothesis accepted.
- 5b: hip static friction increases the lag, so RMSE and low-frequency gain conflict. Knee static friction 0.4 is too much.
- 5c: hip static friction 0.4 + viscous 0.45 resolves the conflict; a 1-step delay improves all 3 logs.
| Set (mean of 3 logs) | Validation RMSE r/h/k | Validation total (per log) | Cost | Low-frequency gain error r/h/k |
|---|---|---|---|---|
| nominal | 1.47/2.97/3.18 | 2.50/2.57/2.54 (2.538) | 3.038 | 0.287/0.120/0.128 |
| r3_fr2st | 0.64/0.80/1.60 | 0.86/1.21/0.97 (1.013) | 1.257 | 0.063/0.065/0.043 |
| m5c_d1 | 0.64/0.62/1.59 | 0.80/1.15/0.90 (0.952) | 1.110 | 0.017/0.023/0.057 |

## CMA-ES cross fit (6 parameters, delay 1, population 16, 25 generations)
| Result | Viscous r/h/k | Static friction r/h/k | Cost on the fitting log (manual in brackets) |
|---|---|---|---|
| A (fitted on 181326) | 0.163 / 0.465 / 0.175 | 0.459 / 0.422 / 0.211 | 0.918 (0.954) |
| B (fitted on 175736) | 0.151 / 0.419 / 0.197 | 0.489 / 0.396 / 0.178 | 1.261 (1.289) |
- The two fits agree within 0.05 and are close to the manual one. On logs not used for fitting they tie with the manual result → the 3–4 % gain on the fitting log is overfitting. The final values are the centre of the three.

## S2R8 settings (actuators.py / observations.py / teacher_student_env_cfg.py, on the PC, before training)
- Actuator: ranges can be given per joint as a dict; zero offset error (joint_offset_range); observed_joint_pos (motor-side encoder angle = link + clip(target − link, ±gap/2) − zero error).
- Observation: actor group joint_pos → joint_pos_rel_motor_side (the critic keeps link angles).
- S2R8 ranges: viscous roll 0.07–0.25 / hip 0.3–0.6 / knee 0.1–0.28, static friction 0.3–0.85 / 0.25–0.6 / 0.08–0.3, backlash 5–9° / 0.3–1.2° / 3–6°, gain hip and knee 0.75–1.35 / roll 0.7–1.4, zero ±2°, tanh friction 0, delay 0–20 ms kept.
- Evaluation only: S2R8Id (fixed at the identified centre values) and variants (S15, S2, A05, S15A05, K2, KA05, K15KA07).

## Walking-level check (policy 20899, robot logs of 11-24 vs sim_log with the robot's command profile)
- The command profile of sim_log differed from the robot (0.35 / 0.8 vs 0.46 / 1.0) → changed to `--profile robot` (default). q_enc (motor-side encoder angle) added.
- Where the identified model (S2R8Id) is closer to the robot than the old S2R5 environment: hip amplitude (forward 20–23° vs robot 21–23°, S2R5 27–28°; boost 35–38° vs 35–42°, S2R5 47–52°), backward roll amplitude, outward roll mean in backward boost and turning, turning gait frequency 3.1 Hz (robot 3.1), roll q−tgt at rest.
- Remaining differences: front knee amplitude forward (robot 45/39° vs 20/20°), body roll rate (0.66 vs 0.19), roll q−tgt at boost (10–12° vs 5–6°).
- The policy's knee target amplitude is similar on robot and sim (forward 68/64 vs 52/64°) → the front knee swing is not a policy difference; the real knee follows its target twice as well (tracking ratio 0.6 vs 0.3). The sim knee torque is below the limit (p95 6–7 N·m).

### Stiffness and inertia variants (same factor on all joints)
| Variant | Walking distance metric (smaller = closer to the robot) | Front knee amplitude forward / tracking ratio | Chirp RMSE roll / hip / knee (upright, sweep 2) |
|---|---|---|---|
| S2R5 environment | 0.303 | 20/19°, 0.43/0.34 | – |
| identified s1 a1 | 0.287 | 20/20°, 0.35/0.30 | 0.49/0.51/1.40 |
| s1.5 | 0.267 | 28/30°, 0.51/0.47 | 0.76/0.60/1.14 |
| s2 | 0.276 | 53/51°, 0.70/0.63 | 0.96/0.80/1.18 |
| a0.5 | 0.255 | 28/28°, 0.45/0.39 | 0.53/0.72/1.14 |
| s1.5 a0.5 | 0.230 | 60/54°, 0.69/0.61 | 0.80/0.92/1.25 |
| robot | – | 45/39°, 0.64/0.59 | – |
- Knee: both walking and chirp fit better with a "faster knee motor" (more stiffness or less inertia). The chirp knee RMSE improves too (1.40 → 1.14–1.18).
- Roll: more stiffness worsens the chirp roll (0.49 → 0.76–0.96), and the boost roll q−tgt gets smaller, further from the robot → roll stays at s1. The roll deflection at boost may have another cause (stiffness drop under load, current limit and so on).
- Hip: s1 fits the walking amplitude best, and a0.5 worsens the chirp hip.

## Static load test (hold B, 2026-11-25) — load-proportional reducer friction found
A 2 kg bottle (19.9 N) was hung on the foot tip and the encoder deflection and drive current were measured (Kt = 8.27/KV: 6010 0.0636, 5010 0.023). Sim: `cheondung_hold_replay.py --g --grav_force` (gravity direction from the log, force on the foot tip along gravity).
| Test | Robot deflection / motor torque | Sim identified model (Kp 20) deflection / torque | Reading |
|---|---|---|---|
| FL fore–aft (bottle resting on it) | hip 7.2–7.6° / 2.65 N·m | 10.4–11.1° / 3.5–3.8 | load partly supported |
| RL fore–aft (bottle hanging) | hip ≈ 9.2° (leg weight included) / ≈ 3.2 N·m | 10.5–11.7° / 3.6–4.0 | hip ≈ 0.85× → Kt·Kp nominal |
| RL sideways (bottle hanging) | roll 4.1° / 1.4 N·m | 12.5–16.4° / 3.9–5.1 | roll only 1/3 |
- The roll torque from the leg's own weight (±0.8 N·m) agrees with the nominal Kt → the "Kt is 3× larger" hypothesis is rejected. The bottle was hanging, so "partly supported" is rejected as well.
- Conclusion: load-proportional friction in the roll reducer (PPA-CF cycloid 18:1 + belt 2:1). At rest the reducer carries about 60 % of the load (back-driving efficiency ≈ 0.4); when driving the forward efficiency is ≈ 0.6.
- Model: `stiction_load_range` (actuators.py, off by default). Friction limit = F_s + c·|torque through the reducer| → (F_s + c|t|)/(1 − c) when f has the sign of the drive torque (supporting), (F_s + c|t|)/(1 + c) when opposite (driving). One-joint test with c 0.61 → 1.43 N·m / 4.10° (robot 1.41 / 4.13).
- Hold replay (RL): sideways +5.0 / −3.9° with roll c 0.6 (robot +4.1 / −3.8); fore–aft 9.6 / −8.3° with hip c 0.1.
- Chirp: roll c 0.6 alone worsens the roll RMSE (0.57 → 0.73); lowering F_s to 0.3 restores it (0.61) → roll F_s 0.3 + c 0.65.
- Walking: roll drive torque (FR, |τ|95) robot forward 5.2 / boost+ 9.9 / standing 2.1 N·m vs load-friction model 4.3–5.0 / 6.1–7.0 / 2.5–2.9 → magnitudes agree.

## Cause of the knee swing in walking (2026-11-25)
- Less or saturating viscous friction (V05, V0, VS1, VS05): does not reproduce the swing and worsens the chirp → rejected.
- Double stiffness (HK2, LC6 HK2): reproduces the swing, but the knee drive torque is 1.7× the robot's (forward 11 vs 6.3 N·m) and the hip is too high as well → rejected.
- Armature ×0.5 (Kp 1): reproduces the swing and the hip amplitude (distance metric 0.255) with an equal chirp fit → the real rotor inertia is smaller than estimated.

## Final S2R8 model (on the PC, being verified)
- Ranges (relative to gain 1; `friction_follows_gain`: viscous and static friction are multiplied by the sampled Kp factor): viscous unchanged, static friction roll 0.15–0.5 / hip 0.25–0.6 / knee 0.08–0.3, load-proportional c roll 0.45–0.75 / hip 0–0.25 / knee 0–0.35, gain hip and knee 0.8–1.3 / roll 0.8–1.25 (shared by Kp and Kd), armature ×0.35–0.8, backlash / zero / delay unchanged.
- Evaluation: S2R8Id2 (Kp 1, armature 0.5, roll F_s 0.3 + c 0.65, hip c 0.15) and the variants A035, H075, K3.

## S2R8 training result (2026-11-25, v24_s2r8)
- Final ranges: armature ×0.3–0.75, knee load-proportional c 0.05–0.4 (rest as above). Runner save_interval 25.
- Training: S2R7 23399 → 25398 (2000 iterations, 13:13–16:34, slowing from 5.1 to 6.8 s per iteration), then 25398 → 25847 (450 iterations, 16:39–17:19).
- Mean reward flat at ~42 from 23500; 41.6 → 40.7 during the extra training. Episodes ended by a fall ~5 %.
| Metric (StudentS2R8 environment; 23399 in the S2R5 environment) | 23399 | 25398 | 25847 |
|---|---|---|---|
| Stair ascent gain forward / back / side [cm] | 4.8/5.3/2.5 | 5.2/13.7/2.2 | 4.7/11.1/2.6 |
| Stair ascent stumbles forward / back [/s] | 1.31/2.82 | 1.20/2.93 | 1.50/3.59 |
| Flat tracking ratio forward / back / side | 0.90/0.80/0.72 | 0.86/0.82/0.70 | 0.86/0.82/0.73 |
| Push 1.0 falls forward / back / side [%] | 2/1/2 | 4/4/2 | 0/4/3 |
| Front foot apex, forward 0.46 (sim Id2) [cm] | 4.3–4.9 | 1.7–1.8 | 1.3–1.5 |
- The S2R8 policy swings the knee less (front knee p2p forward 44 → 22°) and takes longer strides (boost hip 30–33 → 46–51°). The front foot lift is lower → watch for stumbling on the robot.
- Recommended for the robot: model_25398 (25847 brings no gain). Reference for comparison: 23399.

## Next
- Robot test (25398): stumbling, rear leg roll splay (on-hold item 4), roll tracking at boost, body angular rate.
- If the foot height is low, consider a foot height / knee bend reward in the next round.
