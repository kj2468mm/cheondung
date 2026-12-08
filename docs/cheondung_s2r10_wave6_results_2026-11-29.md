# Cheondung — 8h queue results (2026-11-28 23:58 → 2026-11-29 07:55)

Queue: smoke S2R10a / S2R10b / wave6 → wave E6 1200 it → S2R10a 1500 it → S2R10b 1500 it, then evals. All jobs returncode 0.

## Wave E6 (cheondung_emote_wave6/2026-11-29_00-00-41, from E5 10125, clip 9)
E6 = E5 + idle standing-pose joint term (idle_stand_joints_exp, std 0.1 rad, w 2.0) + idle 1.0–3.0 s.

| metric | E5 10125 | E6 10925 | E6 11324 |
|---|---|---|---|
| stand after emote [deg] | 8.8 | 2.9 | **2.6** |
| joint RMS [deg] | 6.1 | 5.1 | **4.9** |
| FR hip [deg] | 8.2 | 8.0 | 7.9 |
| unexpected lifts [/s] | 1.34 | 1.20 | 1.20 |
| ori max [deg] | 9.3 | 5.3 | 5.5 |
| falls | 0 % | 0 % | 0 % |

Exported: cheondung_pi_rl/policy_emote_wave_e6_11324.npz (cmd_dim 7, clip 9). Pi code still loads E5 (EMOTE_FILES) — switching needs a CTRL_VER bump (RL26).

## S2R10a / S2R10b vs S2R9b 29600 (both from 29600, last model 31099)
- S2R10a: cheondung_student_s2r10a/2026-11-29_01-07-14/model_31099.pt (roll_swing_motion, -0.05)
- S2R10b: cheondung_student_s2r10b/2026-11-29_03-42-27/model_31099.pt (foot clearance without roll lift)

Straight walk, sim_log (S2R8Id2 env, robot profile, 32 robots). Roll p2p = p95–p5 of roll angle, mean over legs; swing dev = p90 |roll − stance mean| in swing; apex = mean swing max of foot height above ground.

| vx | metric | 29600 | S2R10a | S2R10b |
|---|---|---|---|---|
| 0.46 | roll p2p [deg] | 6.19 | 6.02 | **5.48** |
| 0.46 | roll swing dev [deg] | 4.00 | 3.49 | **3.13** |
| 0.46 | knee p2p [deg] | 30.3 | 31.0 | 33.9 |
| 0.46 | apex [mm] | 8.5 | 8.9 | 9.0 |
| 1.0 | roll p2p [deg] | 8.56 | 7.33 | **7.22** |
| 1.0 | roll swing dev [deg] | 5.59 | 4.50 | **4.24** |
| 1.0 | knee p2p [deg] | 36.3 | 37.0 | 39.5 |
| 1.0 | apex [mm] | 11.2 | 10.7 | 11.8 |
| 1.0 | vx ratio | 0.687 | 0.687 | 0.706 |

S2R10a at 0.46: front roll p2p went up (6.28 → 6.78), rear down (6.10 → 5.25).

Terrain (stairs_check, S2R8 env, 600 robots):
- flat fwd ratio: 29600 0.83 (promote 80 %), S2R10a 0.83 (80 %), S2R10b 0.78 (48 %)
- stairs up / down / slope: all three within ~±0.03 ratio; falls 0–4 % (S2R10a stairs_up back 4 %, stairs_down fwd 2 %; S2R10b stairs_down side 2 %)
- push 1.0 flat fwd: 0.78 / 0.77 / 0.74; falls 1–4 %

## Reading
- Both cut straight-walk roll motion ~15 % at 1.0 m/s; S2R10b also at 0.46 (−11 %). Neither removes it.
- S2R10b moves the lift to the knee (knee swing +3 deg) as intended; costs flat forward tracking (0.83 → 0.78).
- S2R10a keeps tracking but shifts roll from rear to front legs at low speed.
- Candidate for a robot test: S2R10b 31099. Next training option (not started): S2R10c = a + b from S2R10b 31099.
