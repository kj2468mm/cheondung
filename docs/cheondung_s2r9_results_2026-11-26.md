# Cheondung S2R9 training results (2026-11-26)

Goal: better stair ascent and less roll sway at boost, without making the rest (flat gait, speed) worse. Training continued from 25398 (RL17, satisfying on the robot).

## Changes (S2R9, teacher_student_env_cfg.py)
- Stair ascent tiles 0.15 → 0.22 (boxes 0.10 → 0.06, downhill slope 0.125 → 0.095)
- Foot height reward for stair tiles only, foot_clearance_stairs (target 8 cm + min(7 cm, step height difference), std 0.02, weight 1.0)
- roll_mode_motion × (1 + 4(|vx| − 0.5)), capped at ×3
- S2R9b: the roll factor above relaxed to a cap of ×1.5 (vx_gain 1), trained 30 min further from 27775 → 28100
- S2R9b2: S2R9b settings unchanged, trained 5 h further from 28100 → 30950 (to recover speed)

## Course
- First run: 01:44–05:44, 25398 → 27775 (run 2026-11-26_01-44-46)
- 05:44 the continuation failed: with a folder given to --checkpoint the CLI overwrites load_checkpoint and errors → PC idle 05:47–08:02 (about 2 h lost). The r1end evaluation failed for the same reason. From now on only the exact model_X.pt path is used.
- S2R9b: 08:07–08:39, 27775 → 28100 (run 2026-11-26_08-07-23)
- S2R9b2: 10:59–15:59, 28100 → 30950 (run 2026-11-26_10-59-32). 31100 was not reached (3 evaluations cancelled, 30950 used instead).
- Checkpoints are saved every 25 iterations (model_25400, 25425 …)

## Evaluation (same tests as for 25398: S2R8 environment stairs / slopes / flat 0.4 / −0.4 / 0.3, push 1.0, S2R8Id2 with the robot's command profile; by /tmp/cmp.py)
| Metric | 25398 | 26400 | 27400 | 27775 | 28100 (S2R9b) |
|---|---|---|---|---|---|
| Stair ascent 8–12 cm, forward height gain [cm] | 4.2 | 6.9 | 11.3 | 9.1 | **12.1** |
| 〃 stumbles [/s] / leg hits [%] | 2.25 / 6.9 | 2.33 / 4.3 | 1.30 / 2.0 | 1.85 / 4.6 | 1.62 / 1.8 |
| Boost 1.0 roll amplitude [°] | 9.4 | 8.3 | 7.7 | 8.1 | 7.9 |
| Forward 0.46 roll amplitude [°] | 3.6 | 2.9 | 2.8 | 2.8 | 2.5 |
| Flat tracking forward / back / side | 0.86/0.82/0.70 | 0.80/0.80/0.69 | 0.79/0.83/0.70 | 0.81/0.80/0.70 | 0.82/0.79/0.69 |
| Uphill slope forward / stair descent forward | 0.76 / 0.82 | 0.70 / 0.79 | 0.69 / 0.75 | 0.70 / 0.76 | 0.71 / 0.78 |
| Push falls forward / back / side [%] | 4/4/2 | 0/4/1 | 2/4/2 | 2/4/4 | 2/4/3 |
| Sim boost 1.0 speed [m/s] | 0.71 | 0.73 | 0.58 | 0.61 | 0.67 |
| Sim forward 0.46 speed | 0.44 | 0.41 | 0.42 | 0.42 | 0.43 |
| Body roll rate rms at boost | 0.35 | 0.36 | 0.33 | 0.35 | 0.35 |

### S2R9b2 (28100 → 30950)
Gate: flat, uphill slope and stair descent tracking forward / back within −0.03 of 25398, boost speed ≥ 0.69, forward 0.46 speed ≥ 0.43, push falls at most 4/4/2 (+1 allowed), boost roll ≤ 8.5°, forward roll ≤ 3.6°, stair ascent 8–12 cm gain ≥ 9 cm.

| Metric (gate) | 25398 | 28100 | 28600 | 29100 | 29600 | 30100 | 30600 | 30950 |
|---|---|---|---|---|---|---|---|---|
| Flat forward / back (≥0.83/0.79) | 0.86/0.82 | 0.82/0.79 | 0.84/0.79 | 0.85/0.81 | 0.83/0.79 | 0.82/0.77 | 0.80/0.81 | 0.84/0.79 |
| Uphill slope forward / back (≥0.73/0.75) | 0.76/0.78 | 0.71/0.72 | 0.72/0.72 | 0.74/0.73 | 0.74/**0.73** | 0.76/0.72 | 0.70/0.74 | 0.74/0.71 |
| Stair descent forward / back (≥0.79/0.74) | 0.82/0.77 | 0.78/0.74 | 0.80/0.76 | 0.78/0.78 | 0.80/0.74 | 0.79/0.74 | 0.75/0.78 | 0.80/0.75 |
| Stair ascent 8–12 cm gain (≥9) | 4.2 | 12.1 | 5.4 | 9.8 | 12.0 | 21.0 | 5.8 | 8.3 |
| 〃 stumbles / leg hits | 2.25/6.9 | 1.62/1.8 | 1.73/2.0 | 1.15/1.2 | 1.52/1.6 | 0.70/3.8 | 2.00/1.1 | 1.95/2.0 |
| Push falls forward / back / side | 4/4/2 | 2/4/3 | 2/2/2 | 0/3/1 | 2/2/1 | 1/2/2 | 1/3/1 | 1/1/1 |
| Sim boost speed (≥0.69) | 0.71 | 0.67 | 0.67 | 0.60 | 0.70 | 0.72 | 0.72 | 0.71 |
| Sim forward 0.46 speed (≥0.43) | 0.44 | 0.43 | 0.44 | 0.44 | 0.43 | 0.42 | 0.43 | 0.45 |
| Boost roll amplitude (≤8.5°) | 9.4 | 7.9 | 8.6 | 8.7 | **8.6** | 8.7 | 8.9 | 9.3 |
| Forward roll amplitude (≤3.6°) | 3.6 | 2.5 | 3.1 | 3.6 | 3.3 | 3.8 | 4.2 | 3.8 |
| Body roll rate rms at boost | 0.35 | 0.35 | 0.38 | 0.36 | 0.36 | 0.41 | 0.40 | 0.40 |

- No checkpoint passes every gate.
- Closest: 29600 — only uphill slope backward 0.73 (gate 0.75) and boost roll 8.6° (gate 8.5°) fall short. Stairs 12.0 cm, speeds 0.70 / 0.43, push 2/2/1.
- Stair detail (29600 vs 30950): high steps 8–12 cm forward gain 12.0 vs 8.3 cm, stumbles 1.52 vs 1.95 /s; backward 18.0 vs 12.5 cm; on low steps (levels 3–5) forward 30950 is ahead (18.8 vs 14.9 cm); descent equal.
- Trend: with longer training the boost speed recovers from 0.67 to 0.71–0.72, but the boost roll grows again from 7.9° to 9.3° (speed and roll trade against each other). The stair ascent gain jumps between 5 and 21 cm from checkpoint to checkpoint. Uphill slope backward (0.71–0.74) stays below 25398 (0.78) throughout S2R9 — probably the changed tile shares (less downhill slope).

## Assessment
- Stair ascent (high steps) and roll sway clearly improved in S2R9. But forward tracking dropped by 4–7 % and so did the boost speed → the "must not get worse" criterion is not met.
- S2R9b2 recovered the speed, and the roll came back by the same amount. The checkpoint that keeps both roll and speed is near 29600.
- **KJ's decision (16:48): 29600 adopted.** RL19 = can_do_rl_f.py CTRL_VER RL19, POLICY_FILE policy_s2r9b_29600.npz (on the PC). Export by autoq 20261126_1650_10_export_29600 (runs after the tilt training, about 19:30, or by hand). Config backup cheondung_versions/v25_s2r9 + README EN/KR.
- Fallbacks: 28100 (best roll, slow, already exported), 25398 (previous robot default, RL18).
- Next ideas: tie the roll cost less to the speed but add a cost on the body roll rate in the boost range; restore the downhill slope tile share (0.095 → 0.125).
