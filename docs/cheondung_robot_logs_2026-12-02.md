# Cheondung — robot log analysis, 2026-12-02 (Pi RL33, walking S2R9b 29600, wave E6 11324)

Logs rl_log_20261201_010433 … 160314 (UTC; 10:04 KST 12-01 … 01:03 KST 12-02). Earlier logs of the same day: cheondung_robot_logs_2026-12-01.md.

## Logs

| log | KST | length | content |
|---|---|---|---|
| 011449 | 12-01 10:14 | 45.4 min | long walk, max policy cmd 1.0 |
| 010433 | 12-01 10:04 | 8.7 min (parts) | long walk, max 1.0 |
| 054816 | 14:48 | 3.7 min | medium walk, max 0.52 |
| 064340 | 15:43 | 2.7 min (parts) | medium walk + sit |
| 064631 | 15:46 | 3.4 min | medium walk |
| 065036 | 15:50 | 2.2 min | medium walk + sit; **ended by RR knee (0x013) E3** |
| 144520 | 23:45 | 4.7 min | tilt, 3 waves (final save left as .npz.tmp, complete) |
| 160314 | 12-02 01:03 | 3.6 min | 4 waves (final save left as .npz.tmp, complete) |

- .npz.tmp = final save written but not renamed: power was cut right after the stop. Wait for "log saved" before power-off.

## Walking

| | 11-30 (04:01) | 12-01 long / medium |
|---|---|---|
| odo / controller value | 1.10–1.17 | 1.04–1.15 |
| odo / policy input | 0.80–0.93 | 0.80–0.89 (0.70 in 010433 and 065036 at 0.5) |
| best 2 s | 1.00 m/s | 0.93–0.96 m/s |
| heading error straight (mean) | ≈ 1° | +1.9 … +2.5° |
| yaw hold correction (mean) | 0.03 rad/s | **−0.05 … −0.066 rad/s** |
| sway 0.15–0.45 m/s yaw / roll / pitch | 2.6–2.9 / 2.9–3.0 / 3.7–4.6° | 3.1–3.4 / 3.2–3.7 / 3.0–4.2° |
| sway 0.45–0.7 m/s | — | 6.1 / 4.8 / 5.4° |

- Steady left-turn tendency, about 70 % larger than on 11-30; the yaw hold covers it (never at its limit).
- Turning in place tracks 0.98–1.03. Gait 2.28–2.30 Hz. Lateral drift ≤ 0.03 m/s.
- Standing knee current (load share proxy): FR 2.7–3.3 A, RL 2.3–2.7 A, FL 1.4–1.7 A, RR 0.8–1.5 A. The FR + RL diagonal carries more; front > rear.

## Wave (E6 11324), 7 runs — 6 held by KJ, 1 free (KJ 12-02)

- **Only 144520 @ 71 s was free-standing, and it fell.** The other 6 were held by hand, so their balance numbers (pitch hold, yaw creep) say nothing about the policy.

**The free run, phase time (s)**
- 1.25–1.95 shift: pitch 10° nose up as referenced; joints within 1–5°.
- 1.95 FR lifts. From here to 2.6 the body tips toward the lifted FR corner: pitch 10.4° nose up → 0° in 0.7 s (+15 … +40°/s), yaw rate +20 … +40°/s, FL roll and RR roll drift 10 / 20° off (the FL–RR diagonal is the tipping axis).
- 2.6–2.7 the policy drives the FR paw down (hip −91 → −53°) and lands on it (FR knee 21.6 A, rates ±240°/s).
- 2.8–3.0 bounce: pitch 22° nose up, roll −14°, RL kicks (RL hip +44°, RL roll +37° off).
- Then settles with the feet displaced (RL roll +12°, RR roll −16°, FL roll −15° off) and finishes the timeline. Total yaw +47°.
- Sim (64 envs): no fall, orientation error max 5.5°. So the 3-leg stance with FR up has enough margin in the sim but not on the robot.

**Roll check (KJ: roll torque looks different, friction is fine, CoM unsure)**
- Roll encoders: no missing frames and no freezes in the free wave; their motion is in the log.
- **FL roll is the saturated joint.** In 1.95–2.55 s the policy pulls the FL roll target away from the measured angle:

| run | FL roll target − measured, mean / max | torque asked (Kp 20) |
|---|---|---|
| free | −34 / −60° (target −44 → −108°, measured −31 → −42°) | up to 21 N m |
| held (6 runs) | −20 … −25 / −39 … −49° | 13.6–17.0 N m |

- The other rolls stay within 3–16°. Even held, the wave asks FL roll for about the full sim limit (16.6 N m = Kt 0.023 × 20 A × 36, gear loss not included). Free, it asks more and the joint is pushed back.
- Encoder kinematics vs IMU (plane through the FL / RL / RR feet vs gravity): 1–2° until 2.3 s, then 5.4° (2.4 s), 9.3° (2.5 s), 13.5° (2.6 s), mostly pitch-like; held runs stay at 2–5°. The body rotated more than the leg encoders explain: real tipping (a foot leaving the ground), not hidden roll play (roll play would show roll-like).
- Not measured: roll current (RL33 logs knee Iq only).

**Joint tracking (held runs, valid for joints only)**
- Joint RMS 4.8–6.3° (sim 4.9°). FR roll stroke −11 … +17° (sim −12 … +17°, reference ±23°): a policy limit.
- FL first step: FL knee 12–25° short at 1.0 s in every run.
- GC stall 147 ms at 196.5 s fell on the FL set-down of the last wave in 160314.

**Next options**
- Log roll Iq (0x019 / 0x018 / 0x021 / 0x020) in a wave test → real roll torque at the limit.
- Raise roll current_lim if the motor allows, and / or train Wave 7 with a lower, randomized roll effort so the policy does not lean on FL roll.
- Wave 7 also: shift the body further from the FR corner, base CoM and friction randomization, CoM margin reward.
- Measure the real CoM (one scale under each foot).

## Dropouts

- **065036 end: E3 from RR knee (0x013) alone** while walking backward (−0.4): Get_Iq stopped 0.16 s before the stop. First event outside the FL leg.
- 054816: FL hip + knee frozen 80 ms together at 2.7 s (near miss).
- 144520 / 160314 (after the knee board work): only 40 ms single misses, no near misses.
- So far: FL hip + knee (×4, morning), FL knee (11:00), RR knee (15:50). Two of the three single-node events are knees.
- Every run of 3+ min has the GC stall at 196.5 s (131–155 ms).
