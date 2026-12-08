# Cheondung — perceptive locomotion plan: stairs + pillars + climbing (2026-12-03)

KJ 2026-12-03: start using the depth cameras; goal is better stairs, crossing stepping pillars of different heights (sketch: platform edge → row of pillars), and climbing over high obstacles — all with the depth camera. Camera poses and the Nano pipeline: cheondung_depth_cameras_2026-12-01.md.

## Reference sizes from similar robots

| robot | terrain | size |
|---|---|---|
| Unitree A1 (a bit larger) | real stepping stones | 30 cm tops, 15 cm apart; gaps up to 26 cm 100 %, stones 94 % |
| Unitree Go2 | stepping stones (RL) | could not learn below 12 cm stones |
| Go1 / Go2 | plank / beam | plank ≥ 18 cm, beam ≥ 9 cm, gaps up to 65 cm |
| ANYmal-D (≈ 2×) | stones / stepping beams | 20 cm stones, 12 cm height difference; beams 12–17 cm, 30–60 cm apart, 0–20 cm vertical |

Targets for Cheondung (KJ: "do as proposed"): stage 1 tops 25–30 cm, gaps 15 cm, ±3 cm; stage 2 tops 15–20 cm, gaps 15–20 cm, ±5–8 cm. Sim curriculum goes one step further (12 cm).

## Perceptive round 1 (Perc1, prepared 2026-12-03, v59_perc1_prep)

- Task Isaac-Velocity-Rough-StudentPerc1-Cheondung, runner cheondung_perc1 (S2R9 algorithm).
- Actor = S2R9b proprioceptive history + **fine height scan** (fine_scanner: 5 cm grid, 1.10 × 0.70 m, centre 0.15 m ahead of the base → x −0.40…+0.70 m, 23 × 15 = 345 points, noise ±2 cm). Critic and scan-based rewards keep the 0.1 m height_scanner.
- New tiles (S2R9b mix scaled to 65 %):
  - pillars 20 % (PillarsTerrainCfg, exact boxes): tops 32 → 12 cm, gaps 6 → 20 cm, height scatter 0 → ±8 cm, 40 cm pit, 1.2 m start platform.
  - climb_up 10 %: start inside a pit, wall 5 → 25 cm (base origin 24.5 cm high).
  - climb_down 5 %: start on a box, drop 5 → 25 cm.
- Start: S2R9b 29600 with zero weights on the 345 scan inputs (cheondung_make_tilt_init.py --append_inputs 345 --critic walk) → iteration 0 = the robot policy.
- Next rounds: foothold edge penalty if feet land on pillar edges; real map noise from the Nano logs (S4) in place of the ±2 cm uniform noise; Pi deployment needs the Nano to deliver the same 345-point grid.

## Why the blind / coarse setup cannot do pillars

- The walking policy is blind and cannot choose footholds.
- The 11 × 7 / 0.1 m scan misses 10–15 cm pillar tops.
- Footholds under and behind the body come from the map memory (D415 ≥ 0.6 m ahead, D405 +0.26–0.65 m); pillars need about ±2 cm there.

## Perc1 result (2026-12-03 14:44–19:44, 5 h limit)

- 2150 iterations (run 2026-12-03_14-44-27, last model_2150). Iteration time grew from 6 to 10 s as the levels rose.
- Terrain levels (0–9), start → 2150 it:

| tile | start | 2150 it |
|---|---|---|
| flat | 4.6 | 6.1 |
| rough | 4.4 | 6.8 |
| slope up | 4.4 | 6.5 |
| stairs up | 4.5 | 5.9 |
| stairs down | 4.5 | 3.2 |
| climb down (box) | 4.7 | 3.3 |
| **pillars** | 4.6 | **0.0** (all at level 0 from about 1000 it) |
| **climb up** | 4.6 | **0.4** |

- Falls (base_contact) went from 14 % to 16 %. Push curriculum dropped to 0.
- Diagnosis: the travel-ratio level rule promotes at more than 80 % of the commanded travel and demotes below 50 %. It demoted every episode with a sideways or backward command. Those commands are blocked by the pit walls on climb_up and impossible on pillars. stairs_up had the same problem earlier and was moved to a height-climbed rule.

## Perc1b (v61_perc1b_curriculum)

- curriculum.py terrain_levels_progress changes:
  - Height-type step size is read from step_height_range, pit_depth_range or box_height_range.
  - New per-type height_up_steps / height_down_steps.
  - New fwd_types: the travel rule applies only when at least fwd_share of the commanded travel was forward; other episodes keep their level.
  - Defaults keep the old behaviour for existing tasks.
- climb_up uses the height rule:
  - Promote when the climb is at least 0.8 × the wall height.
  - Demote when it is below 0.5 ×, only in episodes with at least 2 m of forward command.
- pillars uses the travel rule only in episodes that are at least 70 % forward.
- Task Isaac-Velocity-Rough-StudentPerc1b-Cheondung; resume from Perc1 model_2150.

### Perc1b result (2026-12-03 20:09 → 2026-12-04 ~08:04)

- Runs: 3000 it from 2150 to 5149 (run 2026-12-03_20-09-38), then continued from model_5149 (run 2026-12-04_02-39-49, stopped by its 325 min limit). About 7.5–8 s/it.
- Terrain levels (0–9). The restart at 5150 resets the levels, so the jump there is not progress.

| tile | 2150 | 3000 | 4000 | 5000 | 6849 |
|---|---|---|---|---|---|
| flat | 4.6 | 6.0 | 6.0 | 6.2 | 5.6 |
| rough | 4.4 | 6.2 | 6.6 | 6.5 | 6.2 |
| stairs up | 4.5 | 5.2 | 4.9 | 5.3 | 5.1 |
| stairs down | 4.5 | 3.1 | 2.8 | 2.7 | 2.8 |
| climb down (box) | 4.7 | 3.2 | 2.8 | 2.9 | 3.0 |
| **pillars** | 4.5 | 1.4 | 0.2 | **0.0** | **0.2** |
| **climb up** | 4.6 | 3.3 | 3.0 | 3.2 | **3.1** |
| falls (base_contact) | 7 % | 14 % | 11 % | 10 % | 10 % |

- The rule fix stopped the climb_up collapse: it holds at level ~3 (about an 11 cm wall). The climbed height is only about 0.5 of the wall, so the level does not rise.
- Pillars stay at level 0 (32 cm tops, 6 cm gaps) from ~4000 it, even when only forward episodes are judged. This is a real failure: every missed step drops the foot 40 cm into the pit and ends the episode, so there is almost no learning signal.
- Descending (stairs down, box down) stays weak at 2.8–3.0.

## Perc1c (v62_perc1c_pits_rewards, KJ 2026-12-04 06:23 / 06:37)

- Task Isaac-Velocity-Rough-StudentPerc1c-Cheondung (Perc1b + the changes below), runner cheondung_perc1.
- PillarsTerrainCfg.pit_depth_range = (0.05, 0.40): the pit is 5 cm deep at level 0, so a robot can step back out of a gap; 40 cm at level 9.
- pillar_gap_contact, weight −2.0: feet in contact below the pillar tops on pillar tiles. The threshold is half way between the lowest pillar top (−jitter) and the pit floor, from the tile config at the middle of the env's terrain row.
- climb_progress, weight +1.0: ground under the base above the pit floor divided by the wall height (0–1) on climb_up tiles.
- Checked on a mock env: a foot at −5 cm on level 0 counts; a top at −8 cm on level 9 does not; the pit floor at −40 cm counts; standing on the wall gives 1.
- Not yet added: a pillar edge penalty (add it if feet are seen slipping off edges).
- Schedule (KJ): queued after the Perc1b continuation ends (~08:04), from its last checkpoint. Everything stops at 09:00 on 2026-12-04, so this is an early check only (about 350 it).

## Depth-image student (planned, KJ 2026-12-03 "ㅇㅇ")

- Approach: the Perc1x height-scan policy is the teacher. Distil a depth-image student with DAgger (rsl_rl 5.5.1 DistillationRunner).
- Student input: proprioception plus downsampled depth from the D415 (and later the D405) at the CAD poses.
- The student needs memory (GRU), because neither camera sees under the feet. rsl_rl 5.5.1 has CNNModel and RNNModel but no CNN+GRU model, so a custom class is needed. rsl_rl resolves "module:Class" names, so it can live in the cheondung package.
- Deployment: a CNN encoder on the Nano sends a latent at 10 Hz; the policy stays on the Pi at 50 Hz.
- Still to check: the Isaac Lab camera sensor / renderer API of this version. This needs read access to C:\IsaacLab\source\isaaclab.

## Plan

| step | content | gate |
|---|---|---|
| P1 perception (camera S0–S4) | Nano capture → 2.5D map → UDP → Pi logging; real map error model | stair edges stable within ±1–2 cm while walking |
| P2 stairs + pillars + climb in sim (Perc1 → Perc1b → Perc1c) | fine scan actor, new tiles, pit depth curriculum, foothold and climb rewards | sim levels rise on pillars / climb tiles |
| P2b depth student | distil the best Perc1x teacher into a depth-image + GRU student | student matches the teacher's levels |
| P3 noise from P1 | replace uniform noise with logged map / depth errors (latency, drift, holes) | sim success holds |
| P4 robot | mock-up pillars (low first), boxes for climbing, harness | crosses without a fall |
