# LP-ACRL reading notes (2026-12-09)

Source: arXiv 2601.17428v1, "Scaling Rough Terrain Locomotion with Automatic Curriculum Reinforcement Learning"
(Li, Li, Hutter, ETH RSL). Read through a fetch agent (HTML version, whole text); figures were not read.
KJ gave it as a reference for the training direction; agreed use: teacher training of the camera stage (hole
terrain) and maybe command sampling. Not for the S2R11 fine-tunes.

## Method (what the paper states)
- Task space is discrete: terrain type (categorical) x bins of the continuous command dimensions.
  Scaled experiment: |vx| 0-2.5 m/s in 5 bins of 0.5, |wz| 0-3.0 rad/s in 6 bins of 0.5, 5 terrain types
  (stairs up / down, random rough, slope up / down) x 4 difficulty levels = 600 tasks. Sign sampled uniformly,
  +v and -v are one task. vy 0-0.5 m/s, not a bin axis (inferred from 5 x 6 x 5 x 4 = 600).
- Terrain levels: stairs step 0.05-0.20 m, slope gradient 0-0.40, rough height 0.02-0.10 m.
- Performance per task: mean episodic reward of the episodes sampled for it in curriculum stage j.
- Learning progress: LP_j(task) = R_j(task) - R_{j-1}(task). Signed (not absolute): a task that gets worse is
  sampled less; the absolute version (ALP baseline) over-samples tasks that only oscillate.
- Sampling: p_{j+1}(task) = softmax(LP_j / beta).
- Obs: 48 proprioceptive + 275 height samples (2.4 m x 1.0 m, 0.1 m grid); real robot uses an LSTM + MLP student on
  noisy elevation maps. Isaac Lab, rsl_rl, ANYmal D. Tracking kernel exp(-|e|^2 / 0.25) (= our std 0.5).
- Results only as figures: 80 % task success within 1500 iterations where most baselines do not reach it by 3000.
  Success = episode > 900 steps and tracking error (with fall penalty) < 30 % for vx and wz.
  Baselines: uniform, low-reward-first, absolute LP, PLR, hand-made speed schedule.

## Not in the paper (must be chosen by us)
- beta, length of a "stage", how R is averaged, any smoothing (EMA), any minimum probability / uniform mixing,
  reward normalisation, number of envs, PPO settings, domain randomisation. No ablations, no limitations section,
  nothing on adding terrains later or fine-tuning an existing policy.

## Notes for our implementation (mine)
- Softmax of raw reward differences depends on the reward scale -> normalise LP (e.g. by the reward std over tasks)
  before the softmax, and keep a floor probability per task so no task starves and LP stays measurable.
- A task sampled rarely has a noisy R -> average over a fixed number of episodes or use an EMA per task.
- Our hook: curriculum.py already assigns terrain levels at reset (terrain_levels_progress); an LP sampler would
  replace that with "draw (terrain type, level, command bin) from p" at reset and log R per task.
- Hole terrain: tasks = hole shape (round / square) x size x density x command bin.
