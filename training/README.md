# Training code

The Cheondung task and scripts that sit on top of Isaac Lab 3.0. Isaac Lab itself is not included.

## Installation

1. Install [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0 (this project uses `release/3.0.0` with the uv environment).
2. Copy the content of `isaaclab_cheondung/` to the location below, under the name `cheondung`:
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/cheondung/`
3. Copy the files of `isaaclab_scripts/` into `IsaacLab/scripts/`.
4. Set the URDF path with an environment variable: `CHEONDUNG_URDF=<this repository>/description/urdf/cheondung_mass1220.urdf` (weighed leg masses, the default since 2026-12-20)

## Layout

| File (`isaaclab_cheondung/`) | Content |
|---|---|
| `cheondung_cfg.py` | Robot asset (URDF, initial pose, actuators) |
| `actuators.py` | Actuator model fitted to chirp tests on the robot (friction, delay, backlash, speed-dependent torque limit) |
| `rough_env_cfg.py`, `flat_env_cfg.py` | Basic velocity-tracking environments |
| `teacher_student_env_cfg.py` | Teacher–student environments and the variants of each round (names ending in S2R9, S2R11l, Fix3, Stairs1, Jump10, Down3, Flat3 and so on) |
| `rewards.py`, `observations.py`, `commands.py`, `events.py`, `disturbances.py`, `curriculum.py`, `terrains.py` | Rewards, observations, commands, randomization, disturbances, curriculum, terrain |
| `symmetry.py` | Left-right mirror loss |
| `emote_*.py`, `tilt_*.py` | Environments for the gesture and body-tilt policies |
| `agents/rsl_rl_ppo_cfg.py` | PPO settings |

The registered task names are in `__init__.py` (for example `Isaac-Velocity-Rough-StudentS2R9-Cheondung`).

### Lines of training

| Task name | Purpose |
|---|---|
| S2R… , Fix… | Normal walking on mixed terrain. Fix3 and later use the corrected actuator model |
| Flat1–Flat3 | Normal walking on flat and uneven ground, without stairs. Flat2 opens the speed range above 1.0 m/s, Flat3 keeps the slow commands in it |
| Stairs1, StairsT1–T3 | Low stairs: blind policy, then teachers with a height scan |
| Jump1–Jump11 | High steps up (goal: continuous 25 cm on a 0.31 m tread) |
| Down1–Down3 | Steps down |
| Perc…, Cam…, Holes1, Depth1 | Camera stage: teachers with a height scan and the depth encoder (paused) |
| S2R8M… (evaluation only) | S2R8 terrain with corrected actuator models; `S2R8M5` holds all corrections |

What each variant changed and what came out is in [`../docs/version_history.md`](../docs/version_history.md).
Policies trained with an action clip of 9 (Jump7, Jump11) need the same clip in evaluation.

## Examples

```
uv run --extra isaacsim python scripts/reinforcement_learning/train.py --task Isaac-Velocity-Rough-StudentS2R11l-Cheondung --viz none physics=isaacsim_physx --checkpoint <previous model.pt> --max_iterations 1000
uv run python scripts/cheondung_export_policy.py --ckpt logs/rsl_rl/<experiment>/<run>/model_N.pt
```

| Script (`isaaclab_scripts/`) | Content |
|---|---|
| `cheondung_export_policy.py` | Export a checkpoint to `policy_*.npz` for the Pi |
| `cheondung_sim_log.py` | Write a simulated walking log in the same format as the robot log; `--cmd_log` replays the commands of a robot run |
| `cheondung_terrain_check.py`, `cheondung_stairs_check.py` | Terrain, stairs and push evaluation |
| `cheondung_chirp_replay.py`, `cheondung_hold_replay.py` | Replay the robot's chirp and hold tests in simulation (actuator fit) |
| `cheondung_make_*_init.py`, `cheondung_set_std.py` | Build initial weights for stage changes such as teacher → student |
| `cheondung_depth_distill.py` | Train the depth image encoder (CNN + GRU) that predicts the height scan |
| `cheondung_autoq.py` | Job queue runner (runs JSON jobs in order) |
| `cheondung_keyboard.py` | Drive the robot with the keyboard and watch |

## `analysis/`

- `logan/`: robot log analysis (foot paths by forward kinematics, touchdown, lag comparison). `bat_fit.py` takes the battery's resistance, capacity and voltage table from the logs, `homing_check.py` finds a skipped hip belt between two homings.
- `wrep/`: walking replay and model comparison. `round_report.py` builds the result table of a round (touchdown approach angle, overshoot, descent speed, swing height, speed tracking, terrain).
- `simgap/`: simulation against robot logs of the same policy (`s2r_cmp.py`), effect of the leg masses.
- `stairs/`, `stairs1/`: falls, stance and load on stairs and ledges, from the dumps of `cheondung_stairs_check.py`.
- `stress/`, `flat1/`: stress evaluations, true speed per command level.
- `autoq_helpers/`: helpers that show the queue ETA and stop the queue at a given time.

### Paths

The analysis scripts do not contain paths. They take them from [`analysis/cheondung_paths.py`](analysis/cheondung_paths.py), which looks in this order:

1. environment variable
2. `analysis/paths_local.json` (personal settings, not in git; copy `paths_local.example.json` and edit it)
3. default

| Item | Environment variable | Key in `paths_local.json` | Default |
|---|---|---|---|
| Isaac Lab location | `CHEONDUNG_ISAACLAB` | `isaaclab` | `~/IsaacLab` |
| Robot log folder | `CHEONDUNG_ROBOT_LOGS` | `robot_logs` | `training/data/robot_logs` |
| Scratch folder | `CHEONDUNG_CACHE` | `cache` | `training/cache` |
| URDF (for the training config) | `CHEONDUNG_URDF` | — | `~/cheondung/description/urdf/cheondung_mass1220.urdf` |
