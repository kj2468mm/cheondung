# Training code

The Cheondung task and scripts that sit on top of Isaac Lab 3.0. Isaac Lab itself is not included.

## Installation

1. Install [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0 (this project uses `release/3.0.0` with the uv environment).
2. Copy the content of `isaaclab_cheondung/` to the location below, under the name `cheondung`:
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/cheondung/`
3. Copy the files of `isaaclab_scripts/` into `IsaacLab/scripts/`.
4. Set the URDF path with an environment variable: `CHEONDUNG_URDF=<this repository>/description/urdf/cheondung.urdf`

## Layout

| File (`isaaclab_cheondung/`) | Content |
|---|---|
| `cheondung_cfg.py` | Robot asset (URDF, initial pose, actuators) |
| `actuators.py` | Actuator model fitted to chirp tests on the robot (friction, delay, backlash, speed-dependent torque limit) |
| `rough_env_cfg.py`, `flat_env_cfg.py` | Basic velocity-tracking environments |
| `teacher_student_env_cfg.py` | Teacher–student environments and the variants of each S2R round (names ending in S2R9, S2R11l and so on) |
| `rewards.py`, `observations.py`, `commands.py`, `events.py`, `disturbances.py`, `curriculum.py`, `terrains.py` | Rewards, observations, commands, randomization, disturbances, curriculum, terrain |
| `emote_*.py`, `tilt_*.py` | Environments for the gesture and body-tilt policies |
| `agents/rsl_rl_ppo_cfg.py` | PPO settings |

The registered task names are in `__init__.py` (for example `Isaac-Velocity-Rough-StudentS2R9-Cheondung`).

## Examples

```
uv run --extra isaacsim python scripts/reinforcement_learning/train.py --task Isaac-Velocity-Rough-StudentS2R11l-Cheondung --viz none physics=isaacsim_physx --checkpoint <previous model.pt> --max_iterations 1000
uv run python scripts/cheondung_export_policy.py --ckpt logs/rsl_rl/<experiment>/<run>/model_N.pt
```

| Script (`isaaclab_scripts/`) | Content |
|---|---|
| `cheondung_export_policy.py` | Export a checkpoint to `policy_*.npz` for the Pi |
| `cheondung_sim_log.py` | Write a simulated walking log in the same format as the robot log |
| `cheondung_terrain_check.py`, `cheondung_stairs_check.py` | Terrain, stairs and push evaluation |
| `cheondung_chirp_replay.py`, `cheondung_hold_replay.py` | Replay the robot's chirp and hold tests in simulation (actuator fit) |
| `cheondung_make_*_init.py`, `cheondung_set_std.py` | Build initial weights for stage changes such as teacher → student |
| `cheondung_autoq.py` | Job queue runner (runs JSON jobs in order) |
| `cheondung_keyboard.py` | Drive the robot with the keyboard and watch |

## `analysis/`

- `logan/`: robot log analysis (foot paths by forward kinematics, touchdown, lag comparison).
- `wrep/`: walking replay and model comparison. `round_report.py` builds the result table of a round (touchdown approach angle, overshoot, descent speed, swing height, speed tracking, terrain).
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
| URDF (for the training config) | `CHEONDUNG_URDF` | — | `~/cheondung/description/urdf/cheondung.urdf` |
