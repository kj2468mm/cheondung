"""Print terrain generator, command ranges and a few scene facts of a resolved task config.
Usage (Isaac Lab folder): CFG_TASK=<task id> uv run --extra isaacsim python <this file>"""
import os
import sys

sys.argv = sys.argv[:1]
import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

for task in os.environ["CFG_TASK"].split(","):
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=False)
    tg = env_cfg.scene.terrain.terrain_generator
    print(f"== {task}")
    print("  envs", env_cfg.scene.num_envs, "episode_s", env_cfg.episode_length_s, "max_init_level", env_cfg.scene.terrain.max_init_terrain_level)
    for k in ("size", "num_rows", "num_cols", "curriculum", "difficulty_range", "border_width"):
        print("  gen", k, getattr(tg, k, None))
    for name, st in tg.sub_terrains.items():
        d = {k: v for k, v in vars(st).items() if k not in ("function", "size", "flat_patch_sampling") and v is not None}
        print(f"  tile {name:14s} {type(st).__name__:34s} {d}")
    c = env_cfg.commands.base_velocity
    print("  cmd", type(c).__name__, {k: v for k, v in vars(c).items() if k in ("resampling_time_range", "rel_standing_envs", "heading_command", "rel_heading_envs")})
    print("  cmd ranges", vars(c.ranges))
    print("  agent", agent_cfg.experiment_name, "iters", agent_cfg.max_iterations, "steps", agent_cfg.num_steps_per_env, "save", agent_cfg.save_interval)
    a = agent_cfg.algorithm
    print("  alg", {k: getattr(a, k, None) for k in ("learning_rate", "schedule", "entropy_coef", "desired_kl", "num_learning_epochs", "num_mini_batches")})
