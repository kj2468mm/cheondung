"""Evaluate a trained Cheondung terrain policy on one or more terrain types at every difficulty level.

Puts the robots on the chosen sub-terrains (default stairs_up; comma list allowed, e.g.
--terrain stairs_up,stairs_down,slope_up,rough), spread over levels 0..9 and three command
directions (forward, backward, sideways), runs the policy for a fixed time without disturbances and prints
per level and direction:
  * fell      share of robots that tipped over (gravity z > -0.5) or touched the ground with the base
  * climb     height gained (stairs/slope up) or lost (down) by the base [cm], and in steps
  * ratio     achieved / commanded travel (the terrain curriculum promotes at > 0.8, demotes at < 0.5)
  * stumble   sideways foot hits per robot per second (toe against a riser)
  * leg hit   share of time with hip/thigh/shank contact
This separates "cannot climb" (low climb, high fell/stumble/leg hit) from "climbs, but slower than
commanded" (good climb, ratio between 0.5 and 0.8 -> the curriculum never promotes).

Gait quality (per terrain and command direction, averaged over the robots that did not fall, while walking):
foot slip = mean summed speed of the feet in contact [m/s], power = mean sum |torque x joint speed| [W],
sway = RMS base roll / pitch rate [rad/s], diag = share of steps with a diagonal pair (FL-RR, FR-RL) out of phase.
Gait (same robots, after the first second): air = mean swing time per step [s], cadence = touchdowns per foot
per second [Hz] (= gait cycles per second), stride = distance travelled along the command per gait cycle [m].

--push S (0..1) turns the disturbances on at a fixed curriculum scale S: force pulses up to 60 N x S on the base
and velocity kicks up to (0.5 + 0.5 S) m/s and 0.5 S rad/s, each every 2..4 s (more often than in training,
6..12 s, so every robot is hit several times within --duration). Default 0 = no disturbances.

Usage (from the IsaacLab folder, after training has stopped):
    uv run --extra isaacsim python scripts/cheondung_stairs_check.py --task Isaac-Velocity-Rough-Cheondung
        --num_envs 600 --viz none --checkpoint latest physics=isaacsim_physx
        [--terrain stairs_up] [--speed 0.4] [--side_speed 0.3] [--duration 8] [--push 0.0] [--tag name]
Use 600 robots per terrain type (30 per level and direction). The log goes to
scripts/terrain_eval_<tag>_log.txt (tag defaults to the terrain list).
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args  # noqa: E402
from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)


def _pop_arg(name: str, default: str) -> str:
    """Remove '--name value' from sys.argv (the Isaac Lab parser does not know it) and return the value."""
    if name in sys.argv:
        i = sys.argv.index(name)
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TERRAINS = _pop_arg("--terrain", "stairs_up").split(",")
SPEED = float(_pop_arg("--speed", "0.4"))  # forward / backward command [m/s]
SIDE_SPEED = float(_pop_arg("--side_speed", "0.3"))  # sideways command [m/s] (trained range +-0.6 from round 4)
DURATION = float(_pop_arg("--duration", "8.0"))  # [s] (episode time-out is 20 s)
NUM_LEVELS = 10
DIRS = (("fwd", (SPEED, 0.0, 0.0)), ("back", (-SPEED, 0.0, 0.0)), ("side", (0.0, SIDE_SPEED, 0.0)))
PUSH = float(_pop_arg("--push", "0.0"))  # fixed disturbance scale (0 = off)
PUSH_EVERY = (2.0, 4.0)  # [s] interval of force pulses and of velocity kicks when --push > 0
TAG = _pop_arg("--tag", "_".join(TERRAINS))
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"terrain_eval_{TAG}_log.txt")


def log(line: str = ""):
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _terrain_names(gen_cfg) -> list[str]:
    """Sub-terrain name per terrain column (same rule as the curriculum generator)."""
    names = list(gen_cfg.sub_terrains.keys())
    props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=float)
    cum = np.cumsum(props / props.sum())
    return [names[int(np.min(np.where(j / gen_cfg.num_cols + 0.001 < cum)[0]))] for j in range(gen_cfg.num_cols)]


def _size_label(sub_cfg, level: int) -> str:
    """Obstacle size range of one level (difficulty in [level, level + 1] / num_levels)."""
    for attr, unit, mult in (
        ("step_height_range", "cm", 100.0),
        ("grid_height_range", "cm", 100.0),
        ("slope_range", "deg", None),
        ("amplitude_range", "cm", 100.0),
    ):
        r = getattr(sub_cfg, attr, None)
        if r is not None:
            lo = r[0] + level / NUM_LEVELS * (r[1] - r[0])
            hi = r[0] + (level + 1) / NUM_LEVELS * (r[1] - r[0])
            if mult is None:
                return f"{np.degrees(np.arctan(lo)):4.1f}-{np.degrees(np.arctan(hi)):4.1f}{unit}"
            return f"{lo * mult:4.1f}-{hi * mult:4.1f}{unit}"
    return "-"


def main():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(f"cheondung_stairs_check {time.strftime('%Y-%m-%d %H:%M:%S')}  args {sys.argv[1:]}\n")
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    gen = env_cfg.scene.terrain.terrain_generator
    col_names = _terrain_names(gen)
    for name in TERRAINS:
        if name not in col_names:
            print(f"[ERROR] terrain '{name}' not found, available: {sorted(set(col_names))}")
            return

    # fixed terrain, fixed (or no) disturbances, no fall resets, upright start, fixed commands
    env_cfg.curriculum.terrain_levels = None
    if getattr(env_cfg.curriculum, "push_force", None) is not None:
        env_cfg.curriculum.push_force = None
    ev = env_cfg.events
    if PUSH > 0.0 and all(getattr(ev, k, None) is not None for k in ("impulse_push", "impulse_push_reset", "push_robot")):
        ev.impulse_push.params["scale"] = PUSH
        ev.impulse_push.params["interval_range"] = PUSH_EVERY
        ev.impulse_push_reset.params["interval_range"] = PUSH_EVERY
        v, a = 0.5 + 0.5 * PUSH, 0.5 * PUSH  # same mapping as disturbances.push_curriculum
        ev.push_robot.params["velocity_range"] = {
            "x": (-v, v), "y": (-v, v), "roll": (-a, a), "pitch": (-a, a), "yaw": (-a, a)
        }
        ev.push_robot.interval_range_s = PUSH_EVERY
    else:
        if PUSH > 0.0:
            print("[WARN] this task has no disturbance events, running without --push")
        for name in ("impulse_push", "impulse_push_reset", "push_robot"):
            if getattr(ev, name, None) is not None:
                setattr(ev, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.terminations.base_contact = None
    cmd = env_cfg.commands.base_velocity
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_turn_envs"):
        cmd.rel_turn_envs = 0.0

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            print("[ERROR] No checkpoint found.")
            return
        log(f"checkpoint {resume_path}")

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        dev, n = u.device, u.num_envs
        ids = torch.arange(n, device=dev)
        n_t = len(TERRAINS)
        ter_id = ids % n_t
        j = ids // n_t
        level = j % NUM_LEVELS
        dir_id = (j // NUM_LEVELS) % len(DIRS)
        col = torch.zeros(n, dtype=torch.long, device=dev)
        for ti, name in enumerate(TERRAINS):
            cols = torch.tensor([c for c, nm in enumerate(col_names) if nm == name], device=dev)
            sel = ter_id == ti
            col[sel] = cols[torch.randint(len(cols), (int(sel.sum()),), device=dev)]
        terrain = u.scene.terrain
        terrain.terrain_levels[:] = level
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[level, col]
        cmds = torch.tensor([d[1] for d in DIRS], device=dev)[dir_id]

        u.reset()
        obs = env.get_observations()
        term = u.command_manager.get_term("base_velocity")
        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        foot_ids, _ = contact.find_bodies(".*_foot")
        leg_ids, _ = contact.find_bodies(".*_(hip|thigh|shank)")
        base_ids, _ = contact.find_bodies("base")
        feet_order = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        foot_c_ids, _ = contact.find_bodies(feet_order, preserve_order=True)
        foot_b_ids, _ = robot.find_bodies(feet_order, preserve_order=True)

        def applied_torque():
            act = getattr(robot, "actuators", None)
            eff = getattr(act, "applied_effort", None) if act is not None else None
            if eff is None:
                eff = robot.data.applied_torque
            return eff.torch if hasattr(eff, "torch") else eff

        q_slip = torch.zeros(n, device=dev)
        q_power = torch.zeros(n, device=dev)
        q_sway = torch.zeros(n, device=dev)
        q_diag = torch.zeros(n, device=dev)
        q_steps = torch.zeros(n, device=dev)
        g_air = torch.zeros(n, 4, device=dev)  # current swing time per foot
        g_air_sum = torch.zeros(n, device=dev)
        g_touch = torch.zeros(n, device=dev)
        g_prev = None
        g_steps = torch.zeros(n, device=dev)
        g_dist = torch.zeros(n, device=dev)
        settle = int(1.0 / u.step_dt)

        z0 = robot.data.root_pos_w.torch[:, 2].clone()
        z_max, z_min = z0.clone(), z0.clone()
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        cmd_dist = torch.zeros(n, device=dev)
        act_dist = torch.zeros(n, device=dev)
        stumbles = torch.zeros(n, device=dev)
        leg_hit_steps = torch.zeros(n, device=dev)
        dt = u.step_dt
        steps = int(DURATION / dt)
        log(f"checkpoint tag {TAG}: terrains {TERRAINS}, {n} robots, {DURATION:.0f} s, commands "
            + ", ".join(f"{k} {v}" for k, v in DIRS)
            + (f", disturbances scale {PUSH:.2f} every {PUSH_EVERY[0]:.0f}-{PUSH_EVERY[1]:.0f} s" if PUSH > 0.0 else ", no disturbances"))
        with torch.inference_mode():
            for i_step in range(steps):
                term.vel_command_b[:] = cmds
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                z = robot.data.root_pos_w.torch[:, 2]
                z_max = torch.maximum(z_max, z)
                z_min = torch.minimum(z_min, z)
                f = contact.data.net_forces_w.torch
                base_hit = torch.linalg.norm(f[:, base_ids], dim=-1).max(dim=1).values > 1.0
                fell |= (robot.data.projected_gravity_b.torch[:, 2] > -0.5) | base_hit
                # travel along the command (same rule as the terrain curriculum)
                c = cmds[:, :2]
                speed = torch.linalg.norm(c, dim=1)
                v = robot.data.root_lin_vel_b.torch[:, :2]
                along = torch.sum(v * c, dim=1) / speed.clamp(min=1.0e-6)
                cmd_dist += speed * dt
                act_dist += torch.minimum(along.clamp(min=0.0), speed) * dt
                ff = f[:, foot_ids]
                fxy = torch.linalg.norm(ff[..., :2], dim=-1)
                stumbles += ((fxy > 4.0 * ff[..., 2].abs()) & (fxy > 2.0)).float().sum(dim=1)
                leg_hit_steps += (torch.linalg.norm(f[:, leg_ids], dim=-1).max(dim=1).values > 1.0).float()
                # gait quality while standing (not fallen)
                ok = (~fell).float()
                fc = torch.linalg.norm(f[:, foot_c_ids], dim=-1) > 1.0
                vfoot = torch.linalg.norm(robot.data.body_lin_vel_w.torch[:, foot_b_ids, :2], dim=-1)
                q_slip += (vfoot * fc).sum(dim=1) * ok
                tau, qd = applied_torque(), robot.data.joint_vel.torch
                if tau.shape == qd.shape:
                    q_power += torch.abs(tau * qd).sum(dim=1) * ok
                else:
                    q_power[:] = float("nan")
                q_sway += torch.square(robot.data.root_ang_vel_b.torch[:, :2]).sum(dim=1) * ok
                q_diag += ((fc[:, 0] != fc[:, 3]) | (fc[:, 1] != fc[:, 2])).float() * ok
                q_steps += ok
                # gait: swing time and touchdowns per foot
                if g_prev is not None and i_step >= settle:
                    td = fc & ~g_prev
                    g_air_sum += (g_air * td.float()).sum(dim=1) * ok
                    g_touch += td.float().sum(dim=1) * ok
                    g_steps += ok
                    g_dist += torch.minimum(along.clamp(min=0.0), speed) * dt * ok
                g_air = torch.where(fc, torch.zeros_like(g_air), g_air + dt)
                g_prev = fc

        ratio = act_dist / cmd_dist.clamp(min=1.0e-6)
        for ti, name in enumerate(TERRAINS):
            sub_cfg = gen.sub_terrains[name]
            up = "down" not in name
            climb = (z_max - z0) if up else (z0 - z_min)
            r = getattr(sub_cfg, "step_height_range", None) or getattr(sub_cfg, "grid_height_range", None)
            log("")
            log(f"===== {name} =====")
            log(f"{'level':>5} {'size':>13} {'dir':>4} {'n':>3} {'fell%':>6} {'climb cm':>8} {'steps':>5} "
                f"{'ratio':>5} {'up%':>4} {'down%':>5} {'stumble/s':>9} {'leg hit%':>8}")
            for lv in range(NUM_LEVELS):
                step_h = r[0] + (lv + 0.5) / NUM_LEVELS * (r[1] - r[0]) if r is not None else None
                for di, (dname, _) in enumerate(DIRS):
                    sel = (ter_id == ti) & (level == lv) & (dir_id == di)
                    k = int(sel.sum())
                    if k == 0:
                        continue
                    cl = climb[sel].mean().item()
                    rt = ratio[sel]
                    log(
                        f"{lv:5d} {_size_label(sub_cfg, lv):>13} {dname:>4} {k:3d} "
                        f"{fell[sel].float().mean().item() * 100:6.0f} {cl * 100:8.1f} "
                        f"{(cl / step_h if step_h else float('nan')):5.1f} {rt.mean().item():5.2f} "
                        f"{(rt > 0.8).float().mean().item() * 100:4.0f} {(rt < 0.5).float().mean().item() * 100:5.0f} "
                        f"{stumbles[sel].mean().item() / DURATION:9.2f} {leg_hit_steps[sel].mean().item() / steps * 100:8.1f}"
                    )
            for di, (dname, _) in enumerate(DIRS):
                sel = (ter_id == ti) & (dir_id == di)
                log(f"[{name} {dname:4s}] all levels: fell {fell[sel].float().mean().item() * 100:.0f} %, "
                    f"ratio {ratio[sel].mean().item():.2f}, promote {(ratio[sel] > 0.8).float().mean().item() * 100:.0f} %")
            for di, (dname, _) in enumerate(DIRS):
                sel = (ter_id == ti) & (dir_id == di) & (~fell)
                if int(sel.sum()) == 0:
                    continue
                st = q_steps[sel].clamp(min=1.0)
                log(f"[{name} {dname:4s}] quality: foot slip {(q_slip[sel] / st).mean().item():.3f} m/s, "
                    f"power {(q_power[sel] / st).mean().item():.1f} W, "
                    f"sway {torch.sqrt(q_sway[sel] / st).mean().item():.2f} rad/s, "
                    f"diag {(q_diag[sel] / st).mean().item() * 100:.0f} %")
                gt = (g_steps[sel] * dt).clamp(min=1.0e-6)
                cad = g_touch[sel] / 4.0 / gt
                air = g_air_sum[sel].sum() / g_touch[sel].sum().clamp(min=1.0)
                stride = (g_dist[sel] / gt) / cad.clamp(min=1.0e-3)
                log(f"[{name} {dname:4s}] gait: air {air.item():.3f} s, cadence {cad.mean().item():.2f} Hz, "
                    f"stride {stride.mean().item():.3f} m")
        log(f"\nlog written to {LOG_PATH}")


if __name__ == "__main__":
    main()
