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
A second table per terrain ("body contact split", rows start with "B") separates what "fell" mixes: tip% = tipped
over (gravity z > -0.5), touch% = body touched something while upright, long% = unbroken body contact > 1 s while
upright, fail% = tipped or long (the StairsT3 training rule on the climbing tiles), touch s = mean body contact
time of the robots that did not tip over.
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
        [--encoder <encoder_N.pt>] [--enc_delay 3,7] [--dump fwd|back|side]
--dump D: every step of the robots walking in direction D is saved to scripts/terrain_dump_<tag>.npz (base position
relative to the tile centre, gravity, velocities, joints in the policy order, targets, torques, foot contact sphere
positions and forces, base / leg hits; level, fell, tile geometry) for the fall analysis.
--encoder: the actor's fine height scan ("scan_actor") is replaced by the prediction of the Depth1 depth encoder
(scripts/cheondung_depth_distill.py; D415 / D405 ray-cast cameras are added to the scene, image error model and
latency as in its training). Adds a scan error table per terrain: RMSE [cm] of the scan the actor got (with
latency) and of the fresh prediction, by point class (flat / lower = holes and drops / higher = steps and walls,
relative to the median of the scan) and by position (rear x < -0.15 m, body, front x > 0.25 m).
--encoder flat: no cameras; the scan is replaced by its own median (level ground at the true height) = a robot
that cannot see holes or steps. Baseline for how much the actor gains from the scan.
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
ENCODER = _pop_arg("--encoder", "")  # Depth1 encoder checkpoint: walk on the predicted scan
ENC_DELAY = tuple(int(x) for x in _pop_arg("--enc_delay", "3,7").split(","))  # latency range [policy steps]
DUMP = _pop_arg("--dump", "")  # direction name (fwd / back / side): save every step of those robots (fall analysis)
SCAN_GROUP = "scan_actor"
JOINTS = [f"{g}_{j}_joint" for g in ("FL", "FR", "RL", "RR") for j in ("roll", "hip", "knee")]
FOOT_SPHERE = (0.0265, 0.0, -0.0974)  # contact sphere centre in the foot link frame [m] (as in cheondung_sim_log.py)


def _quat_apply(q, v):
    """Rotate v by unit quaternion q (x, y, z, w), both [..., 4] / [..., 3]."""
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)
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
        ("pit_depth_range", "cm", 100.0),
        ("box_height_range", "cm", 100.0),
        ("hole_size_range", "cm", 100.0),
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

    if ENCODER and ENCODER != "flat":
        from isaaclab_tasks.core.velocity.config.cheondung.teacher_student_env_cfg import _depth_cam_cfg

        for cam in ("d415", "d405"):
            c = _depth_cam_cfg(cam)
            c.update_period = 0.0
            setattr(env_cfg.scene, "depth_" + cam, c)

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
        _rb = u.scene["robot"]
        _m = _rb.data.body_mass.torch
        _b = list(_rb.body_names).index("base")
        print(f"[mass] urdf {os.path.basename(u.cfg.scene.robot.spawn.asset_path)}: legs {float((_m.sum(1) - _m[:, _b]).mean()):.3f} kg, "
              f"base {float(_m[:, _b].mean()):.3f} kg (min {float(_m[:, _b].min()):.3f}, max {float(_m[:, _b].max()):.3f}; randomized per env)")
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

        # feet in holes (hole tiles only): foot centre more than 3 cm below the tile's ground level
        in_hole_prev = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        hole_steps = torch.zeros(n, device=dev)
        hole_time = torch.zeros(n, device=dev)
        ground_z = terrain.env_origins[:, 2].clone()
        z0 = robot.data.root_pos_w.torch[:, 2].clone()
        z_max, z_min = z0.clone(), z0.clone()
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        # body contact split (StairsT3: a body touch while climbing is allowed, only a tip-over or a long touch fails)
        tipped = torch.zeros(n, dtype=torch.bool, device=dev)
        touch_steps = torch.zeros(n, device=dev)  # steps with body contact before a tip-over
        touch_run = torch.zeros(n, device=dev)  # current unbroken run of body contact [steps]
        touch_run_max = torch.zeros(n, device=dev)
        cmd_dist = torch.zeros(n, device=dev)
        act_dist = torch.zeros(n, device=dev)
        stumbles = torch.zeros(n, device=dev)
        leg_hit_steps = torch.zeros(n, device=dev)
        dt = u.step_dt
        steps = int(DURATION / dt)
        dump = None
        if DUMP:
            d_sel = torch.nonzero(dir_id == [d[0] for d in DIRS].index(DUMP)).squeeze(1)
            d_jids, _ = robot.find_joints(JOINTS, preserve_order=True)
            d_q0 = robot.data.default_joint_pos.torch[d_sel][:, d_jids].clone()
            d_off = torch.tensor(FOOT_SPHERE, device=dev).expand(len(d_sel), 4, 3)
            dump = {k: [] for k in ("pos", "g", "v", "w", "q", "qd", "tgt", "tau", "foot", "force", "base_hit", "leg_hit")}
        predictor = None
        if ENCODER:
            from cheondung_depth_distill import ScanPredictor, true_scan

            if ENCODER == "flat":

                class _Flat:
                    iteration, is_capture, scanner = -1, False, u.scene.sensors["fine_scanner"]

                    def __call__(self):
                        t = true_scan(self.scanner)
                        return t.median(dim=-1, keepdim=True).values.expand_as(t).clone()

                predictor = _Flat()
            else:
                predictor = ScanPredictor(u, ENCODER, ENC_DELAY)
            scanner = predictor.scanner
            pc = scanner.cfg.pattern_cfg
            ray_x = pc.func(pc, dev)[0][:, 0] + scanner.cfg.offset.pos[0]
            band = (ray_x > -0.15).long() + (ray_x > 0.25).long()  # 0 rear, 1 body, 2 front
            e_sq = torch.zeros(2, n, 9, device=dev)  # [used / fresh], env, class x 3 + band
            e_n = torch.zeros(2, n, 9, device=dev)
            e_sign = torch.zeros(2, n, 9, device=dev)
            log(f"encoder {ENCODER} (iteration {predictor.iteration}), latency {ENC_DELAY} steps")

            def add_err(k: int, pred: torch.Tensor, true: torch.Tensor):
                dev_med = true - true.median(dim=-1, keepdim=True).values
                cls = (dev_med > 0.04).long() + 2 * (dev_med < -0.04).long()  # 0 flat, 1 lower, 2 higher ground
                idx = cls * 3 + band[None, :]
                err = pred - true
                e_sq[k].scatter_add_(1, idx, err.square())
                e_sign[k].scatter_add_(1, idx, err)
                e_n[k].scatter_add_(1, idx, torch.ones_like(err))
        log(f"checkpoint tag {TAG}: terrains {TERRAINS}, {n} robots, {DURATION:.0f} s, commands "
            + ", ".join(f"{k} {v}" for k, v in DIRS)
            + (f", disturbances scale {PUSH:.2f} every {PUSH_EVERY[0]:.0f}-{PUSH_EVERY[1]:.0f} s" if PUSH > 0.0 else ", no disturbances"))
        with torch.inference_mode():
            for i_step in range(steps):
                term.vel_command_b[:] = cmds
                if predictor is not None:
                    used = predictor()
                    add_err(0, used, true_scan(scanner))
                    if predictor.is_capture:
                        add_err(1, predictor.fresh, predictor.fresh_true)
                    obs[SCAN_GROUP] = used
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                z = robot.data.root_pos_w.torch[:, 2]
                z_max = torch.maximum(z_max, z)
                z_min = torch.minimum(z_min, z)
                f = contact.data.net_forces_w.torch
                base_hit = torch.linalg.norm(f[:, base_ids], dim=-1).max(dim=1).values > 1.0
                tipped |= robot.data.projected_gravity_b.torch[:, 2] > -0.5
                fell |= tipped | base_hit
                up_touch = base_hit & ~tipped
                touch_steps += up_touch.float()
                touch_run = torch.where(up_touch, touch_run + 1.0, torch.zeros_like(touch_run))
                touch_run_max = torch.maximum(touch_run_max, touch_run)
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
                if dump is not None:
                    rd = robot.data
                    fq = rd.body_quat_w.torch[d_sel][:, foot_b_ids]
                    fp = rd.body_pos_w.torch[d_sel][:, foot_b_ids] + _quat_apply(fq, d_off)
                    a_last = u.action_manager.action[d_sel]
                    dump["pos"].append((rd.root_pos_w.torch[d_sel] - terrain.env_origins[d_sel]).cpu().numpy())
                    dump["g"].append(rd.projected_gravity_b.torch[d_sel].cpu().numpy())
                    dump["v"].append(rd.root_lin_vel_b.torch[d_sel].cpu().numpy())
                    dump["w"].append(rd.root_ang_vel_b.torch[d_sel].cpu().numpy())
                    dump["q"].append((rd.joint_pos.torch[d_sel][:, d_jids] - d_q0).cpu().numpy())
                    dump["qd"].append(rd.joint_vel.torch[d_sel][:, d_jids].cpu().numpy())
                    dump["tgt"].append((0.25 * torch.clamp(a_last, -5.0, 5.0)).cpu().numpy())
                    dump["tau"].append(tau[d_sel][:, d_jids].cpu().numpy() if tau.shape == qd.shape else np.zeros((len(d_sel), 12)))
                    dump["foot"].append((fp - terrain.env_origins[d_sel][:, None]).cpu().numpy())
                    dump["force"].append(f[d_sel][:, foot_c_ids].cpu().numpy())
                    dump["base_hit"].append(base_hit[d_sel].cpu().numpy())
                    dump["leg_hit"].append((torch.linalg.norm(f[d_sel][:, leg_ids], dim=-1).max(dim=1).values > 1.0).cpu().numpy())
                in_hole = robot.data.body_pos_w.torch[:, foot_b_ids, 2] < (ground_z[:, None] - 0.03)
                hole_steps += (in_hole & ~in_hole_prev).float().sum(dim=1) * ok
                hole_time += in_hole.any(dim=1).float() * ok
                in_hole_prev = in_hole
                g_air = torch.where(fc, torch.zeros_like(g_air), g_air + dt)
                g_prev = fc

        ratio = act_dist / cmd_dist.clamp(min=1.0e-6)
        if dump is not None:
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"terrain_dump_{TAG}.npz")
            sub = {}
            for name in TERRAINS:
                c = gen.sub_terrains[name]
                sub[name] = [float(x) for x in (getattr(c, "step_height_range", None) or (0.0, 0.0))] + [
                    float(getattr(c, "step_width", 0.0)), float(getattr(c, "platform_width", 0.0))]
            np.savez_compressed(
                out, dt=dt, direction=DUMP, terrains=np.array(TERRAINS), level=level[d_sel].cpu().numpy(),
                ter_id=ter_id[d_sel].cpu().numpy(), fell=fell[d_sel].cpu().numpy(), ratio=ratio[d_sel].cpu().numpy(),
                tipped=tipped[d_sel].cpu().numpy(), touch_s=(touch_steps[d_sel] * dt).cpu().numpy(),
                touch_run_s=(touch_run_max[d_sel] * dt).cpu().numpy(),
                cmd=cmds[d_sel].cpu().numpy(), geom=np.array([sub[nm] for nm in TERRAINS]),
                **{k: np.stack(v).astype(np.float32) for k, v in dump.items()})
            log(f"dump of the {DUMP} robots ({len(d_sel)} robots, {steps} steps) written to {out}")
        for ti, name in enumerate(TERRAINS):
            sub_cfg = gen.sub_terrains[name]
            up = "down" not in name
            climb = (z_max - z0) if up else (z0 - z_min)
            r = getattr(sub_cfg, "step_height_range", None) or getattr(sub_cfg, "grid_height_range", None)
            r = r or getattr(sub_cfg, "pit_depth_range", None) or getattr(sub_cfg, "box_height_range", None)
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
            # body contact split: tipped = gravity z > -0.5 at any time; touch = body contact before any tip-over;
            # long = unbroken body contact > 1 s (not tipped); fail = tipped or long (StairsT3 rule on the climbing tiles)
            long_touch = (touch_run_max * dt > 1.0) & ~tipped
            touched = (touch_steps > 0) & ~tipped
            log(f"----- {name}: body contact split -----")
            log(f"B {'level':>5} {'size':>13} {'dir':>4} {'n':>3} {'tip%':>5} {'touch%':>6} {'long%':>5} {'fail%':>5} {'touch s':>7}")
            for lv in range(NUM_LEVELS):
                for di, (dname, _) in enumerate(DIRS):
                    sel = (ter_id == ti) & (level == lv) & (dir_id == di)
                    if int(sel.sum()) == 0:
                        continue
                    up_sel = sel & ~tipped
                    t_s = (touch_steps[up_sel].mean().item() * dt) if int(up_sel.sum()) else float("nan")
                    log(f"B {lv:5d} {_size_label(sub_cfg, lv):>13} {dname:>4} {int(sel.sum()):3d} "
                        f"{tipped[sel].float().mean().item() * 100:5.0f} {touched[sel].float().mean().item() * 100:6.0f} "
                        f"{long_touch[sel].float().mean().item() * 100:5.0f} "
                        f"{(tipped | long_touch)[sel].float().mean().item() * 100:5.0f} {t_s:7.2f}")
            for di, (dname, _) in enumerate(DIRS):
                sel = (ter_id == ti) & (dir_id == di)
                log(f"[{name} {dname:4s}] body split: tipped {tipped[sel].float().mean().item() * 100:.0f} %, "
                    f"touched (upright) {touched[sel].float().mean().item() * 100:.0f} %, "
                    f"long touch {long_touch[sel].float().mean().item() * 100:.0f} %, "
                    f"fail {(tipped | long_touch)[sel].float().mean().item() * 100:.0f} %")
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
            if "hole" in name:
                log(f"[{name}] feet in holes (foot centre 3 cm below ground), per level: steps into a hole per metre "
                    "walked / share of time with a foot in a hole")
                for di, (dname, _) in enumerate(DIRS):
                    cells = []
                    for lv in range(NUM_LEVELS):
                        sel = (ter_id == ti) & (level == lv) & (dir_id == di)
                        dist = act_dist[sel].sum().clamp(min=1.0e-6)
                        cells.append(f"{hole_steps[sel].sum().item() / dist.item():.2f}/"
                                     f"{(hole_time[sel].sum() / q_steps[sel].sum().clamp(min=1.0)).item() * 100:.0f}%")
                    sel = (ter_id == ti) & (dir_id == di)
                    log(f"[{name} {dname:4s}] in holes: " + " ".join(cells) + f" | all {hole_steps[sel].sum().item() / act_dist[sel].sum().clamp(min=1.0e-6).item():.2f} per m")
            if predictor is not None:
                sel = ter_id == ti
                log(f"[{name}] scan error RMSE cm (signed mean cm; + = predicted ground lower than true), share of points")
                log(f"{'':>8} {'class':>7} {'all':>20} {'rear':>20} {'body':>20} {'front':>20}")
                for k, kname in enumerate(("used", "fresh")):
                    sq, sg, cnt = e_sq[k][sel].sum(0), e_sign[k][sel].sum(0), e_n[k][sel].sum(0)
                    tot = cnt.sum().clamp(min=1.0)
                    for ci, cname in enumerate(("flat", "lower", "higher")):
                        cells = []
                        for cols in ((0, 1, 2), (0,), (1,), (2,)):
                            ii = [ci * 3 + b for b in cols]
                            c_ = cnt[ii].sum().clamp(min=1.0)
                            cells.append(f"{(sq[ii].sum() / c_).sqrt().item() * 100:5.1f} ({sg[ii].sum().item() / c_.item() * 100:+5.1f}) "
                                         f"{cnt[ii].sum().item() / tot.item() * 100:4.1f}%")
                        log(f"{kname:>8} {cname:>7} " + " ".join(f"{c:>20}" for c in cells))
        log(f"\nlog written to {LOG_PATH}")


if __name__ == "__main__":
    main()
