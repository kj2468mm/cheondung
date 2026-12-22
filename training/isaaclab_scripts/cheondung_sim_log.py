"""Record Cheondung policy rollouts on flat ground with the real-robot command profile, for sim-to-real comparison.

Runs N robots on flat tiles through a fixed command schedule (same slew limits as the Pi, rl_ctrl.py) and saves
per step and robot the same signals as the Pi log (rl_log_*.npz) plus simulator-only ones:
    t [T], cmd [T,N,3], q, qd, tgt, a [T,N,12] (policy joint order FL, FR, RL, RR x roll, hip, knee),
    w, g [T,N,3] (base angular velocity, projected gravity), v [T,N,3] (base linear velocity, body frame),
    contact [T,N,4] (foot contact, FL FR RL RR), foot_z [T,N,4] (foot sphere center height above ground [m]),
    tau [T,N,12] (applied joint torque, if available),
    q_enc [T,N,12] (joint angles as the robot's motor-side encoders would report them: CheondungMotor
    observed_joint_pos, backlash gap + homing offset; equals q when the actuator model has neither)
tgt = 0.25 * clip(a, +-5) exactly as on the Pi (before the actuator target clamp).

Usage (from the IsaacLab folder, while no training is running):
    uv run --extra isaacsim python scripts/cheondung_sim_log.py --task Isaac-Velocity-Rough-StudentS2R3-Cheondung
        --num_envs 32 --viz none --checkpoint <model.pt> physics=isaacsim_physx [--tag name] [--nominal]
        [--profile robot|v1|speeds|stand] [--shake roll,yaw,steps] [--obs_noise scale]
        [--roll_stiction F,c] [--ground_soft k,d] [--hk_stiction scale]
        [--cmd_log robot_cmd.npz]  (replays the 'cmd' series of a robot run instead of the schedule)
--shake r,y,k: every k policy steps the base angular velocity gets a random kick, uniform +-r rad/s in roll and
+-y rad/s in yaw (test of how the policy lands when the body shakes as on the robot: body rate rms there is
about 2x the sim's in roll and 3x in yaw).
--nominal: drive gain scale fixed at 1 and no joint friction (otherwise the task's randomization is kept).
--roll_stiction F,c: roll gear friction fixed at stiction F [N*m] and load coefficient c (model M5: 0.15,0.45).
--ground_soft k,d: compliant contact on the ground material (the robot's feet are TPU 85A; the sim contact is rigid).
--hk_stiction s: hip / knee stiction ranges times s.
--obs_noise s: the observation noise of every group times s (0 = off; default 1 = the training noise, which is
far above the robot's sensor noise: joint speed +-1.5 rad/s against about 0.05 rad/s rms read on the standing robot).
Output: scripts/sim_log_<tag>.npz
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402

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


def _pop_arg(name: str, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        if default is False:
            del sys.argv[i]
            return True
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TAG = _pop_arg("--tag", "s2r3")
NOMINAL = _pop_arg("--nominal", False)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"sim_log_{TAG}.npz")

PROFILE = _pop_arg("--profile", "robot")
SHAKE = [float(x) for x in _pop_arg("--shake", "0,0,5").split(",")]
OBS_NOISE = float(_pop_arg("--obs_noise", "1"))  # scale of the observation noise of every group (0 = off)
ROLL_STICTION = _pop_arg("--roll_stiction", "")  # "F_s,c": roll stiction [N*m] and load coefficient, fixed
GROUND_SOFT = _pop_arg("--ground_soft", "")  # "k,d": compliant ground contact, stiffness [N/m] and damping [N*s/m]
HK_STICTION = float(_pop_arg("--hk_stiction", "1"))  # scale of the hip / knee stiction ranges
# --cmd_log <npz>: replay the policy commands of a robot run step by step (key "cmd" [T, 3], already scaled and
# slewed by the Pi), instead of a schedule; every robot gets the same series
CMD_LOG = _pop_arg("--cmd_log", "")
# --tile <name>: terrain tile the robots stand on (default flat; with --cmd_log every tile becomes this one), e.g. rough =
# random bumps, 1 cm high at level 0 (bracket for coarse ground such as asphalt)
TILE = _pop_arg("--tile", "flat")
# (duration [s], vx, vy, wz)
# "robot": the Pi command values of the S2R5 robot tests (2026-11-24 logs): walk 0.46, boost 1.0, side 0.4, turn 1.6
# "v1": the earlier profile (walk 0.35, boost 0.8), kept to reproduce older sim logs
SCHEDULES = {
    "robot": [(2.0, 0, 0, 0), (6.0, 0.46, 0, 0), (2.0, 0, 0, 0), (6.0, -0.46, 0, 0), (2.0, 0, 0, 0),
              (4.0, 1.0, 0, 0), (2.0, 0, 0, 0), (4.0, -1.0, 0, 0), (2.0, 0, 0, 0), (4.0, 0, 0.4, 0), (2.0, 0, 0, 0),
              (4.0, 0, 0, 1.6), (8.0, 0, 0, 0)],  # long last stop (2026-12-10): standing still is measured 3-8 s after walking
    "v1": [(2.0, 0, 0, 0), (6.0, 0.35, 0, 0), (2.0, 0, 0, 0), (6.0, -0.35, 0, 0), (2.0, 0, 0, 0),
           (4.0, 0.8, 0, 0), (2.0, 0, 0, 0), (4.0, 0, 0.4, 0), (2.0, 0, 0, 0), (4.0, 0, 0, 1.6), (2.0, 0, 0, 0)],
    # "speeds": forward speed sweep (KJ 2026-12-10: is 0.8 tracked, does a command above the trained 1.0 give more)
    "speeds": [seg for vx in (0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4) for seg in ((2.0, 0, 0, 0), (5.0, vx, 0, 0), (2.0, 0, 0, 0), (5.0, -vx, 0, 0))]  # walk back to stay on the same tile
              + [(2.0, 0, 0, 0)],
    # "stand": walk, then stand for a minute (2026-12-14: how hard do the roll motors hold while standing still)
    "stand": [(2.0, 0, 0, 0), (4.0, 0.46, 0, 0), (60.0, 0, 0, 0)],
}
SCHEDULE = SCHEDULES[PROFILE]
CMD_ACC = (1.0, 1.0, 2.0)  # Pi command slew while speeding up
CMD_DEC = (3.0, 3.0, 4.0)  # Pi command slew while slowing down
JOINTS = [f"{g}_{j}_joint" for g in ("FL", "FR", "RL", "RR") for j in ("roll", "hip", "knee")]
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
FOOT_SPHERE = (0.0265, 0.0, -0.0974)  # contact sphere center in the foot link frame [m]
FOOT_R = 0.0127


def _quat_apply(q, v):
    """Rotate v by unit quaternion q (x, y, z, w) -- the Isaac Lab 3.0 order --, both [..., 4] / [..., 3]."""
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _terrain_names(gen_cfg):
    names = list(gen_cfg.sub_terrains.keys())
    props = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=float)
    cum = np.cumsum(props / props.sum())
    return [names[int(np.min(np.where(j / gen_cfg.num_cols + 0.001 < cum)[0]))] for j in range(gen_cfg.num_cols)]


def main():
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    gen = env_cfg.scene.terrain.terrain_generator
    if CMD_LOG and TILE in gen.sub_terrains:
        # a replayed robot run may walk several metres: every tile the same kind, so no robot reaches another terrain
        for nm, c in gen.sub_terrains.items():
            c.proportion = 1.0 if nm == TILE else 0.0
    col_names = _terrain_names(gen)
    if TILE not in col_names:
        print(f"[ERROR] no '{TILE}' terrain column, available: {sorted(set(col_names))}")
        return
    env_cfg.curriculum.terrain_levels = None
    if getattr(env_cfg.curriculum, "push_force", None) is not None:
        env_cfg.curriculum.push_force = None
    for name in ("impulse_push", "impulse_push_reset", "push_robot"):
        if getattr(env_cfg.events, name, None) is not None:
            setattr(env_cfg.events, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.terminations.base_contact = None
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    cmd_cfg.heading_command = False
    cmd_cfg.rel_standing_envs = 0.0
    if hasattr(cmd_cfg, "rel_turn_envs"):
        cmd_cfg.rel_turn_envs = 0.0
    if OBS_NOISE != 1.0:
        # the training noise (gyro +-0.2 rad/s, joint speed +-1.5 rad/s, ...) is far above the robot's sensor noise
        for gname, grp in vars(env_cfg.observations).items():
            if grp is None or not hasattr(grp, "enable_corruption"):
                continue
            if OBS_NOISE <= 0.0:
                grp.enable_corruption = False
                continue
            for tname, term in vars(grp).items():
                nz = getattr(term, "noise", None)
                if nz is not None and hasattr(nz, "n_min"):
                    setattr(grp, tname, replace(term, noise=replace(nz, n_min=nz.n_min * OBS_NOISE, n_max=nz.n_max * OBS_NOISE)))
        print(f"[sim_log] observation noise scale {OBS_NOISE}")
    if ROLL_STICTION:
        fs, c = (float(x) for x in ROLL_STICTION.split(","))
        acts = dict(env_cfg.scene.robot.actuators)
        acts["roll"] = replace(acts["roll"], stiction_range=(fs, fs), stiction_load_range=(c, c))
        env_cfg.scene.robot = replace(env_cfg.scene.robot, actuators=acts)
        print(f"[sim_log] roll stiction {fs} N*m, load coefficient {c}")
    if GROUND_SOFT:
        k, d = (float(x) for x in GROUND_SOFT.split(","))
        env_cfg.scene.terrain.physics_material = replace(
            env_cfg.scene.terrain.physics_material, compliant_contact_stiffness=k, compliant_contact_damping=d)
        print(f"[sim_log] compliant ground contact: stiffness {k} N/m, damping {d} N*s/m")
    if HK_STICTION != 1.0:
        acts = dict(env_cfg.scene.robot.actuators)
        sr = acts["hip_knee"].stiction_range
        sr = ({k: (v[0] * HK_STICTION, v[1] * HK_STICTION) for k, v in sr.items()} if isinstance(sr, dict)
              else (sr[0] * HK_STICTION, sr[1] * HK_STICTION))
        acts["hip_knee"] = replace(acts["hip_knee"], stiction_range=sr)
        env_cfg.scene.robot = replace(env_cfg.scene.robot, actuators=acts)
        print(f"[sim_log] hip / knee stiction x{HK_STICTION}: {sr}")
    if NOMINAL:
        acts = {}
        for name, act in env_cfg.scene.robot.actuators.items():
            ch = {}
            if hasattr(act, "gain_scale_range"):
                ch["gain_scale_range"] = (1.0, 1.0)
            if hasattr(act, "friction_range"):
                ch["friction_range"] = (0.0, 0.0)
            acts[name] = replace(act, **ch) if ch else act
        env_cfg.scene.robot = replace(env_cfg.scene.robot, actuators=acts)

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
        print(f"[INFO] checkpoint {resume_path}, nominal drives {NOMINAL}")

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
        terrain = u.scene.terrain
        flat_cols = torch.tensor([c for c, nm in enumerate(col_names) if nm == TILE], device=dev)
        col = flat_cols[torch.randint(len(flat_cols), (n,), device=dev)]
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[0, col]

        u.reset()
        obs = env.get_observations()
        term = u.command_manager.get_term("base_velocity")
        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        jids, _ = robot.find_joints(JOINTS, preserve_order=True)
        fb_ids, _ = robot.find_bodies(FEET, preserve_order=True)
        fc_ids, _ = contact.find_bodies(FEET, preserve_order=True)
        q0 = robot.data.default_joint_pos.torch[:, jids].clone()
        off = torch.tensor(FOOT_SPHERE, device=dev).expand(n, 4, 3)
        names = list(robot.joint_names)
        enc_maps = [(act.observed_joint_pos, torch.tensor([names.index(nm) for nm in act._joint_names], device=dev))
                    for act in robot.actuators.values() if hasattr(act, "observed_joint_pos")]

        vel_maps = [(act.observed_joint_vel, torch.tensor([names.index(nm) for nm in act._joint_names], device=dev))
                    for act in robot.actuators.values() if hasattr(act, "observed_joint_vel")]

        def encoder_qd():
            # joint velocity as the motor-side encoders report it (equals the link velocity without encoder_vel)
            qd = robot.data.joint_vel.torch.clone()
            for fn, ids in vel_maps:
                qd[:, ids] = fn(qd[:, ids])
            return qd[:, jids]

        def encoder_q():
            q = robot.data.joint_pos.torch.clone()
            for fn, ids in enc_maps:
                q[:, ids] = fn(q[:, ids])
            return q[:, jids] - q0

        def drive_torque():
            # motor drive torque per motor output (CheondungMotor.drive_effort: hip motor, knee motor, roll), the
            # quantity the robot's drive currents measure (before gear friction)
            out = torch.zeros(n, len(names_all), device=dev)
            for act in robot.actuators.values():
                de = getattr(act, "drive_effort", None)
                if de is not None:
                    out[:, [names_all.index(nm) for nm in act._joint_names]] = de
            return out

        def applied_torque():
            act = getattr(robot, "actuators", None)
            eff = getattr(act, "applied_effort", None) if act is not None else None
            if eff is None:
                eff = robot.data.applied_torque
            return eff.torch if hasattr(eff, "torch") else eff

        dt = u.step_dt
        targets = []
        for dur, vx, vy, wz in SCHEDULE:
            targets += [(vx, vy, wz)] * int(round(dur / dt))
        replay = None
        if CMD_LOG:
            replay = torch.tensor(np.load(CMD_LOG)["cmd"][:, :3], device=dev, dtype=torch.float32)
            targets = [(0.0, 0.0, 0.0)] * len(replay)
        names_all = list(robot.joint_names)
        rec = {k: [] for k in ("cmd", "q", "q_enc", "qd", "qd_enc", "tgt", "a", "w", "g", "v", "contact", "foot_z", "tau",
                               "tau_m")}
        cmd = torch.zeros(3, device=dev)
        acc = torch.tensor(CMD_ACC, device=dev) * dt
        dec = torch.tensor(CMD_DEC, device=dev) * dt
        print(f"[INFO] {n} robots, {len(targets) * dt:.0f} s, saving to {OUT}")
        with torch.inference_mode():
            for i_step, tgt_cmd in enumerate(targets):
                if replay is not None:
                    cmd = replay[i_step]
                else:
                    raw = torch.tensor(tgt_cmd, device=dev, dtype=torch.float32)
                    slowing = (raw.abs() < cmd.abs()) | (raw * cmd < 0.0)
                    step = torch.where(slowing, dec, acc)
                    cmd = cmd + torch.clamp(raw - cmd, -step, step)
                term.vel_command_b[:] = cmd
                a = policy(obs)
                if SHAKE[0] > 0.0 or SHAKE[1] > 0.0:
                    if len(rec["q"]) % int(SHAKE[2]) == 0:
                        from isaaclab.envs.mdp.events import push_by_setting_velocity

                        push_by_setting_velocity(u, torch.arange(n, device=dev),
                                                 {"roll": (-SHAKE[0], SHAKE[0]), "yaw": (-SHAKE[1], SHAKE[1])})
                obs, _, dones, _ = env.step(a)
                policy.reset(dones)
                d = robot.data
                fq = d.body_quat_w.torch[:, fb_ids]
                fz = d.body_pos_w.torch[:, fb_ids, 2] + _quat_apply(fq, off)[..., 2] - FOOT_R
                fz = fz - terrain.env_origins[:, 2:3]
                f = contact.data.net_forces_w.torch[:, fc_ids]
                tau = applied_torque()
                rec["cmd"].append(cmd.expand(n, 3).clone())
                rec["q"].append(d.joint_pos.torch[:, jids] - q0)
                rec["q_enc"].append(encoder_q())
                rec["qd"].append(d.joint_vel.torch[:, jids])
                rec["qd_enc"].append(encoder_qd())
                rec["a"].append(a.clone())
                rec["tgt"].append(0.25 * torch.clamp(a, -5.0, 5.0))
                rec["w"].append(d.root_ang_vel_b.torch.clone())
                rec["g"].append(d.projected_gravity_b.torch.clone())
                rec["v"].append(d.root_lin_vel_b.torch.clone())
                rec["contact"].append(torch.linalg.norm(f, dim=-1) > 1.0)
                rec["foot_z"].append(fz)
                rec["tau"].append(tau[:, jids] if tau.shape[-1] == d.joint_pos.torch.shape[-1] else torch.zeros(n, 12, device=dev))
                rec["tau_m"].append(drive_torque()[:, jids])
        out = {k: torch.stack(v).float().cpu().numpy() for k, v in rec.items()}
        out["contact"] = out["contact"].astype(np.uint8)
        out["t"] = (np.arange(len(targets)) * dt).astype(np.float32)
        np.savez_compressed(OUT, **out)
        print(f"[INFO] saved {OUT}")


if __name__ == "__main__":
    main()
