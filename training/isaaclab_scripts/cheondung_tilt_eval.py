"""Evaluate a Cheondung tilt (body pose) policy: fixed command steps and pushes, tracking / stepping / recovery.

Runs N robots on flat ground with the tilt task (Isaac-Velocity-Tilt-StudentRL-Cheondung, actuator randomization
kept, random pushes and command resampling off) through a fixed schedule. The command moves toward each target at
the controller slew rates (TiltCommand), exactly as on the robot.
  part 1, steps : each axis to +max, 0, -max, 0 (roll 20 deg, pitch 14 deg, yaw 21 deg, height 30 mm),
                  then roll + pitch together; 3 s per hold
  part 2, pushes: force pulses on the base (40 N for 0.3 s = the training maximum) from 4 directions with the
                  command at zero, then the same with roll 15 deg held; 4 s after each push
Per segment (robot mean over the last 1.5 s of a hold, or the 4 s after a push):
  tilt error [deg] (body gravity direction vs the commanded roll / pitch), yaw error [deg] against the heading at
  the start and against the feet (heading of the line rear-feet-midpoint -> front-feet-midpoint), height error [mm],
  settling time [s] (from the step until |error| stays below 2 deg / 5 mm), feet off the ground [% of time],
  IK joint error ik / ikPk [deg] (TY2, 2026-12-01): mean |joint angle - old IK tilt joint angle| over the 12 joints
  (tilt_ik.py with the same pose_follow filter as the IK code, computed here for any tilt policy), mean over the
  last 1.5 s and the peak in the segment (large peak = turning too fast / too far or lagging),
  foot lift-offs per second, return-to-stance time [s] after a push (all feet down for 0.5 s and the footprint in
  the base yaw frame within 2 cm of the start footprint), falls (projected gravity z > -0.5 or base below 0.12 m).

Usage (from the IsaacLab folder, while no training is running):
    uv run --extra isaacsim python scripts/cheondung_tilt_eval.py --task Isaac-Velocity-Tilt-StudentRL-Cheondung
        --num_envs 64 --viz none --checkpoint <model.pt> physics=isaacsim_physx [--tag name]
Output: console table and scripts/tilt_eval_<tag>.npz (per step: t, cmd [T,4], err_tilt, err_yaw, err_yaw_feet,
err_h [T,N], contact [T,N,4], fallen [N]).
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.core.velocity.config.cheondung import tilt_ik  # noqa: E402
from isaaclab_tasks.core.velocity.config.cheondung.cheondung_cfg import ACTUATED_JOINTS  # noqa: E402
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
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TAG = _pop_arg("--tag", "tilt")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tilt_eval_{TAG}.npz")
D2R = math.pi / 180.0
R_MAX, P_MAX, Y_MAX, H_MAX = 20.0 * D2R, 14.0 * D2R, 21.0 * D2R, 0.030  # controller ranges
HOLD, SETTLE, PUSH_WAIT = 3.0, 2.0, 4.0
PUSH_F, PUSH_T = 40.0, 0.3
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
FALL_GZ, FALL_Z = -0.5, 0.12


def _schedule():
    """List of (name, kind, target [roll, pitch, yaw, height], duration, push direction deg or None)."""
    seg = [("start", "hold", (0, 0, 0, 0), SETTLE, None)]
    for k, (nm, mx) in enumerate((("roll", R_MAX), ("pitch", P_MAX), ("yaw", Y_MAX), ("height", H_MAX))):
        for sgn, lab in ((1, "+"), (0, "0"), (-1, "-"), (0, "0")):
            t = [0.0, 0.0, 0.0, 0.0]
            t[k] = sgn * mx
            seg.append((f"{nm} {lab}", "hold", tuple(t), HOLD, None))
    seg.append(("roll+pitch", "hold", (R_MAX, P_MAX, 0, 0), HOLD, None))
    seg.append(("back 0", "hold", (0, 0, 0, 0), HOLD, None))
    for base, cmd in (("push", (0, 0, 0, 0)), ("push@roll15", (15 * D2R, 0, 0, 0))):
        if base != "push":
            seg.append(("roll 15", "hold", cmd, HOLD, None))
        for d in (0, 90, 180, 270):
            seg.append((f"{base} {d}", "push", cmd, PUSH_WAIT, d))
    seg.append(("end 0", "hold", (0, 0, 0, 0), HOLD, None))
    return seg


def main():
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    # no random pushes / command changes / resets
    if getattr(env_cfg.curriculum, "push_force", None) is not None:
        env_cfg.curriculum.push_force = None
    for name in ("impulse_push", "impulse_push_reset", "push_robot"):
        if getattr(env_cfg.events, name, None) is not None:
            setattr(env_cfg.events, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env_cfg.terminations.base_contact = None
    env_cfg.episode_length_s = 1.0e4
    env_cfg.commands.tilt.resampling_time_range = (1.0e9, 1.0e9)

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
        print(f"[INFO] checkpoint {resume_path}")

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        dev, n, dt = u.device, u.num_envs, u.step_dt
        u.reset()
        obs = env.get_observations()
        term = u.command_manager.get_term("tilt")
        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        fb_ids, _ = robot.find_bodies(FEET, preserve_order=True)
        fc_ids, _ = contact.find_bodies(FEET, preserve_order=True)
        base_id = robot.find_bodies("base")[0][0]
        all_ids = torch.arange(n, device=dev)
        jids, _ = robot.find_joints(list(ACTUATED_JOINTS), preserve_order=True)
        q_def = robot.data.default_joint_pos.torch[:, jids].clone()
        ik_feet0 = tilt_ik.tilt_targets(torch.zeros(1, 4, device=dev))
        ik_q0 = tilt_ik.ik_q(ik_feet0)
        ik_feet = ik_feet0.repeat(n, 1, 1)

        def write_push(force_b):
            f = force_b.unsqueeze(1)
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=f, torques=torch.zeros_like(f), positions=torch.zeros_like(f), body_ids=[base_id],
                env_ids=all_ids, is_global=False)

        def yaw_of(q):
            x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        def wrap(a):
            return torch.atan2(torch.sin(a), torch.cos(a))

        def feet_rel():
            """Feet xy in the base yaw frame [N,4,2] and the heading of the feet [N]."""
            d = robot.data
            fp = d.body_pos_w.torch[:, fb_ids, :2] - d.root_pos_w.torch[:, None, :2]
            yaw = yaw_of(d.root_quat_w.torch)
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            rel = torch.stack((c * fp[..., 0] + s * fp[..., 1], -s * fp[..., 0] + c * fp[..., 1]), dim=-1)
            pw = d.body_pos_w.torch[:, fb_ids, :2]
            fwd = 0.5 * (pw[:, 0] + pw[:, 1]) - 0.5 * (pw[:, 2] + pw[:, 3])
            return rel, torch.atan2(fwd[:, 1], fwd[:, 0])

        sched = _schedule()
        rec = {k: [] for k in ("cmd", "err_tilt", "err_yaw", "err_yaw_feet", "err_h", "contact")}
        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        results = []
        stance0 = None
        feet_yaw0 = None
        step_i = 0
        with torch.inference_mode():
            for name, kind, tgt, dur, push_dir in sched:
                term.target[:] = torch.tensor(tgt, device=dev, dtype=torch.float32)
                steps = int(round(dur / dt))
                seg = {k: [] for k in ("tilt", "yaw", "yawf", "h", "air", "lift", "stance_ok", "ik")}
                prev_c = None
                for k in range(steps):
                    if kind == "push":
                        if k == 0:
                            a = push_dir * D2R
                            write_push(torch.tensor([PUSH_F * math.cos(a), PUSH_F * math.sin(a), 0.0], device=dev)
                                       .expand(n, 3).contiguous())
                        elif k == int(round(PUSH_T / dt)):
                            write_push(torch.zeros(n, 3, device=dev))
                    act = policy(obs)
                    obs, _, dones, _ = env.step(act)
                    policy.reset(dones)
                    d = robot.data
                    g = d.projected_gravity_b.torch
                    z = d.root_pos_w.torch[:, 2] - u.scene.env_origins[:, 2]
                    fallen |= (g[:, 2] > FALL_GZ) | (z < FALL_Z)
                    c = torch.linalg.norm(contact.data.net_forces_w.torch[:, fc_ids], dim=-1) > 1.0
                    rel, fyaw = feet_rel()
                    if stance0 is None and name == "start" and k == steps - 1:
                        stance0, feet_yaw0 = rel.clone(), fyaw.clone()
                    e_t = term.tilt_error() / D2R
                    e_y = term.yaw_error().abs() / D2R
                    e_yf = wrap(yaw_of(d.root_quat_w.torch) - fyaw - term.cmd[:, 2]).abs() / D2R
                    e_h = term.height_error().abs() * 1000.0
                    ik_feet = tilt_ik.follow(ik_feet, tilt_ik.tilt_targets(term.cmd), dt)
                    q_ref = q_def + tilt_ik.ik_q(ik_feet) - ik_q0
                    e_ik = (d.joint_pos.torch[:, jids] - q_ref).abs().mean(dim=1) / D2R
                    seg["ik"].append(e_ik)
                    seg["tilt"].append(e_t)
                    seg["yaw"].append(e_y)
                    seg["yawf"].append(e_yf)
                    seg["h"].append(e_h)
                    seg["air"].append((~c).any(dim=1).float())
                    seg["lift"].append(((prev_c & ~c).sum(dim=1) if prev_c is not None else torch.zeros(n, device=dev)).float())
                    ok = c.all(dim=1)
                    if stance0 is not None:
                        ok = ok & ((rel - stance0).norm(dim=-1).max(dim=1).values < 0.02)
                    seg["stance_ok"].append(ok)
                    prev_c = c
                    rec["cmd"].append(term.cmd[0].clone())
                    for key, val in (("err_tilt", e_t), ("err_yaw", e_y), ("err_yaw_feet", e_yf), ("err_h", e_h)):
                        rec[key].append(val.clone())
                    rec["contact"].append(c.clone())
                    step_i += 1
                S = {k: torch.stack(v) for k, v in seg.items()}  # [steps, N]
                alive = ~fallen
                last = slice(-int(1.5 / dt), None)

                def settle(err, tol):
                    bad = err > tol
                    idx = torch.arange(bad.shape[0], device=dev)[:, None].expand_as(bad)
                    last_bad = torch.where(bad, idx, torch.full_like(idx, -1)).max(dim=0).values
                    return ((last_bad + 1).float() * dt)

                def stance_time(okm):
                    # first time the stance is held for 0.5 s
                    w = int(round(0.5 / dt))
                    run = torch.zeros(n, device=dev)
                    t_ok = torch.full((n,), float("nan"), device=dev)
                    for i in range(okm.shape[0]):
                        run = torch.where(okm[i], run + 1, torch.zeros_like(run))
                        hit = (run >= w) & torch.isnan(t_ok)
                        t_ok = torch.where(hit, torch.full_like(t_ok, (i + 1 - w) * dt), t_ok)
                    return t_ok

                m = lambda x: float(x[alive].mean()) if alive.any() else float("nan")  # noqa: E731
                if kind == "hold":
                    row = dict(seg=name, tilt=m(S["tilt"][last].mean(0)), yaw=m(S["yaw"][last].mean(0)),
                               yawf=m(S["yawf"][last].mean(0)), h=m(S["h"][last].mean(0)),
                               settle=m(torch.maximum(settle(S["tilt"], 2.0), torch.maximum(settle(S["yaw"], 2.0) if "yaw" in name else torch.zeros(n, device=dev), settle(S["h"], 5.0) if "height" in name else torch.zeros(n, device=dev)))),
                               air=m(S["air"].mean(0)) * 100.0, lift=m(S["lift"].sum(0)) / dur, ret=float("nan"))
                else:
                    ts = stance_time(S["stance_ok"])
                    row = dict(seg=name, tilt=m(S["tilt"].max(0).values), yaw=m(S["yaw"][last].mean(0)),
                               yawf=m(S["yawf"][last].mean(0)), h=m(S["h"].max(0).values), settle=float("nan"),
                               air=m(S["air"].mean(0)) * 100.0, lift=m(S["lift"].sum(0)) / dur,
                               ret=float(torch.nanmean(ts[alive])) if alive.any() else float("nan"),
                               no_ret=float(torch.isnan(ts[alive]).float().mean() * 100.0) if alive.any() else float("nan"))
                row["ik"] = m(S["ik"][last].mean(0))
                row["ikpk"] = m(S["ik"].max(0).values)
                row["fallen"] = float(fallen.float().mean() * 100.0)
                results.append(row)

        print(f"\n[tilt eval] {TAG}: {n} robots, {step_i * dt:.0f} s")
        print("segment          tilt[deg] yaw[deg] yawFeet[deg] h[mm] settle[s] air[%] lifts/s return[s] fallen[%]  ik ikPk[deg]")
        print("                 (hold: mean of last 1.5 s; push: max tilt / max h, return = stance back)")
        for r in results:
            ret = f"{r['ret']:6.2f}" if not math.isnan(r["ret"]) else "     -"
            if "no_ret" in r and r["no_ret"] > 0:
                ret += f" ({r['no_ret']:.0f}% no)"
            st = f"{r['settle']:6.2f}" if not math.isnan(r["settle"]) else "     -"
            print(f"{r['seg']:16s} {r['tilt']:8.2f} {r['yaw']:8.2f} {r['yawf']:11.2f} {r['h']:6.1f} {st:>9s} "
                  f"{r['air']:6.1f} {r['lift']:7.2f} {ret:>9s} {r['fallen']:8.1f} {r['ik']:5.2f} {r['ikpk']:5.2f}")
        holds = [r for r in results if not r["seg"].startswith("push") and r["seg"] not in ("start",)]
        pushes = [r for r in results if r["seg"].startswith("push")]
        print(f"[summary] hold tilt err {np.mean([r['tilt'] for r in holds]):.2f} deg, yaw err {np.mean([r['yaw'] for r in holds]):.2f} deg "
              f"(feet frame {np.mean([r['yawf'] for r in holds]):.2f}), height err {np.mean([r['h'] for r in holds]):.1f} mm, "
              f"feet off ground {np.mean([r['air'] for r in holds]):.1f} %, IK joint err {np.mean([r['ik'] for r in holds]):.2f} deg "
              f"(peak {np.mean([r['ikpk'] for r in holds]):.2f})")
        print(f"[summary] push: max tilt {np.mean([r['tilt'] for r in pushes]):.1f} deg, lifts/s {np.mean([r['lift'] for r in pushes]):.2f}, "
              f"return {np.nanmean([r['ret'] for r in pushes]):.2f} s, fallen at end {results[-1]['fallen']:.1f} %")
        out = {k: torch.stack(v).float().cpu().numpy() for k, v in rec.items()}
        out["contact"] = out["contact"].astype(np.uint8)
        out["t"] = (np.arange(step_i) * dt).astype(np.float32)
        out["fallen"] = fallen.cpu().numpy()
        np.savez_compressed(OUT, **out)
        print(f"[INFO] saved {OUT}")


if __name__ == "__main__":
    main()
