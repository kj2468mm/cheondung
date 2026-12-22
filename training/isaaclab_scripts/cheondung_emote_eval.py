"""Evaluate a Cheondung emote policy: each emote played once by every robot, tracking error per joint and phase.

Runs N robots on flat ground with the emote task (Isaac-Velocity-Emote-StudentRL-Cheondung, actuator randomization
kept, pushes and the push curriculum off). For each emote (wave, bow, sit) all robots stand 0.5 s, play the emote
once (sit: held for SIT_HOLD s, then released) and stand 2 s afterwards.
Reported per emote (robot means while the emote runs):
  joint RMS error [deg] overall and per joint (roll / hip / knee of FL, FR, RL, RR), per phase tenth, base
  orientation error [deg] (gravity direction vs reference), height error [mm], expected-air feet actually off
  the ground [% of the expected time], unexpected lift-offs per second, falls (projected gravity z > -0.3 or base
  below 0.10 m at any time), joint RMS error while standing after the emote [deg].
  Sit: separate numbers for sitting down, holding and standing up.

Usage (from the IsaacLab folder, while no training is running):
    uv run --extra isaacsim python scripts/cheondung_emote_eval.py --task Isaac-Velocity-Emote-StudentRL-Cheondung
        --num_envs 64 --viz none --checkpoint <model.pt> physics=isaacsim_physx [--tag name] [--sit_hold S] [--only sit]
--sit_hold S: the sit button is held S seconds (default 5; training 3.5-10 s). Long holds show what the joints do
when the robot is left sitting (motor heat: the roll motors of the robot burnt in 2-3 min sits, 2026-12).
--only name: evaluate one emote only.
Output: console table and scripts/emote_eval_<tag>.npz (per emote also q, tgt = processed joint position action,
tau = applied joint torque, q_ref = reference pose; policy joint order).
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


TAG = _pop_arg("--tag", "emote")
LIE = "--lie" in sys.argv  # lie-down policy (sit slot): evaluate the sit slot only, lying height is not a fall
if LIE:
    sys.argv.remove("--lie")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"emote_eval_{TAG}.npz")
R2D = 180.0 / math.pi
NAMES = ("wave", "bow", "sit")
SIT_HOLD = float(_pop_arg("--sit_hold", "5.0"))  # [s] the sit button is held this long from the sit start
ONLY = _pop_arg("--only", "")
PRE, POST = 0.5, 2.0  # standing before / after the emote [s]
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
JN = [f"{leg} {j}" for leg in ("FL", "FR", "RL", "RR") for j in ("roll", "hip", "knee")]
FALL_GZ, FALL_Z = -0.3, 0.10
if LIE:
    FALL_Z = 0.03


def main():
    args_cli = _parse_args(sys.argv[1:])
    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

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
        term = u.command_manager.get_term("emote")
        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        fc_ids, _ = contact.find_bodies(FEET, preserve_order=True)
        act_term = u.action_manager.get_term("joint_pos")
        from isaaclab_tasks.core.velocity.config.cheondung import emote_mdp as em  # noqa: PLC0415

        lengths = {"wave": float(em.WAVE_TL[-1][0]), "bow": float(em.BOW_TL[-1][0]),
                   "sit": SIT_HOLD + float(em.SIT_TIME) + 0.2}
        results, store = {}, {}
        for m, name in enumerate(NAMES):
            if (LIE and name != "sit") or (ONLY and name != ONLY):
                continue
            prob = torch.zeros(3, device=dev)
            prob[m] = 1.0
            term._prob = prob
            term.cfg.idle_range = (PRE, PRE)
            term.cfg.sit_hold_range = (SIT_HOLD, SIT_HOLD)
            with torch.inference_mode():  # the command buffers become inference tensors during env.step
                u.reset()
                obs = env.get_observations()
                policy.reset(torch.ones(n, dtype=torch.bool, device=dev))
            term.cfg.idle_range = (1.0e9, 1.0e9)  # after the emote: stand until the next pass
            steps = int((PRE + lengths[name] + POST) / dt) + 2
            rec = {k: [] for k in ("mode", "t", "phase", "sit", "hold", "dq", "ori", "h", "air_ref", "air", "gz", "z",
                                     "q", "tgt", "tau", "q_ref")}
            fallen = torch.zeros(n, dtype=torch.bool, device=dev)
            for _ in range(steps):
                with torch.inference_mode():
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                jp = robot.data.joint_pos.torch[:, term._jids]
                f = contact.data.net_forces_w.torch[:, fc_ids, :]
                f = f if f.dim() == 3 else f.view(n, -1, 3)
                air = torch.linalg.norm(f, dim=-1) < 1.0
                gz = robot.data.projected_gravity_b.torch[:, 2]
                z = robot.data.root_pos_w.torch[:, 2] - u.scene.env_origins[:, 2]
                fallen |= (gz > FALL_GZ) | (z < FALL_Z)
                rec["mode"].append(term.mode.clone())
                rec["t"].append(term.t.clone())
                rec["phase"].append(term.cmd[:, 3].clone())
                rec["sit"].append(term.sit_phase.clone())
                rec["hold"].append(term.hold.clone())
                rec["dq"].append((jp - term.q_ref).clone())
                rec["ori"].append(term.ori_error().clone())
                rec["h"].append(term.height_error().clone())
                rec["air_ref"].append(term.air.clone())
                rec["air"].append(air.clone())
                rec["gz"].append(gz.clone())
                rec["z"].append(z.clone())
                rec["q"].append(jp.clone())
                rec["tgt"].append(act_term.processed_actions[:, : jp.shape[1]].clone())
                rec["tau"].append(robot.data.applied_torque.torch[:, term._jids].clone())
                rec["q_ref"].append(term.q_ref.clone())
            R = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}  # [T, N, ...]
            store[name] = R
            active = R["mode"] == m  # [T, N]
            started = active.any(axis=0)
            # standing after the emote: idle steps after the last active step
            last = np.where(active.any(axis=0), active.shape[0] - 1 - np.argmax(active[::-1], axis=0), -1)
            after = np.zeros_like(active)
            for i in range(n):
                if last[i] >= 0:
                    after[last[i] + 1 :, i] = True

            def rms(mask, dq=R["dq"]):
                return float(np.sqrt(np.mean(dq[mask] ** 2)) * R2D) if mask.any() else float("nan")

            res = {"started": float(started.mean()), "fall": float(fallen.float().mean().item())}
            res["q_rms"] = rms(active)
            res["q_joint"] = [float(np.sqrt(np.mean(R["dq"][active][:, j] ** 2)) * R2D) if active.any() else float("nan")
                              for j in range(12)]
            ph = R["phase"]
            res["q_phase"] = [rms(active & (ph >= b / 10) & (ph < (b + 1) / 10 + (b == 9))) for b in range(10)]
            res["ori"] = float(np.mean(R["ori"][active]) * R2D) if active.any() else float("nan")
            res["ori_max"] = float(np.max(R["ori"][active]) * R2D) if active.any() else float("nan")
            res["h_mm"] = float(np.mean(np.abs(R["h"][active])) * 1000.0) if active.any() else float("nan")
            exp_air = R["air_ref"] & active[..., None]
            res["air_ok"] = float(np.mean(R["air"][exp_air]) * 100.0) if exp_air.any() else float("nan")
            # unexpected lift-offs: contact -> air transitions of feet that should be down
            lift = R["air"][1:] & ~R["air"][:-1] & ~R["air_ref"][1:] & active[1:, :, None]
            res["lift_s"] = float(lift.sum() / max(active.sum() * dt, 1e-6) )
            res["stand_after"] = rms(after)
            if name == "sit":
                down = active & (R["hold"] > 0) & (R["sit"] < 1.0)
                held = active & (R["sit"] >= 1.0)
                up = active & (R["hold"] <= 0)
                res["sit_down"], res["sit_hold"], res["sit_up"] = rms(down), rms(held), rms(up)
                res["sit_hold_ori"] = float(np.mean(R["ori"][held]) * R2D) if held.any() else float("nan")
                res["sit_hold_h"] = float(np.mean(np.abs(R["h"][held])) * 1000.0) if held.any() else float("nan")
            results[name] = res

        print("\n================ emote eval ================")
        print(f"checkpoint {resume_path}, {n} robots")
        for name, r in results.items():
            print(f"\n[{name}] started {r['started'] * 100:.0f} %  falls {r['fall'] * 100:.1f} %")
            print(f"  joint RMS {r['q_rms']:.1f} deg | ori {r['ori']:.1f} deg (max {r['ori_max']:.1f}) | "
                  f"height {r['h_mm']:.1f} mm | expected-air feet up {r['air_ok']:.0f} % | "
                  f"unexpected lifts {r['lift_s']:.2f} /s | stand after {r['stand_after']:.1f} deg")
            print("  per joint [deg]: " + "  ".join(f"{jn} {v:.1f}" for jn, v in zip(JN, r["q_joint"])))
            print("  per phase tenth [deg]: " + " ".join(f"{v:.1f}" for v in r["q_phase"]))
            if name == "sit":
                print(f"  sit down {r['sit_down']:.1f} / hold {r['sit_hold']:.1f} / stand up {r['sit_up']:.1f} deg | "
                      f"hold ori {r['sit_hold_ori']:.1f} deg, hold height {r['sit_hold_h']:.1f} mm")
        print("[summary] " + " | ".join(
            f"{nm} q {r['q_rms']:.1f} ori {r['ori']:.1f} h {r['h_mm']:.0f} air {r['air_ok']:.0f} fall {r['fall'] * 100:.0f}"
            for nm, r in results.items()))
        np.savez_compressed(OUT, **{f"{nm}_{k}": v for nm, R in store.items() for k, v in R.items()})
        print(f"[INFO] saved {OUT}")


if __name__ == "__main__":
    main()
