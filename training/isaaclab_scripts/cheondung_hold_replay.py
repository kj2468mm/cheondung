"""Reproduce the robot's static pull test (Pi RUN_MODE 'hold', hold B) in Isaac Lab.

The base is fixed in the air (upright, or with the gravity direction of a hold log via --log), the actuators hold the
default pose (action 0) and a horizontal force is applied at one foot (contact sphere centre), stepped like on the
robot: 0 N (settle) -> F1 -> F2 -> 0 N (release). One env per parameter set x leg x direction:
    directions: fwd (+x body), back (-x), out (away from the body, +y left legs / -y right legs), in
The joint deflection is read as the motor-side encoders would report it (CheondungMotor.observed_joint_pos, so the
backlash gap is not seen, like on the robot) and as the link angle.

Usage (from the IsaacLab folder, while no training is running):
    uv run --extra isaacsim python scripts/cheondung_hold_replay.py --task Isaac-Velocity-Rough-S2R8Id-Cheondung
        --viz none physics=isaacsim_physx [--sets scripts/hold_sets.json] [--forces 9.81,19.62] [--log rl_hold_*.npz]
        [--legs FL,RL] [--tag name]
--sets: list of {"name": str, "gain": [r, h, k]} (Kp and Kd scale on top of the task's actuators; optional
    "stiction_scale" / "viscous_scale" [r, h, k] multiply the task values, "lcoef" [r, h, k] sets the
    load-proportional stiction coefficient); default one set "task" (no change).
--g gx,gy,gz --grav_force W: hanging-weight mode (robot test 2026-11-25): base orientation from the given body-frame
    gravity direction (mean IMU g of one pose) and a force W [N] along gravity (world down) at the foot, phases
    0 N 2 s -> W 5 s -> 0 N 5 s; one direction "grav" per leg. Also prints the motor torques (hip motor = hip joint -
    knee joint torque, knee motor = knee joint torque, virtual work) for the Kt check against the drive currents.
Output: scripts/hold_replay_<tag>.npz and a table: deflection [deg] per set, leg, direction, force step, joint type
(encoder view), the link deflection and the residual after the release.
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402


def _pop_arg(name: str, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TYPES = ("roll", "hip", "knee")
LEGS_ALL = ("FL", "FR", "RL", "RR")
JOINTS = [f"{g}_{j}_joint" for g in LEGS_ALL for j in TYPES]
FEET = [f"{g}_foot" for g in LEGS_ALL]
FOOT_SPHERE = (0.0265, 0.0, -0.0974)  # contact sphere centre in the foot link frame [m]
DIRS = ("fwd", "back", "out", "in")
BASE_HEIGHT = 1.0
PHASES = (2.0, 3.0, 3.0, 3.0)  # s: settle 0 N, F1, F2, release 0 N
AVG_S = 1.0  # average over the last second of each phase

SETS_FILE = _pop_arg("--sets", None)
FORCES = [float(x) for x in str(_pop_arg("--forces", "9.81,19.62")).split(",")]
LOG = _pop_arg("--log", None)
LEGS = [x for x in str(_pop_arg("--legs", "FL,FR,RL,RR")).split(",")]
TAG = _pop_arg("--tag", None)
SETS = json.load(open(SETS_FILE)) if SETS_FILE else [{"name": "task"}]
_v = _pop_arg("--g", None)
G_ARG = [float(x) for x in _v.split(",")] if _v else None
_v = _pop_arg("--grav_force", None)
GRAV_F = float(_v) if _v is not None else None
if GRAV_F is not None:
    DIRS = ("grav",)
    PHASES = (2.0, 5.0, 5.0)
if GRAV_F is None and len(FORCES) != 2:
    raise SystemExit("--forces needs two values F1,F2 [N]")
CASES = [(s, leg, d) for s in range(len(SETS)) for leg in LEGS for d in DIRS]


def _quat_from_gravity(g_body):
    """Base orientation (x, y, z, w) -- Isaac Lab 3.0 order -- with body-frame gravity direction g_body."""
    g = np.asarray(g_body, float)
    g = g / np.linalg.norm(g)
    down = np.array([0.0, 0.0, -1.0])
    c = float(np.dot(g, down))
    axis = np.cross(g, down)
    if 1.0 + c < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    q = np.array([*axis, 1.0 + c])
    q = q / np.linalg.norm(q)
    return tuple(float(x) for x in q)


def _rot_inv(q, v):
    """Rotate v [..., 3] by the inverse of unit quaternion q [..., 4] (x, y, z, w)."""
    xyz, w = -q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _apply_sets(rob, n):
    """Per env Kp / Kd scale and stiction / viscous scale from the set of its case."""
    for act in rob.actuators.values():
        names = list(act._joint_names)
        for jt_i, jt in enumerate(TYPES):
            idx = [i for i, nm in enumerate(names) if nm.endswith(f"_{jt}_joint")]
            if not idx:
                continue
            g = torch.tensor([SETS[c[0]].get("gain", [1, 1, 1])[jt_i] for c in CASES], device=act._kp0.device)
            ss = torch.tensor([SETS[c[0]].get("stiction_scale", [1, 1, 1])[jt_i] for c in CASES], device=g.device)
            vs = torch.tensor([SETS[c[0]].get("viscous_scale", [1, 1, 1])[jt_i] for c in CASES], device=g.device)
            act.stiffness[:, idx] = act._kp0[:, idx] * g[:, None]
            act.damping[:, idx] = act._kd0[:, idx] * g[:, None]
            act._stiction[:, idx] = act._stiction[:, idx] * ss[:, None]
            act._viscous[:, idx] = act._viscous[:, idx] * vs[:, None]
            has = torch.tensor(["lcoef" in SETS[c[0]] for c in CASES], device=g.device)
            if has.any():  # sets without "lcoef" keep the task value
                lc = torch.tensor([SETS[c[0]].get("lcoef", [0, 0, 0])[jt_i] for c in CASES], device=g.device)
                act._stick_load[:, idx] = torch.where(has[:, None], lc[:, None], act._stick_load[:, idx])
        act._stiction_on = bool((act._stiction > 0).any())
        act._stick_init[:] = True


def main():
    g_mean = np.array([0.0, 0.0, -1.0])
    if LOG:
        g_mean = np.load(LOG)["g"].mean(0)
    if G_ARG is not None:
        g_mean = np.array(G_ARG, float)
    rot = _quat_from_gravity(g_mean)
    n = len(CASES)
    if "--num_envs" in sys.argv:
        sys.argv[sys.argv.index("--num_envs") + 1] = str(n)
    else:
        sys.argv += ["--num_envs", str(n)]
    args_cli = _parse_args(sys.argv[1:])
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    robot = env_cfg.scene.robot
    env_cfg.scene.robot = replace(robot, spawn=replace(robot.spawn, fix_base=True),
                                  init_state=replace(robot.init_state, pos=(0.0, 0.0, BASE_HEIGHT), rot=rot))
    for group in ("events", "curriculum", "rewards"):
        cfg = getattr(env_cfg, group, None)
        if cfg is not None:
            for k in list(vars(cfg).keys()):
                if not k.startswith("_"):
                    setattr(cfg, k, None)
    for k in list(vars(env_cfg.terminations).keys()):
        if not k.startswith("_") and k != "time_out":
            setattr(env_cfg.terminations, k, None)
    env_cfg.episode_length_s = 10.0 * sum(PHASES)
    tag = TAG or (os.path.splitext(os.path.basename(SETS_FILE))[0] if SETS_FILE else "task")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"hold_replay_{tag}.npz")

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args_cli, env_cfg)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        u = env.unwrapped
        dev = u.device
        rob = u.scene["robot"]
        jids, _ = rob.find_joints(JOINTS, preserve_order=True)
        fids, _ = rob.find_bodies(FEET, preserve_order=True)
        u.reset()
        pg = rob.data.projected_gravity_b.torch[0].cpu().numpy()
        print(f"[INFO] {n} envs ({len(SETS)} sets x {len(LEGS)} legs x 4 directions), forces {FORCES} N, "
              f"gravity in base frame sim {np.round(pg, 3)} log {np.round(g_mean / np.linalg.norm(g_mean), 3)}")
        if float(np.dot(pg, g_mean / np.linalg.norm(g_mean))) < 0.95:
            print("[ERROR] base orientation does not match the requested gravity direction, stopping")
            return
        _apply_sets(rob, n)
        names = list(rob.joint_names)
        enc = [(act.observed_joint_pos, torch.tensor([names.index(nm) for nm in act._joint_names], device=dev))
               for act in rob.actuators.values() if hasattr(act, "observed_joint_pos")]
        q0 = rob.data.default_joint_pos.torch[:, jids].clone()

        def read():
            q = rob.data.joint_pos.torch.clone()
            ql = q[:, jids] - q0
            for fn, ids in enc:
                q[:, ids] = fn(q[:, ids])
            return q[:, jids] - q0, ql

        # per env: foot body index, force direction in the base frame (horizontal)
        leg_i = torch.tensor([LEGS_ALL.index(c[1]) for c in CASES], device=dev)
        dvec = []
        g_unit = tuple(float(x) for x in g_mean / np.linalg.norm(g_mean))
        for _, leg, d in CASES:
            side = 1.0 if leg in ("FL", "RL") else -1.0
            dvec.append({"fwd": (1, 0, 0), "back": (-1, 0, 0), "out": (0, side, 0), "in": (0, -side, 0),
                         "grav": g_unit}[d])
        dvec = torch.tensor(dvec, device=dev, dtype=torch.float32)
        mask = torch.zeros(n, 4, 1, device=dev)
        mask[torch.arange(n, device=dev), leg_i] = 1.0
        sphere = torch.tensor(FOOT_SPHERE, device=dev).expand(n, 4, 3)
        all_ids = torch.arange(n, device=dev)
        dt = u.step_dt
        a0 = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        rec_e, rec_l, rec_f, rec_t = [], [], [], []
        mags = (0.0, FORCES[0], FORCES[1], 0.0) if GRAV_F is None else (0.0, GRAV_F, 0.0)
        tau_maps = [(act, torch.tensor([names.index(nm) for nm in act._joint_names], device=dev))
                    for act in rob.actuators.values()]

        def joint_torque():
            tq = torch.zeros(n, len(names), device=dev)
            for act, ids in tau_maps:
                eff = getattr(act, "applied_effort", None)
                if eff is not None:
                    tq[:, ids] = eff
            return tq[:, jids]
        with torch.inference_mode():
            for ph, (dur, mag) in enumerate(zip(PHASES, mags)):
                for _ in range(int(round(dur / dt))):
                    # horizontal force in the base frame -> world -> each foot's body frame
                    quat_b = rob.data.root_quat_w.torch
                    f_base = dvec * mag
                    w, xyz = quat_b[:, 3:], quat_b[:, :3]
                    t = 2.0 * torch.cross(xyz, f_base, dim=-1)
                    f_world = f_base + w * t + torch.cross(xyz, t, dim=-1)
                    fq = rob.data.body_quat_w.torch[:, fids]
                    f_body = _rot_inv(fq, f_world[:, None, :].expand(n, 4, 3)) * mask
                    pos = sphere - rob.data.body_com_pos_b.torch[:, fids]
                    rob.permanent_wrench_composer.set_forces_and_torques_index(
                        forces=f_body.contiguous(), torques=torch.zeros_like(f_body), positions=pos.contiguous(),
                        body_ids=fids, env_ids=all_ids, is_global=False)
                    u.step(a0)
                    qe, ql = read()
                    rec_e.append(qe.clone())
                    rec_l.append(ql.clone())
                    rec_t.append(joint_torque().clone())
                    rec_f.append(torch.full((n,), float(ph), device=dev))
        qe = torch.stack(rec_e).cpu().numpy()
        ql = torch.stack(rec_l).cpu().numpy()
        ph = torch.stack(rec_f).cpu().numpy()[:, 0]
        tq = torch.stack(rec_t).cpu().numpy()
        _report(qe, ql, ph, dt, out_path, tq)


def _report(qe, ql, ph, dt, out_path, tq=None):
    k_avg = int(round(AVG_S / dt))
    means_e, means_l = [], []
    for p in range(len(PHASES)):
        idx = np.flatnonzero(ph == p)[-k_avg:]
        means_e.append(qe[idx].mean(0))
        means_l.append(ql[idx].mean(0))
    me, ml = np.degrees(np.stack(means_e)), np.degrees(np.stack(means_l))  # [P, N, 12]
    mt = None
    if tq is not None:
        mt = np.stack([tq[np.flatnonzero(ph == p)[-k_avg:]].mean(0) for p in range(len(PHASES))])  # [P, N, 12]
    np.savez_compressed(out_path, q_enc=qe.astype(np.float32), q_link=ql.astype(np.float32), phase=ph, dt=dt,
                        mean_enc=me, mean_link=ml, cases=np.array([f"{SETS[s]['name']}|{l}|{d}" for s, l, d in CASES]),
                        forces=np.array(FORCES), sets=json.dumps(SETS), mean_tau=mt if mt is not None else 0,
                        g=np.array(G_ARG if G_ARG else [0, 0, -1.0]), grav_force=GRAV_F if GRAV_F else 0)
    print(f"[INFO] saved {out_path}")
    if GRAV_F is not None:
        print(f"\nHanging weight {GRAV_F:g} N along gravity {np.round(G_ARG, 3)}: change under load vs settled [deg],"
              " encoder view (link) | residual after release | motor torque change [N*m] hip motor / knee motor / roll")
        for e, (s, leg, d) in enumerate(CASES):
            j = 3 * LEGS_ALL.index(leg)
            dl, dr, dlk = me[1, e] - me[0, e], me[2, e] - me[0, e], ml[1, e] - ml[0, e]
            cell = lambda v: "/".join(f"{v[j + k]:6.2f}" for k in range(3))  # noqa: E731
            km = f"knee motor {dl[j + 1] + dl[j + 2]:6.2f}"
            txt = f"  {SETS[s]['name']:10s} {leg}  load r/h/k {cell(dl)} ({km}) [link {cell(dlk)}] | res {cell(dr)}"
            if mt is not None:
                dt_ = mt[1, e] - mt[0, e]
                txt += f" | tau hipM {dt_[j + 1] - dt_[j + 2]:6.2f} kneeM {dt_[j + 2]:6.2f} roll {dt_[j]:6.2f}"
            print(txt)
        return
    print(f"\nDeflection from the settled pose [deg], encoder view (link in brackets): F1 {FORCES[0]:g} N | "
          f"F2 {FORCES[1]:g} N | residual after release; joints roll / hip / knee of the pulled leg")
    for e, (s, leg, d) in enumerate(CASES):
        j = 3 * LEGS_ALL.index(leg)
        d1, d2, dr = me[1, e] - me[0, e], me[2, e] - me[0, e], me[3, e] - me[0, e]
        l2 = ml[2, e] - ml[0, e]
        cell = lambda v: "/".join(f"{v[j + k]:6.2f}" for k in range(3))  # noqa: E731
        print(f"  {SETS[s]['name']:10s} {leg} {d:4s}  F1 {cell(d1)} | F2 {cell(d2)} [link {cell(l2)}] | res {cell(dr)}")


if __name__ == "__main__":
    main()
