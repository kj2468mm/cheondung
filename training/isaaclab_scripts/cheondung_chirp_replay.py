"""Replay a robot chirp log (rl_chirp_*.npz, RUN_MODE 'chirp' on the Pi) in Isaac Lab and compare sim vs robot.

The robot base is fixed in the air with the same orientation as in the log (upright or on its back, from the
logged gravity vector) and every logged joint target (tgt, 50 Hz) is fed through the task's actuator model, one
policy step per log tick. Joint angles are read before each target is applied, like on the Pi (q[i] measured,
then tgt[i] sent). Printed per joint type and leg: amplitude ratio |q| / |tgt| and lag [ms] at a few sweep
frequencies for the robot and the sim, and the joint angle RMSE sim - robot over the sweeps.

Usage (from the IsaacLab folder, while no training is running):
    uv run --extra isaacsim python scripts/cheondung_chirp_replay.py --task Isaac-Velocity-Rough-StudentS2R5-Cheondung
        --num_envs 64 --viz none physics=isaacsim_physx --log <rl_chirp_*.npz> [--nominal] [--tag name]
        [actuator overrides] [--sweep name=v1,v2,...]
--nominal: gain scale 1, no gearbox friction, no backlash, 2-step (10 ms) delay, nominal voltage and servo
velocity limit, nominal armature (otherwise the task's randomization is kept and the sim column is the median over
the envs, with the 10-90 % range of the amplitude ratio).
Actuator overrides (imply --nominal as the base; three values = roll,hip,knee; joint side units):
    --gain r,h,k       Kp and Kd scale            --kd r,h,k        extra Kd scale (damping only)
    --viscous r,h,k    viscous friction N*m*s/rad --friction r,h,k  Coulomb friction N*m
    --stribeck r,h,k   breakaway friction N*m     --vs v            Stribeck velocity rad/s (default 0.2)
    --backlash r,h,k   backlash full width deg    --delay n         command delay, physics steps of 5 ms
    --stiction r,h,k   stick-slip friction N*m    --stiction_k k    stick spring N*m/rad (default 100)
    --vsat r,h,k       viscous torque bound N*m   --lcoef r,h,k     load-proportional stiction coefficient
                                                  --stiction_c c    stick spring damping (default 1.0)
    --armature_scale a | r,h,k  reflected rotor inertia scale, one value for all joints or per type (one setting per
                       run, applied to the config; the knee rotor also loads the hip: hip = own * h + knee rotor * k)
--sweep name=v1,v2,...: one env per value (num_envs is set to the number of values), name = <param>_<roll|hip|knee>
    for gain / kd / viscous / friction / stribeck / backlash, or delay; the other parameters stay as given.
    Example: --viscous 0,0,0 --sweep viscous_hip=0,0.2,0.5,1,2
--sets file.json: one env per parameter set instead of a sweep, a list of {"name": str, <param>: [r, h, k], "delay": n};
    missing parameters fall back to the fixed overrides, then to nominal. Prints a scoreboard: joint angle RMSE per
    joint type on sweep 1 (fit) and sweep 2 (held out), the change of the held-out total against the set named
    "nominal", and the mean amplitude ratio / lag error against the robot. Run it once per log, same sets file.
--cmaes G: CMA-ES identification on this log, G generations. Parameters viscous and stiction per joint type (6),
    bounds [0, --cma_max] (default 1.0), start --cma_x0 vr,hr,kr,vs_r,vs_h,vs_k order "viscous r,h,k,stiction r,h,k"
    (default 0.1,0.45,0.2,0.5,0.4,0.1), step --cma_sigma (default 0.15 N*m(*s/rad)), population --cma_pop (default 16).
    env 0 = nominal and env 1 = the reference set (r3_fr2st, delay 2) are replayed every generation as a drift
    check; --delay sets the delay of the candidates (and of nominal).
    Cost = mean over joint types of the RMSE over both sweeps [deg] + 3 * mean |low-frequency amplitude ratio error|.
    Writes scripts/chirp_cma_<log>.npz (history) and scripts/chirp_sets_cma_<log>.json (nominal, reference, best,
    final mean) to validate on the other logs with --sets.
Output: scripts/chirp_replay_<tag>.npz (q_sim [T, N, 12], q_real, tgt, t, seg, plus the tables).
"""

import warp as wp

wp.config.enable_backward = False

import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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
        if default is False:
            del sys.argv[i]
            return True
        val = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return val
    return default


TYPES = ("roll", "hip", "knee")
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{g}_{j}_joint" for g in LEGS for j in TYPES]
FREQS = (0.2, 0.4, 0.7, 1.0, 1.4, 1.8)
BASE_HEIGHT = 1.0  # m above the env origin, feet ~0.75 m above the terrain
ACTION_SCALE = 0.25
PARAMS = ("gain", "kd", "viscous", "friction", "stribeck", "backlash", "stiction", "vsat", "lcoef")
DEFAULTS = {"gain": 1.0, "kd": 1.0, "viscous": 0.0, "friction": 0.0, "stribeck": 0.0, "backlash": 0.0, "stiction": 0.0,
            "vsat": 1.0e6, "lcoef": 0.0}

LOG = _pop_arg("--log", None)
NOMINAL = _pop_arg("--nominal", False)
TAG = _pop_arg("--tag", None)
FIXED = {}
for _p in PARAMS:
    _v = _pop_arg(f"--{_p}", None)
    if _v is not None:
        _vals = [float(x) for x in _v.split(",")]
        if len(_vals) != 3:
            raise SystemExit(f"--{_p} needs three values roll,hip,knee, got {_v}")
        FIXED[_p] = dict(zip(TYPES, _vals))
_v = _pop_arg("--vs", None)
STRIBECK_VEL = float(_v) if _v is not None else None
_v = _pop_arg("--stiction_k", None)
STICK_K = float(_v) if _v is not None else None
_v = _pop_arg("--stiction_c", None)
STICK_C = float(_v) if _v is not None else None
_v = _pop_arg("--delay", None)
DELAY = int(_v) if _v is not None else None
_v = [float(x) for x in str(_pop_arg("--armature_scale", "1")).split(",")]
ARM = dict(zip(TYPES, _v * 3 if len(_v) == 1 else _v))
ARM_SCALE = 1.0 if all(v == 1.0 for v in ARM.values()) else -1.0  # -1: some scale set
RC = [float(x) for x in str(_pop_arg("--rotor_coupling", "0")).split(",")]  # scale[,filter] (see actuators.py)
ENC = [float(x) for x in str(_pop_arg("--encoder_lag", "0,0")).split(",")]  # physics steps, tau [ms] (see actuators.py)
SWEEP = _pop_arg("--sweep", None)
_v = _pop_arg("--cmaes", None)
CMA_GENS = int(_v) if _v is not None else None
CMA_MAX = float(_pop_arg("--cma_max", 1.0))
CMA_X0 = [float(x) for x in str(_pop_arg("--cma_x0", "0.1,0.45,0.2,0.5,0.4,0.1")).split(",")]
CMA_SIGMA = float(_pop_arg("--cma_sigma", 0.15))
CMA_POP = int(_pop_arg("--cma_pop", 16))
CMA_REF = {"name": "r3_fr2st", "viscous": [0.25, 0.6, 0.2], "stiction": [0.4, 0.2, 0.0], "delay": 2}
# manual round 5c best, written into the validation sets next to the CMA result
CMA_MANUAL = [{"name": "m5c", "viscous": [0.1, 0.45, 0.2], "stiction": [0.5, 0.4, 0.1], "delay": 2},
              {"name": "m5c_d1", "viscous": [0.1, 0.45, 0.2], "stiction": [0.5, 0.4, 0.1], "delay": 1}]
if CMA_GENS is not None and len(CMA_X0) != 6:
    raise SystemExit("--cma_x0 needs 6 values: viscous r,h,k, stiction r,h,k")
SETS_FILE = _pop_arg("--sets", None)
SETS = None
if SETS_FILE is not None:
    with open(SETS_FILE) as _f:
        SETS = json.load(_f)
    if SWEEP is not None:
        raise SystemExit("use either --sweep or --sets, not both")
    for _s in SETS:
        for _p in PARAMS:
            if _p in _s and len(_s[_p]) != 3:
                raise SystemExit(f"set {_s.get('name')}: {_p} needs three values roll,hip,knee")
SWEEP_NAME, SWEEP_VALS = None, None
if SWEEP is not None:
    SWEEP_NAME, _vals = SWEEP.split("=")
    SWEEP_VALS = [float(x) for x in _vals.split(",")]
    ok = SWEEP_NAME == "delay" or (
        SWEEP_NAME.rsplit("_", 1)[0] in PARAMS and SWEEP_NAME.rsplit("_", 1)[-1] in TYPES
    )
    if not ok:
        raise SystemExit(f"--sweep name must be <{'|'.join(PARAMS)}>_<roll|hip|knee> or delay, got {SWEEP_NAME}")
if CMA_GENS is not None and (SWEEP is not None or SETS_FILE is not None):
    raise SystemExit("--cmaes cannot be combined with --sweep or --sets")
OVERRIDE = (bool(FIXED) or STRIBECK_VEL is not None or DELAY is not None or SWEEP is not None or SETS is not None
            or STICK_K is not None or STICK_C is not None or CMA_GENS is not None or ARM_SCALE != 1.0)
N_VARIANTS = len(SWEEP_VALS) if SWEEP is not None else (len(SETS) if SETS is not None else None)
if CMA_GENS is not None:
    N_VARIANTS = CMA_POP + 2
if OVERRIDE:
    NOMINAL = True


def _quat_from_gravity(g_body):
    """Base orientation (x, y, z, w) -- the Isaac Lab 3.0 order -- that makes the body-frame gravity direction
    equal to g_body."""
    g = np.asarray(g_body, float)
    g = g / np.linalg.norm(g)
    down = np.array([0.0, 0.0, -1.0])
    c = float(np.dot(g, down))
    axis = np.cross(g, down)
    if 1.0 + c < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)  # 180 deg about x
    q = np.array([*axis, 1.0 + c])
    q = q / np.linalg.norm(q)
    return tuple(float(x) for x in q)


def _freq_response(t, seg, plan, q, tgt, sweep=0, freqs=FREQS):
    """Amplitude ratio and lag [ms] per frequency and joint from a least-squares sine fit around each frequency.
    q, tgt: [T, ..., 12]; returns gain, lag of shape [len(freqs), ..., 12]."""
    a, f0, f1, dur = plan[sweep]
    m = seg == sweep
    ts = t[m] - t[m][0]
    ph = 2.0 * np.pi * (f0 * ts + 0.5 * (f1 - f0) * ts * ts / dur)
    qm, tm = q[m], tgt[m]
    gains, lags = [], []
    for fc in freqs:
        tc = (fc - f0) * dur / (f1 - f0)
        half = 0.9 / fc
        w = (ts > tc - half) & (ts < tc + half)
        X = np.column_stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())])
        pinv = np.linalg.pinv(X)
        ct = np.tensordot(pinv, tm[w], axes=(1, 0))
        cq = np.tensordot(pinv, qm[w], axes=(1, 0))
        at = ct[0] + 1j * ct[1]
        aq = cq[0] + 1j * cq[1]
        r = aq / at
        gains.append(np.abs(r))
        lags.append(-np.angle(r) / (2.0 * np.pi * fc) * 1000.0)
    return np.array(gains), np.array(lags)


def _param_table(n, dev):
    """Per env values {param: {type: tensor[n]}} and delay [n] from the fixed overrides and the sweep."""
    tab = {p: {jt: torch.full((n,), FIXED.get(p, {}).get(jt, DEFAULTS[p]), device=dev) for jt in TYPES}
           for p in PARAMS}
    delay = torch.full((n,), DELAY if DELAY is not None else 2, device=dev, dtype=torch.int)
    if SETS is not None:
        for e, st in enumerate(SETS):
            for p in PARAMS:
                if p in st:
                    for k, jt in enumerate(TYPES):
                        tab[p][jt][e] = float(st[p][k])
            if "delay" in st:
                delay[e] = int(st["delay"])
    elif SWEEP_NAME == "delay":
        delay = torch.tensor([int(v) for v in SWEEP_VALS], device=dev, dtype=torch.int)
    elif SWEEP_NAME is not None:
        p, jt = SWEEP_NAME.rsplit("_", 1)
        tab[p][jt] = torch.tensor(SWEEP_VALS, device=dev, dtype=torch.float32)
    return tab, delay


def _apply_overrides(rob, tab, delay):
    for act in rob.actuators.values():
        names = list(act._joint_names)
        for jt in TYPES:
            idx = [i for i, nm in enumerate(names) if nm.endswith(f"_{jt}_joint")]
            if not idx:
                continue
            g = tab["gain"][jt][:, None]
            act.stiffness[:, idx] = act._kp0[:, idx] * g
            act.damping[:, idx] = act._kd0[:, idx] * g * tab["kd"][jt][:, None]
            act._viscous[:, idx] = tab["viscous"][jt][:, None].expand(-1, len(idx))
            act._friction[:, idx] = tab["friction"][jt][:, None].expand(-1, len(idx))
            act._stribeck[:, idx] = tab["stribeck"][jt][:, None].expand(-1, len(idx))
            act._half_backlash[:, idx] = (0.5 * torch.deg2rad(tab["backlash"][jt]))[:, None].expand(-1, len(idx))
            act._stiction[:, idx] = tab["stiction"][jt][:, None].expand(-1, len(idx))
            if hasattr(act, "_viscous_sat"):
                act._viscous_sat[:, idx] = tab["vsat"][jt][:, None].expand(-1, len(idx))
            if hasattr(act, "_stick_load"):
                act._stick_load[:, idx] = tab["lcoef"][jt][:, None].expand(-1, len(idx))
        act._stiction_on = bool((act._stiction > 0).any())
        act._stick_init[:] = True
        for buf in (act._pos_delay, act._vel_delay, act._eff_delay):
            buf.set_time_lag(delay)
            buf.reset()


def main():
    if LOG is None or not os.path.exists(LOG):
        print(f"[ERROR] chirp log not found: {LOG} (pass --log <rl_chirp_*.npz>)")
        return
    d = np.load(LOG)
    t_log, seg, q_real, tgt = d["t"], d["seg"].astype(int), d["q"], d["tgt"]
    plan = d["chirp_plan"]
    tick = float(d["tick"])
    g_mean = d["g"].mean(0)
    rot = _quat_from_gravity(g_mean)
    base = os.path.splitext(os.path.basename(LOG))[0].replace("rl_chirp_", "")
    ovr = "".join(f"_{p[:2]}{'-'.join(f'{FIXED[p][jt]:g}' for jt in TYPES)}" for p in PARAMS if p in FIXED)
    ovr += (f"_vs{STRIBECK_VEL:g}" if STRIBECK_VEL is not None else "") + (f"_d{DELAY}" if DELAY is not None else "")
    ovr += (f"_sk{STICK_K:g}" if STICK_K is not None else "") + (f"_sc{STICK_C:g}" if STICK_C is not None else "")
    ovr += ("_arm" + "-".join(f"{ARM[jt]:g}" for jt in TYPES)) if ARM_SCALE != 1.0 else ""
    ovr += f"_sw-{SWEEP_NAME}" if SWEEP_NAME else ""
    ovr += f"_sets-{os.path.splitext(os.path.basename(SETS_FILE))[0]}" if SETS is not None else ""
    tag = TAG or (base + ("_nom" if NOMINAL and not OVERRIDE else "") + ovr)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"chirp_replay_{tag}.npz")
    pose = "on its back" if g_mean[2] > 0 else "upright"
    print(f"[INFO] log {LOG}: {len(t_log)} ticks, robot {pose} (g {np.round(g_mean, 2)}), base quat {np.round(rot, 3)}")
    if N_VARIANTS is not None:
        if "--num_envs" in sys.argv:
            sys.argv[sys.argv.index("--num_envs") + 1] = str(N_VARIANTS)
        else:
            sys.argv += ["--num_envs", str(N_VARIANTS)]

    args_cli = _parse_args(sys.argv[1:])
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)

    # fixed base in the air, same orientation as on the robot
    robot = env_cfg.scene.robot
    spawn = replace(robot.spawn, fix_base=True)
    init = replace(robot.init_state, pos=(0.0, 0.0, BASE_HEIGHT), rot=rot)
    max_delay = max([4, DELAY or 0] + ([int(v) for v in SWEEP_VALS] if SWEEP_NAME == "delay" else [])
                    + ([int(st["delay"]) for st in SETS if "delay" in st] if SETS is not None else []))
    acts = {}
    for name, act in robot.actuators.items():
        if NOMINAL:
            ch = dict(
                gain_scale_range=(1.0, 1.0),
                friction_range=(0.0, 0.0),
                backlash_range=(0.0, 0.0),
                min_delay=2,
                max_delay=max(2, max_delay if OVERRIDE else 2),
                voltage_scale_range=(1.0, 1.0),
                servo_vel_limit_scale_range=(1.0, 1.0),
            )
            if OVERRIDE:
                ch.update(viscous_range=(0.0, 0.0), stribeck_range=(0.0, 0.0), stiction_range=(0.0, 0.0), min_delay=0)
                if STRIBECK_VEL is not None:
                    ch["stribeck_vel"] = STRIBECK_VEL
                if STICK_K is not None:
                    ch["stiction_stiffness"] = STICK_K
                if STICK_C is not None:
                    ch["stiction_damping"] = STICK_C
                if ARM_SCALE != 1.0:
                    a0 = act.armature
                    if isinstance(a0, dict):
                        a_knee = float(a0[".*_knee_joint"])
                        a_own = float(a0[".*_hip_joint"]) - a_knee
                        ch["armature"] = {".*_hip_joint": a_own * ARM["hip"] + a_knee * ARM["knee"],
                                          ".*_knee_joint": a_knee * ARM["knee"]}
                    else:
                        ch["armature"] = float(a0) * ARM["roll"]
            if RC[0] > 0.0 and getattr(act, "couple_knee", False):
                ch["rotor_coupling"] = RC[0]
                ch["rotor_coupling_filter"] = RC[1] if len(RC) > 1 else 1.0
            if ENC[0] > 0 or ENC[1] > 0:
                ch["encoder_lag_range"] = (ENC[0], ENC[0])
                ch["encoder_tau_range"] = (ENC[1] / 1000.0, ENC[1] / 1000.0)
            acts[name] = replace(act, **ch)
        else:
            acts[name] = act
    env_cfg.scene.robot = replace(robot, spawn=spawn, init_state=init, actuators=acts)
    # nothing else may move or reset the robot
    for group in ("events", "curriculum", "rewards"):
        cfg = getattr(env_cfg, group, None)
        if cfg is not None:
            for k in list(vars(cfg).keys()):
                if not k.startswith("_"):
                    setattr(cfg, k, None)
    for k in list(vars(env_cfg.terminations).keys()):
        if not k.startswith("_") and k != "time_out":
            setattr(env_cfg.terminations, k, None)
    env_cfg.episode_length_s = 10.0 * len(t_log) * tick if CMA_GENS is None else 1.0e6

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args_cli, env_cfg)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        u = env.unwrapped
        _rb = u.scene["robot"]
        _m = _rb.data.body_mass.torch
        _b = list(_rb.body_names).index("base")
        print(f"[mass] urdf {os.path.basename(u.cfg.scene.robot.spawn.asset_path)}: legs {float((_m.sum(1) - _m[:, _b]).mean()):.3f} kg, "
              f"base {float(_m[:, _b].mean()):.3f} kg (min {float(_m[:, _b].min()):.3f}, max {float(_m[:, _b].max()):.3f}; randomized per env)")
        if abs(u.step_dt - tick) > 1e-6:
            print(f"[ERROR] env step {u.step_dt} s != log tick {tick} s")
            return
        dev, n = u.device, u.num_envs
        rob = u.scene["robot"]
        jids, _ = rob.find_joints(JOINTS, preserve_order=True)
        n_act = u.action_manager.total_action_dim
        if n_act != 12:
            print(f"[ERROR] action dim {n_act}, expected 12")
            return
        u.reset()
        # the sim gravity direction in the base frame must match the logged one (quaternion order check)
        pg = getattr(rob.data, "projected_gravity_b", None)
        if pg is not None:
            pg = (pg.torch if hasattr(pg, "torch") else pg)[0].cpu().numpy()
            gl = g_mean / np.linalg.norm(g_mean)
            print(f"[INFO] gravity in base frame: sim {np.round(pg, 3)}  log {np.round(gl, 3)}")
            if float(np.dot(pg, gl)) < 0.95:
                print("[ERROR] sim base orientation does not match the log (gravity direction), stopping")
                return
        if CMA_GENS is not None:
            _cmaes(u, rob, jids, t_log, seg, plan, q_real, tgt, base)
            return
        tab, delay = None, None
        if OVERRIDE:
            tab, delay = _param_table(n, dev)
            _apply_overrides(rob, tab, delay)
            print("[INFO] overrides (roll / hip / knee): " + "  ".join(
                f"{p} {'/'.join(f'{FIXED.get(p, {}).get(jt, DEFAULTS[p]):g}' for jt in TYPES)}" for p in PARAMS)
                + f"  delay {DELAY if DELAY is not None else 2}" + (f"  sweep {SWEEP}" if SWEEP else "")
                + (f"  sets {SETS_FILE} ({len(SETS)})" if SETS is not None else ""))
        q0 = rob.data.default_joint_pos.torch[:, jids].clone()
        tg = torch.tensor(tgt, device=dev, dtype=torch.float32)
        q_sim = []
        q_enc = []  # the modelled encoder (motor-side) reading, as the policy observation term sees it
        names = list(rob.joint_names)
        enc_ids = {k: torch.tensor([names.index(nm) for nm in act._joint_names], dtype=torch.long, device=dev)
                   for k, act in rob.actuators.items() if hasattr(act, "observed_joint_pos")}
        print(f"[INFO] {n} envs, nominal {NOMINAL}, replaying {len(t_log) * tick:.0f} s")
        with torch.inference_mode():
            for i in range(len(t_log)):
                q_sim.append((rob.data.joint_pos.torch[:, jids] - q0).clone())
                qe = rob.data.joint_pos.torch.clone()
                for k, ids in enc_ids.items():
                    qe[:, ids] = rob.actuators[k].observed_joint_pos(qe[:, ids])
                q_enc.append((qe[:, jids] - q0).clone())
                a = (tg[i] / ACTION_SCALE).expand(n, 12).contiguous()
                u.step(a)
        q_sim = torch.stack(q_sim).cpu().numpy()  # [T, N, 12]
        np.savez_compressed(out_path.replace(".npz", "_enc.npz"), q_enc=torch.stack(q_enc).cpu().numpy().astype(np.float32))
        # report inside the app context: closing the app ends the Python process
        _report(t_log, seg, plan, q_real, tgt, q_sim, out_path)


def _report(t_log, seg, plan, q_real, tgt, q_sim, out_path):
    np.savez_compressed(out_path, q_sim=q_sim.astype(np.float32), q_real=q_real, tgt=tgt, t=t_log, seg=seg)
    print(f"[INFO] raw replay saved {out_path}")
    g_r, l_r = _freq_response(t_log, seg, plan, q_real, tgt)
    g_s, l_s = _freq_response(t_log, seg, plan, q_sim, tgt[:, None, :].repeat(q_sim.shape[1], 1))
    sw = seg >= 0
    rmse = np.sqrt(np.mean((q_sim[sw] - q_real[sw][:, None, :]) ** 2, axis=0))  # [N, 12]
    rmse_seg = np.stack([np.sqrt(np.mean((q_sim[seg == s] - q_real[seg == s][:, None, :]) ** 2, axis=0))
                         for s in range(len(plan))])  # [S, N, 12]
    if SETS is not None:
        global Q_SIM, Q_REAL
        Q_SIM, Q_REAL = q_sim, q_real
        _scoreboard(g_r, l_r, g_s, l_s, rmse_seg)
        if len(plan) > 1:
            _amp_check(t_log, seg, plan, q_real, tgt, q_sim)
    elif SWEEP_NAME is not None:
        show = TYPES if SWEEP_NAME == "delay" else (SWEEP_NAME.rsplit("_", 1)[1],)
        fsel = [FREQS.index(f) for f in (0.2, 0.7, 1.4, 1.8)]
        print(f"\nSweep {SWEEP_NAME} (leg average): amplitude ratio @ 0.2 / 0.7 / 1.4 / 1.8 Hz | lag ms | RMSE deg")
        for jt in show:
            k = TYPES.index(jt)
            gr = [g_r[f, k::3].mean() for f in fsel]
            lr = [l_r[f, k::3].mean() for f in fsel]
            print(f"--- {jt}\n  robot      " + " ".join(f"{x:.2f}" for x in gr) + " | "
                  + " ".join(f"{x:4.0f}" for x in lr))
            for e, v in enumerate(SWEEP_VALS):
                gs = [g_s[f, e, k::3].mean() for f in fsel]
                ls = [l_s[f, e, k::3].mean() for f in fsel]
                print(f"  {v:<9g}  " + " ".join(f"{x:.2f}" for x in gs) + " | " + " ".join(f"{x:4.0f}" for x in ls)
                      + f" | {np.degrees(rmse[e, k::3].mean()):.2f}")
    else:
        g_sm, l_sm = np.median(g_s, axis=1), np.median(l_s, axis=1)
        g_lo, g_hi = np.percentile(g_s, 10, axis=1), np.percentile(g_s, 90, axis=1)
        print("\nAmplitude ratio |q| / |tgt|  (robot | sim median [10-90 %])  and lag [ms] (robot | sim median)")
        for k, jt in enumerate(TYPES):
            print(f"--- {jt}")
            for fi, fc in enumerate(FREQS):
                cells = []
                for b, leg in enumerate(LEGS):
                    j = 3 * b + k
                    cells.append(f"{leg} {g_r[fi, j]:.2f}|{g_sm[fi, j]:.2f}[{g_lo[fi, j]:.2f}-{g_hi[fi, j]:.2f}] "
                                 f"{l_r[fi, j]:4.0f}|{l_sm[fi, j]:4.0f}ms")
                print(f"  {fc:3.1f} Hz  " + "  ".join(cells))
        print("\nJoint angle RMSE sim - robot over the sweeps [deg] (median over envs)")
        for k, jt in enumerate(TYPES):
            vals = np.degrees(np.median(rmse[:, k::3], axis=0))
            print(f"  {jt:5s} " + "  ".join(f"{leg} {v:.2f}" for leg, v in zip(LEGS, vals)))
    np.savez_compressed(
        out_path, q_sim=q_sim.astype(np.float32), q_real=q_real, tgt=tgt, t=t_log, seg=seg, freqs=np.array(FREQS),
        gain_real=g_r, lag_real=l_r, gain_sim=g_s, lag_sim=l_s, rmse=rmse, rmse_seg=rmse_seg, nominal=NOMINAL,
        log=LOG, fixed=str(FIXED), sweep=str(SWEEP), delay=str(DELAY), stribeck_vel=str(STRIBECK_VEL),
        stiction_k=str(STICK_K), stiction_c=str(STICK_C),
        sets=json.dumps(SETS) if SETS is not None else "", set_names=np.array([st["name"] for st in SETS] if SETS else []),
    )
    print(f"\n[INFO] saved {out_path}")


class _CMA:
    """Plain (mu/mu_w, lambda)-CMA-ES (Hansen) on a box [0, 1]^n; samples are clipped for evaluation and the
    clipped points are used in the update (repair)."""

    def __init__(self, x0, sigma, lam, seed=0):
        n = len(x0)
        self.n, self.lam, self.mu = n, lam, lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m = np.array(x0, float)
        self.sigma = sigma
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C, self.B, self.D = np.eye(n), np.eye(n), np.ones(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        x = self.m + self.sigma * (z * self.D) @ self.B.T
        return np.clip(x, 0.0, 1.0)

    def tell(self, x, f):
        idx = np.argsort(f)
        xs = x[idx[: self.mu]]
        m_old = self.m.copy()
        self.m = self.w @ xs
        y = (self.m - m_old) / self.sigma
        c_inv_sqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (c_inv_sqrt @ y)
        self.gen += 1
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        ys = (xs - m_old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * (ys.T * self.w) @ ys)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))


def _cma_cost(t_log, seg, plan, q_real, tgt, q_sim, w_gain=3.0, freqs=(0.4, 0.7)):
    """Cost per env and its parts: RMSE per joint type over both sweeps [deg], low-frequency gain error per type."""
    sw = seg >= 0
    r = np.degrees(np.sqrt(np.mean((q_sim[sw] - q_real[sw][:, None, :]) ** 2, axis=0)))  # [N, 12]
    r_t = np.stack([r[:, k::3].mean(1) for k in range(3)], 1)  # [N, 3]
    ge = []
    for s in range(len(plan)):
        gr, _ = _freq_response(t_log, seg, plan, q_real, tgt, sweep=s, freqs=freqs)
        gs, _ = _freq_response(t_log, seg, plan, q_sim, tgt[:, None, :].repeat(q_sim.shape[1], 1), sweep=s,
                               freqs=freqs)
        ge.append(np.stack([np.abs(gs[:, :, k::3].mean(2) - gr[:, k::3].mean(1)[:, None]).mean(0)
                            for k in range(3)], 1))  # [N, 3]
    ge_t = np.mean(ge, 0)
    return r_t.mean(1) + w_gain * ge_t.mean(1), r_t, ge_t


def _cma_to_set(name, x):
    v = (np.asarray(x) * CMA_MAX).round(3).tolist()
    st = {"name": name, "viscous": v[:3], "stiction": v[3:]}
    if DELAY is not None:
        st["delay"] = DELAY
    return st


def _cmaes(u, rob, jids, t_log, seg, plan, q_real, tgt, base):
    import time

    dev, n = u.device, u.num_envs
    tg = torch.tensor(tgt, device=dev, dtype=torch.float32)
    es = _CMA(np.clip(np.array(CMA_X0) / CMA_MAX, 0, 1), CMA_SIGMA / CMA_MAX, CMA_POP)
    sets_fixed = [{"name": "nominal"}, CMA_REF]
    hist = {"gen": [], "x": [], "f": [], "best_x": [], "best_f": [], "mean": [], "sigma": [], "ref_f": [], "nom_f": []}
    best_x, best_f = None, np.inf
    print(f"[INFO] CMA-ES on {os.path.basename(LOG)}: {CMA_GENS} generations, population {CMA_POP}, "
          f"bounds [0, {CMA_MAX}], x0 {CMA_X0}, sigma {CMA_SIGMA}")
    print("       params: viscous roll/hip/knee [N*m*s/rad], stiction roll/hip/knee [N*m]")
    t0 = time.time()
    for g in range(CMA_GENS):
        x = es.ask()
        sets = sets_fixed + [_cma_to_set(f"c{i}", xi) for i, xi in enumerate(x)]
        global SETS
        SETS = sets
        u.reset()
        tab, delay = _param_table(n, dev)
        _apply_overrides(rob, tab, delay)
        q0 = rob.data.default_joint_pos.torch[:, jids].clone()
        q_sim = []
        with torch.inference_mode():
            for i in range(len(t_log)):
                q_sim.append((rob.data.joint_pos.torch[:, jids] - q0).clone())
                u.step((tg[i] / ACTION_SCALE).expand(n, 12).contiguous())
        q_sim = torch.stack(q_sim).cpu().numpy()
        f, r_t, ge_t = _cma_cost(t_log, seg, plan, q_real, tgt, q_sim)
        fc = f[2:]
        es.tell(x, fc)
        k = int(np.argmin(fc))
        if fc[k] < best_f:
            best_f, best_x = float(fc[k]), x[k].copy()
            best_parts = (r_t[2 + k].copy(), ge_t[2 + k].copy())
        for key, val in (("gen", g), ("x", x), ("f", fc), ("best_x", best_x), ("best_f", best_f),
                         ("mean", es.m.copy()), ("sigma", es.sigma), ("ref_f", f[1]), ("nom_f", f[0])):
            hist[key].append(val)
        bx = (best_x * CMA_MAX).round(2)
        print(f"[CMA] gen {g + 1:2d}/{CMA_GENS}  best {best_f:.3f}  gen-best {fc[k]:.3f}  ref {f[1]:.3f}  nominal {f[0]:.3f}"
              f"  sigma {es.sigma * CMA_MAX:.3f}  best vi {bx[:3]} st {bx[3:]}  ({time.time() - t0:.0f} s)", flush=True)
    mean_x = np.clip(es.m, 0, 1)
    print(f"\n[CMA] best cost {best_f:.3f}: RMSE r/h/k " + "/".join(f"{v:.2f}" for v in best_parts[0])
          + "  low-freq gain err r/h/k " + "/".join(f"{v:.3f}" for v in best_parts[1]))
    print(f"[CMA] best  viscous {(best_x[:3] * CMA_MAX).round(3)}  stiction {(best_x[3:] * CMA_MAX).round(3)}")
    print(f"[CMA] mean  viscous {(mean_x[:3] * CMA_MAX).round(3)}  stiction {(mean_x[3:] * CMA_MAX).round(3)}")
    print(f"[CMA] reference {CMA_REF['name']} cost {hist['ref_f'][-1]:.3f}, nominal {hist['nom_f'][-1]:.3f}")
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, f"chirp_cma_{base}.npz")
    np.savez_compressed(out, **{k: np.array(v) for k, v in hist.items()}, cma_max=CMA_MAX, log=LOG)
    js = os.path.join(here, f"chirp_sets_cma_{base}.json")
    with open(js, "w") as fh:
        json.dump(sets_fixed + CMA_MANUAL + [_cma_to_set(f"cma_best_{base}", best_x),
                                             _cma_to_set(f"cma_mean_{base}", mean_x)], fh, indent=1)
    print(f"[INFO] saved {out} and {js}")


def _scoreboard(g_r, l_r, g_s, l_s, rmse_seg):
    """One row per parameter set: RMSE per joint type (leg mean) on the fit and held-out sweeps, change of the
    held-out total against the nominal set, mean |amplitude ratio error| and |lag error| over the frequencies."""
    names = [st["name"] for st in SETS]
    r = np.degrees(rmse_seg)  # [S, N, 12]
    by_type = np.stack([r[:, :, k::3].mean(-1) for k in range(3)], -1)  # [S, N, 3]
    tot = r.mean(-1)  # [S, N]
    ge = np.abs(g_s - g_r[:, None, :])  # [F, N, 12]
    le = np.abs(l_s - l_r[:, None, :])
    ge_t = np.stack([ge[:, :, k::3].mean((0, 2)) for k in range(3)], -1)  # [N, 3]
    le_t = np.stack([le[:, :, k::3].mean((0, 2)) for k in range(3)], -1)
    ref = names.index("nominal") if "nominal" in names else None
    # skip the first second: the sim starts from the default pose and settles onto the logged pose
    jit = np.degrees(np.sqrt(np.mean(np.diff(Q_SIM[50:], 2, axis=0) ** 2, axis=0)))  # [N, 12]
    jit_r = np.degrees(np.sqrt(np.mean(np.diff(Q_REAL[50:], 2, axis=0) ** 2, axis=0)))  # [12]
    held = 1 if rmse_seg.shape[0] > 1 else 0
    w = max(12, max(len(nm) for nm in names))
    print(f"\nScoreboard {os.path.basename(LOG)}  RMSE deg (leg mean), fit = sweep 1, held = sweep {held + 1}; "
          "d% = held total vs nominal; amplitude ratio / lag error = mean |sim - robot| over the frequencies")
    print(f"  {'set':<{w}}  fit r/h/k          held r/h/k         fit   held   d%    |gain err| r/h/k  "
          "|lag err| ms r/h/k  jitter deg r/h/k")
    print(f"  {'robot':<{w}}  {'':93s}" + "/".join(f"{jit_r[k::3].mean():.3f}" for k in range(3)))
    for e, nm in enumerate(names):
        d = f"{100.0 * (tot[held, e] / tot[held, ref] - 1.0):+5.0f}" if ref is not None else "    -"
        print(f"  {nm:<{w}}  " + "/".join(f"{x:4.2f}" for x in by_type[0, e]) + "   "
              + "/".join(f"{x:4.2f}" for x in by_type[held, e]) + f"   {tot[0, e]:4.2f}  {tot[held, e]:4.2f} {d}   "
              + "/".join(f"{x:.2f}" for x in ge_t[e]) + "     " + "/".join(f"{x:3.0f}" for x in le_t[e])
              + "        " + "/".join(f"{jit[e, k::3].mean():.3f}" for k in range(3)))
    for nm in ("nominal", "best"):
        if nm not in names:
            continue
        e = names.index(nm)
        print(f"--- {nm}: amplitude ratio | lag ms per frequency (leg mean), robot -> sim")
        for k, jt in enumerate(TYPES):
            print(f"  {jt:5s} " + "  ".join(
                f"{fc:g}Hz {g_r[f, k::3].mean():.2f}->{g_s[f, e, k::3].mean():.2f} "
                f"{l_r[f, k::3].mean():3.0f}->{l_s[f, e, k::3].mean():3.0f}" for f, fc in enumerate(FREQS)))
        print("  held RMSE per leg  " + "  ".join(
            f"{jt} " + "/".join(f"{x:.2f}" for x in r[held, e, k::3]) for k, jt in enumerate(TYPES)))


def _amp_check(t_log, seg, plan, q_real, tgt, q_sim, freqs=(0.4, 0.7)):
    """Amplitude ratio at low frequency on both sweeps (different target amplitudes). A gain error gives the same
    ratio on both; a stick band (constant loss in deg) gives a lower ratio on the smaller sweep."""
    names = [st["name"] for st in SETS]
    rows = []
    for sw in range(2):
        gr, _ = _freq_response(t_log, seg, plan, q_real, tgt, sweep=sw, freqs=freqs)
        gs, _ = _freq_response(t_log, seg, plan, q_sim, tgt[:, None, :].repeat(q_sim.shape[1], 1), sweep=sw,
                               freqs=freqs)
        rows.append((gr.mean(0), gs.mean(0)))  # [12], [N, 12]
    amp = [float(plan[sw][0]) for sw in range(2)]
    print(f"\nLow-frequency amplitude ratio ({'/'.join(f'{f:g}' for f in freqs)} Hz mean, leg mean), "
          f"sweep 1 (amp x{amp[0]:g}) | sweep 2 (amp x{amp[1]:g}) per joint type; err = mean |sim - robot|")
    w = max(12, max(len(nm) for nm in names))
    hdr = "  ".join(f"{jt:>4s} sw1  sw2" for jt in TYPES)
    print(f"  {'set':<{w}}  {hdr}   err")
    cells = "  ".join(f"     {rows[0][0][k::3].mean():.2f} {rows[1][0][k::3].mean():.2f}" for k in range(3))
    print(f"  {'robot':<{w}}  {cells}")
    for e, nm in enumerate(names):
        cells = "  ".join(f"     {rows[0][1][e, k::3].mean():.2f} {rows[1][1][e, k::3].mean():.2f}" for k in range(3))
        err = np.mean([abs(rows[sw][1][e, k::3].mean() - rows[sw][0][k::3].mean()) for sw in range(2) for k in range(3)])
        print(f"  {nm:<{w}}  {cells}   {err:.3f}")


if __name__ == "__main__":
    main()
