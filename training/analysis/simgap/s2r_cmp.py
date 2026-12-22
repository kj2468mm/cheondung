"""Sim-to-real check of one policy: robot walking logs against sim logs that replay the same commands.

Usage: python s2r_cmp.py <name> <robot log base>:<sim tag>[,<base>:<tag>...] [--nsim 32]
  robot log = cheondung_pi_rl/logs/<base>.npz, sim log = <Isaac Lab>/scripts/sim_log_<tag>.npz made by
  cheondung_sim_log.py --cmd_log scripts/walkcmd_<..>.npz (same command at every step as the robot run).
The same code measures both sides, per command window (straight walk 0.3-0.6, boost >= 0.9, backward, sideways,
turning, standing; the first 0.5 s in a window is left out; 'moving' = any command):
  leg odometry speed (rl_odo formula, vectorised) and odo / command, body roll / pitch, body rates, joint
  ranges, target - measured error, joint speed, touchdown (descent speed from angle differences, apex, swing time,
  steps per second), drive current (robot, A) against drive torque (sim, N*m; compare ratios between policies).
Sim column = median over the sim robots (p10 .. p90). Joint order FL FR RL RR x roll hip knee.
"""
import contextlib, io, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import cheondung_paths as _cp
sys.path.insert(0, _cp.LOGAN)
sys.path.insert(0, _cp.HERE + "/../../robot/pi")
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
import rl_odo as O

DT = 0.02
NODE2J = {0x20: 0, 0x14: 1, 0x15: 2, 0x21: 3, 0x16: 4, 0x17: 5, 0x18: 6, 0x10: 7, 0x11: 8, 0x19: 9, 0x12: 10, 0x13: 11}  # RL54+
ROLL, HIP, KNEE = [0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]
WINDOWS = ("walk", "boost", "back", "side", "turn", "moving", "stand")


def feet(q):
    out = []
    rot = lambda v, a: (v[0] * np.cos(a) + v[1] * np.sin(a), -v[0] * np.sin(a) + v[1] * np.cos(a))
    for leg in range(4):
        r, h, k = q[..., 3 * leg], q[..., 3 * leg + 1], q[..., 3 * leg + 2]
        a, b, c = rot(O._DA, h), rot(O._GD, h + k), rot(O._FG, h)
        px, pz = a[0] + b[0] + c[0], a[1] + b[1] + c[1]
        y0 = O.PLANE_Y[leg] - O.ROLL_Y[leg]
        out.append(np.stack([O.HIP_X[leg] + px, O.ROLL_Y[leg] + y0 * np.cos(r) - pz * np.sin(r), y0 * np.sin(r) + pz * np.cos(r)], -1))
    return np.stack(out, -2)


def leg_odo(q, w, g):
    """rl_odo.LegOdometry for arrays [T, ..., 12]: (vx, vy), 0.5 s moving average."""
    p = feet(q)
    up = -g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
    h = np.einsum("...lk,...k->...l", p, up)
    dp = np.diff(p, axis=0, prepend=p[:1]) / DT
    v = -(dp + np.cross(w[..., None, :], p))[..., :2]
    st = np.argsort(h, axis=-1)[..., :2]
    v = np.take_along_axis(v, st[..., None], axis=-2).mean(-2)
    n = int(round(O.ODO_WIN_S / DT))
    c = np.cumsum(np.concatenate([np.zeros_like(v[:1]), v]), axis=0)
    out = np.empty_like(v)
    for i in range(len(v)):
        j = max(0, i + 1 - n)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def windows(cmd, mode):
    T = len(cmd)
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    raw = {"walk": (vx >= 0.3) & (vx < 0.7) & (np.abs(vy) <= 0.15) & (np.abs(wz) <= 0.3),
           "boost": (vx >= 0.9) & (np.abs(vy) <= 0.15) & (np.abs(wz) <= 0.3),
           "back": (vx <= -0.3) & (np.abs(wz) <= 0.3),
           "side": (np.abs(vy) >= 0.3) & (np.abs(vx) <= 0.25) & (np.abs(wz) <= 0.3),
           "turn": (np.abs(wz) >= 0.8) & (np.abs(vx) <= 0.15) & (np.abs(vy) <= 0.15),
           "moving": (np.abs(vx) >= 0.25) | (np.abs(vy) >= 0.25) | (np.abs(wz) >= 0.6),
           "stand": (np.abs(cmd).max(1) < 1e-3)}
    out = {}
    for k, m in raw.items():
        m = m & (mode == 0)
        need = 75 if k == "stand" else 25
        held = np.zeros(T, bool); c = 0
        for i in range(T):
            c = c + 1 if m[i] else 0
            held[i] = c >= need
        out[k] = held
    return out


def touch(q, qd, tgt, g, valid, acc):
    P, Pt = V.feet(q), V.feet(tgt)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    h = np.einsum("...lk,...k->...l", P, up); ht = np.einsum("...lk,...k->...l", Pt, up)
    T = len(q)
    for li in range(4):
        s = list(V.STANCE[li]); base = h[:, s].mean(1)
        rel = (h[:, li] - base) * 1000; relt = (ht[:, li] - base) * 1000
        for j in V.touchdowns(rel, valid):
            if j < 14 or j + 3 >= T or not valid[j - 10:j + 1].all():
                continue
            k = j - 1
            while k > 0 and rel[k] > 3:
                k -= 1
            acc["vz"].append(-(np.diff(rel[j - 4:j + 1]) / 1000 / DT).min())
            acc["vz_tgt"].append(-(np.diff(relt[j - 5:j + 1]) / 1000 / DT).min())
            acc["apex"].append(rel[k:j].max()); acc["apex_tgt"].append(relt[k:j].max()); acc["swing"].append((j - k) * DT)


def measure(q, qd, tgt, g, w, cmd, odo, m, load, vtrue=None):
    """One side, one window. load = per-joint-type rms (roll, hip, knee) or None."""
    r = {}
    if m.sum() < 25:
        return None
    r["time s"] = m.sum() * DT
    r["cmd vx"] = cmd[m, 0].mean(); r["cmd vy"] = np.abs(cmd[m, 1]).mean(); r["cmd wz"] = np.abs(cmd[m, 2]).mean()
    r["odo vx"] = odo[m, 0].mean(); r["odo |vy|"] = np.abs(odo[m, 1]).mean()
    if abs(r["cmd vx"]) > 0.1:
        r["odo vx / cmd"] = r["odo vx"] / r["cmd vx"]
    if r["cmd vy"] > 0.1:
        r["odo |vy| / cmd"] = r["odo |vy|"] / r["cmd vy"]
    if vtrue is not None:
        r["true vx (sim only)"] = vtrue[m, 0].mean()
    if np.abs(cmd[m, 0]).max() > 0.2 and np.abs(cmd[m, 1]).max() > 0.2:
        # mixed commands: least-squares slope of the odometry on the command, per axis
        r["slope odo vx on cmd vx"] = float(np.dot(odo[m, 0], cmd[m, 0]) / np.dot(cmd[m, 0], cmd[m, 0]))
        r["slope odo vy on cmd vy"] = float(np.dot(odo[m, 1], cmd[m, 1]) / np.dot(cmd[m, 1], cmd[m, 1]))
    roll = np.degrees(np.arctan2(g[m, 1], -g[m, 2])); pitch = np.degrees(np.arctan2(-g[m, 0], -g[m, 2]))
    r["roll std deg"] = roll.std(); r["pitch std deg"] = pitch.std(); r["pitch mean deg"] = pitch.mean()
    r["|roll| p99 deg"] = np.percentile(np.abs(roll - roll.mean()), 99); r["|pitch| p99 deg"] = np.percentile(np.abs(pitch - pitch.mean()), 99)
    wd = np.degrees(w[m])
    r["rate roll rms deg/s"], r["rate pitch rms deg/s"], r["rate yaw rms deg/s"] = [np.sqrt(np.mean((wd[:, i] - wd[:, i].mean()) ** 2)) for i in range(3)]
    qd_ = np.degrees(q[m]); e = np.degrees(tgt[m] - q[m])
    span = lambda ids: np.mean([np.percentile(qd_[:, j], 95) - np.percentile(qd_[:, j], 5) for j in ids])
    r["hip swing p5-p95 deg"] = span(HIP); r["knee swing p5-p95 deg"] = span(KNEE); r["roll joint swing p5-p95 deg"] = span(ROLL)
    r["roll joint |angle| p95 deg"] = np.mean([np.percentile(np.abs(qd_[:, j]), 95) for j in ROLL])
    for nm, ids in (("roll", ROLL), ("hip", HIP), ("knee", KNEE)):
        r[f"{nm} target error rms deg"] = np.sqrt(np.mean(e[:, ids] ** 2))
    r["joint speed p95 rad/s"] = np.percentile(np.abs(qd[m]), 95)
    up = -g[m] / np.maximum(np.linalg.norm(g[m], axis=-1, keepdims=True), 1e-9)
    hf = np.sort(np.einsum("tlk,tk->tl", feet(q[m]), up), axis=-1)[:, :2].mean(-1)      # two lowest feet, below the base
    r["body height mm (FK, 2 low feet)"] = -np.median(hf) * 1000; r["body height std mm"] = hf.std() * 1000
    r["action step rms deg"] = np.sqrt(np.mean(np.degrees(np.diff(tgt, axis=0))[m[1:]] ** 2))
    if load is not None:
        for nm, x in zip(("roll", "hip", "knee"), load):
            r[f"{nm} drive load rms"] = x
    return r


def main():
    name = sys.argv[1]
    pairs = [p.split(":") for p in sys.argv[2].split(",")]
    nsim = int(sys.argv[sys.argv.index("--nsim") + 1]) if "--nsim" in sys.argv else 32
    R = {k: [] for k in WINDOWS}                  # robot: list of per-log dicts of masked arrays
    S = {k: [[] for _ in range(nsim)] for k in WINDOWS}
    tdR = {k: {x: [] for x in ("vz", "vz_tgt", "apex", "apex_tgt", "swing")} for k in WINDOWS}
    tdS = {k: [{x: [] for x in ("vz", "vz_tgt", "apex", "apex_tgt", "swing")} for _ in range(nsim)] for k in WINDOWS}
    chk = []
    for base, tag in pairs:
        L = np.load(f"{_cp.ROBOT_LOGS}/{base}.npz")
        d = np.load(f"{_cp.ISAAC_SCRIPTS}/sim_log_{tag}.npz")
        T = min(len(L["t"]), d["q"].shape[0])
        cmd = L["cmd"][:T].astype(float).copy(); mode = L["mode"][:T]
        cmd[mode != 0] = 0.0
        assert np.abs(d["cmd"][:T, 0] - cmd).max() < 1e-4, "sim log does not replay this robot log"
        win = windows(cmd, mode)
        # the sim resets every robot at the end of each 20 s episode (step 998 + 1000 k): leave 2 s out on both sides
        bad = ((np.arange(T) - 998) % 1000) < 100
        win = {k: m & ~bad for k, m in win.items()}
        q, qd, tgt, g, w = (L[k][:T].astype(float) for k in ("q", "qd", "tgt", "g", "w"))
        odo = leg_odo(q, w, g)
        mv = np.abs(cmd[:, 0]) > 0.2
        if mv.sum() > 50:
            chk.append(np.abs(odo[mv, 0] - L["odo"][:T][mv, 0]).mean())
        # robot currents: sample -> step
        iq_i = np.clip(np.searchsorted(L["t"][:T], L["iq_t"]), 0, T - 1)
        iq_j = np.array([NODE2J.get(int(n), -1) for n in L["iq_node"]]); iq = L["iq_meas"].astype(float)
        for k in WINDOWS:
            m = win[k]
            sel = m[iq_i]
            load = [np.sqrt(np.mean(iq[sel & np.isin(iq_j, ids)] ** 2)) if (sel & np.isin(iq_j, ids)).sum() > 10 else np.nan for ids in (ROLL, HIP, KNEE)]
            R[k].append((q, qd, tgt, g, w, cmd, odo, m, load))
            touch(q, qd, tgt, g, m, tdR[k])
        for r in range(nsim):
            qs, qds, tgts, gs, ws = (d[key][:T, r].astype(float) for key in ("q_enc", "qd_enc", "tgt", "g", "w"))
            os_ = leg_odo(qs, ws, gs)
            tm = d["tau_m"][:T, r].astype(float)
            for k in WINDOWS:
                m = win[k]
                load = [np.sqrt(np.mean(tm[m][:, ids] ** 2)) if m.sum() else np.nan for ids in (ROLL, HIP, KNEE)]
                S[k][r].append((qs, qds, tgts, gs, ws, cmd, os_, m, load, d["v"][:T, r].astype(float)))
                touch(qs, qds, tgts, gs, m, tdS[k][r])

    def pool(items, has_v):
        if not items:
            return None
        cat = lambda i: np.concatenate([x[i] for x in items])
        m = cat(7)
        if m.sum() < 25:
            return None
        wts = np.array([x[7].sum() for x in items], float)
        load = [np.nansum([x[8][i] ** 2 * n for x, n in zip(items, wts) if n > 0 and np.isfinite(x[8][i])]) / max(wts.sum(), 1) for i in range(3)]
        load = [np.sqrt(v) for v in load]
        return measure(cat(0), cat(1), cat(2), cat(3), cat(4), cat(5), cat(6), m, load, cat(9) if has_v else None)

    def td_stats(a, t):
        if len(a["vz"]) < 6:
            return {}
        return {"touchdown descent m/s": np.median(a["vz"]), "target path descent m/s": np.median(a["vz_tgt"]), "apex mm": np.median(a["apex"]),
                "target apex mm": np.median(a["apex_tgt"]), "swing time s": np.median(a["swing"]), "steps per leg per s": len(a["vz"]) / 4 / t}

    print(f"=== {name}: " + ", ".join(f"{b} <-> {t}" for b, t in pairs))
    if chk:
        print(f"leg odometry check (this code against the Pi's logged odo, moving steps): mean |difference| {np.mean(chk):.3f} m/s")
    for k in WINDOWS:
        rr = pool(R[k], False)
        if rr is None:
            continue
        rr.update(td_stats(tdR[k], rr["time s"]))
        ss = []
        for r in range(nsim):
            x = pool(S[k][r], True)
            x.update(td_stats(tdS[k][r], x["time s"]))
            ss.append(x)
        print(f"\n--- {k}: {rr['time s']:.1f} s, command vx {rr['cmd vx']:.2f} |vy| {rr['cmd vy']:.2f} |wz| {rr['cmd wz']:.2f}")
        print(f"  {'':30s} {'robot':>8s} | {'sim med':>8s} ({'p10':>6s} .. {'p90':>6s}) | robot / sim")
        keys = [x for x in list(ss[0].keys()) + [y for y in rr if y not in ss[0]] if x not in ("time s", "cmd vx", "cmd vy", "cmd wz")]
        for key in keys:
            sv = np.array([x[key] for x in ss if key in x], float)
            a = rr.get(key, np.nan)
            if not len(sv):
                continue
            med, lo, hi = np.median(sv), np.percentile(sv, 10), np.percentile(sv, 90)
            flag = "" if not np.isfinite(a) or (lo <= a <= hi) else ("  <-- outside" if "drive load" not in key else "  (A vs N*m)")
            ratio = a / med if abs(med) > 1e-6 and np.isfinite(a) else np.nan
            print(f"  {key:30s} {a:8.2f} | {med:8.2f} ({lo:6.2f} .. {hi:6.2f}) | {ratio:5.2f}{flag}")


if __name__ == "__main__":
    main()
