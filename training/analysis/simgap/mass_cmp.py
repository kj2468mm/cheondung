"""Two sim logs of one policy (same seed, same commands, e.g. old / new link masses) against robot logs of that policy.

Usage: python mass_cmp.py <sim tag A> <sim tag B> [robot log,robot log ...]      (<Isaac Lab>/scripts/sim_log_<tag>.npz)
Per command segment (steady part, from 1.5 s after the command is reached): body rate rms roll / pitch / yaw, |roll| p99, v / cmd,
worst tilt, touchdown descent speed (gapdiag: angle differences, mean of the 4 legs' medians), joint torque p99 per type (sim only).
Values = mean over the robots; B - A = mean paired difference +- 2 standard errors (robot i has the same random draws in A and B).
Robot columns: commands 0.45-0.70 m/s and, if present, 0.9-1.1 m/s straight; its speed is leg odometry, not the true speed.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import contextlib
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "logan"), os.path.join(HERE, "..")]
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    import gapdiag as G
    from anlib import load
SCR = _cp.ISAACLAB + "/scripts"
SEG = {"fwd 0.46": (0, 0.46), "back 0.46": (0, -0.46), "fwd 1.0": (0, 1.0), "back 1.0": (0, -1.0), "side 0.4": (1, 0.4), "turn 1.6": (2, 1.6)}
ROWS = ["rate roll", "rate pitch", "rate yaw", "|roll| p99", "v/cmd", "worst tilt", "descent", "tq roll p99", "tq hip p99", "tq knee p99"]


def metrics(w, g, v, cmd, idx, ax, tau=None):
    up = g[idx] / np.linalg.norm(g[idx], axis=-1, keepdims=True)
    r = {"rate roll": np.sqrt((w[idx, 0] ** 2).mean()), "rate pitch": np.sqrt((w[idx, 1] ** 2).mean()),
         "rate yaw": np.sqrt(((w[idx, 2] - (cmd[idx, 2] if ax == 2 else 0)) ** 2).mean()),
         "|roll| p99": np.percentile(np.abs(np.degrees(np.arctan2(up[:, 1], -up[:, 2]))), 99),
         "worst tilt": np.degrees(np.arccos(np.clip(-up[:, 2], -1, 1))).max()}
    if v is not None:
        r["v/cmd"] = (v[idx] / cmd[idx, ax]).mean()
    if tau is not None:
        t = np.abs(tau[idx])
        for k, n in enumerate(("roll", "hip", "knee")):
            r[f"tq {n} p99"] = np.percentile(t[:, k::3], 99)
    return r


def descent(q, qd, tgt, g, valid):
    acc = G.new()
    G.run(q, qd, tgt, g, valid, acc)
    m = [np.median(acc[li]["vz_fd"]) if len(acc[li]["vz_fd"]) >= 3 else np.nan for li in range(4)]
    return float(np.mean(m))


def sim(tag):
    d = {k: v for k, v in np.load(f"{SCR}/sim_log_{tag}.npz").items()}
    N = d["q"].shape[1]
    out = {}
    tilt = np.degrees(np.arccos(np.clip(-d["g"][..., 2] / np.linalg.norm(d["g"], axis=-1), -1, 1)))
    fell = (tilt > 60).any(0)
    for name, (ax, val) in SEG.items():
        on = np.abs(d["cmd"][:, 0, ax] - val) < 0.01
        c, held = 0, np.zeros(len(on), bool)
        for i in range(len(on)):
            c = c + 1 if on[i] else 0
            held[i] = c >= 75
        idx = np.where(held)[0]
        res = []
        for r in range(N):
            sp = d["w"][:, r, 2] if ax == 2 else d["v"][:, r, ax]
            m = metrics(d["w"][:, r], d["g"][:, r], sp, d["cmd"][:, r], idx, ax, d["tau"][:, r])
            if ax == 0:
                m["descent"] = descent(d["q_enc"][:, r], d["qd"][:, r], d["tgt"][:, r], d["g"][:, r], held)
            res.append([m.get(k, np.nan) for k in ROWS])
        out[name] = np.array(res)
    return out, fell


def robot(base, lo, hi):
    with contextlib.redirect_stdout(io.StringIO()):
        L, _ = load(base)
    cmd = L["cmd"]
    c, st = 0, np.ones(len(cmd), bool)
    for i in range(1, len(cmd)):
        c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0
        st[i] = c >= 25
    ok = st & (L["mode"] == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= lo) & (cmd[:, 0] < hi)
    idx = np.where(ok)[0]
    if len(idx) < 250:
        return None
    m = metrics(L["w"], L["g"], L["odo"][:, 0] if "odo" in L else None, cmd, idx, 0)
    m["descent"] = descent(L["q"], L["qd"], L["tgt"], L["g"], ok)
    return [m.get(k, np.nan) for k in ROWS], len(idx) * 0.02


def main():
    a, b = ARGS[:2]
    logs = ARGS[2].split(",") if len(ARGS) > 2 else []
    A, fa = sim(a)
    B, fb = sim(b)
    print(f"A = {a}   B = {b}   robots {len(fa)}   tipped over 60 deg in the whole run: A {fa.sum()}  B {fb.sum()}")
    keep = ~(fa | fb)
    rob = {"fwd 0.46": [(x[-15:], robot(x, 0.45, 0.70)) for x in logs], "fwd 1.0": [(x[-15:], robot(x, 0.9, 1.1)) for x in logs]}
    for name in SEG:
        R = [(n, r) for n, r in rob.get(name, []) if r]
        print(f"\n{name} m/s" + ("" if not R else "      robot: " + "  ".join(f"{n} ({r[1]:.0f} s)" for n, r in R)))
        for k, row in enumerate(ROWS):
            xa, xb = A[name][keep, k], B[name][keep, k]
            if np.isnan(xa).all():
                continue
            d = xb - xa
            se = 2 * np.nanstd(d) / np.sqrt(np.sum(~np.isnan(d)))
            line = f"  {row:12s} A {np.nanmean(xa):6.2f}  B {np.nanmean(xb):6.2f}   B-A {np.nanmean(d):+6.3f} +- {se:.3f}"
            if R:
                line += "   robot " + "  ".join(f"{r[0][k]:6.2f}" for _, r in R)
            print(line)


main()
