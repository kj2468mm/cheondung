"""Old / new link masses on stairs: 19 s forward dumps of cheondung_stairs_check.py, pooled over seeds.

Usage: python mass_stairs_cmp.py up|down <old tag,old tag,...> <new tag,new tag,...>   (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
Per step height (levels 3-9): robots with 2+ / 4+ steps done, tipped over, tipped before the 4.8th step (up only: not after the top),
pooled; then the per-seed totals, the peak foot force per robot and the joint torques (joints per leg: roll, hip, knee)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

SIGN = 1.0 if sys.argv[1] == "up" else -1.0
LIM = (16.6, 25.6, 20.5)


def load(tag):
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, up, lvl = d["pos"], d["g"][..., 2] < -0.5, d["level"]
    lo, hi = float(d["geom"][0][0]), float(d["geom"][0][1])
    out = []
    for i in np.nonzero(lvl >= 3)[0]:
        h = lo + (lvl[i] + 0.5) / 10 * (hi - lo)
        ok = np.nonzero(up[:, i])[0]
        e = ok[-1] if len(ok) else 0
        n = SIGN * (pos[e, i, 2] - pos[0, i, 2]) / h
        tip = (~up[:, i]).any()
        out.append((lvl[i], h * 100, n, tip, tip and n < 4.8))
    m = lvl >= 3
    f = np.linalg.norm(d["force"], axis=-1)[:, m].max(axis=(0, 2))
    t = np.abs(d["tau"])[:, m]
    tq = [(np.percentile(t[..., k::3], 99), 100 * np.mean(t[..., k::3] > 0.9 * LIM[k])) for k in range(3)]
    return np.array(out, dtype=float), f, tq


A, B = ([load(t) for t in a.split(",")] for a in sys.argv[2:4])
tip_col = 4 if SIGN > 0 else 3
pa, pb = (np.concatenate([x[0] for x in X]) for X in (A, B))
print("step cm |   n old/new | 2+ steps % old new | 4+ steps % old new | tipped % old new" + (" (on the way up)" if SIGN > 0 else ""))
for lv in list(range(3, 10)) + [None]:
    a, b = (p if lv is None else p[p[:, 0] == lv] for p in (pa, pb))
    s = lambda p, c: 100 * c(p).mean()
    two, four, tip = (lambda p: p[:, 2] >= 1.8), (lambda p: p[:, 2] >= 3.8), (lambda p: p[:, tip_col])
    print(f"{'all' if lv is None else format(a[0, 1], '.1f'):>7s} | {len(a):4d} {len(b):4d}   |" + " |".join(f"     {s(a, c):4.0f} {s(b, c):4.0f}    " for c in (two, four, tip)))
for nm, c in (("4+ steps", lambda p: p[:, 2] >= 3.8), ("tipped", lambda p: p[:, tip_col])):
    x, y = c(pa).mean(), c(pb).mean()
    se = 2 * np.sqrt(x * (1 - x) / len(pa) + y * (1 - y) / len(pb))
    print(f"{nm}: new - old {100 * (y - x):+.1f} points, +- {100 * se:.1f} (2 standard errors); per seed old "
          + "/".join(f"{100 * c(q[0]).mean():.0f}" for q in A) + "  new " + "/".join(f"{100 * c(q[0]).mean():.0f}" for q in B))
for nm, X in (("old", A), ("new", B)):
    f = np.concatenate([x[1] for x in X])
    tq = np.mean([x[2] for x in X], axis=0)
    print(f"load {nm}: peak foot force per robot median {np.median(f):.0f} p95 {np.percentile(f, 95):.0f} max {f.max():.0f} N | torque p99 (share above 90 % of limit) "
          + "  ".join(f"{n} {tq[k][0]:.1f} N*m ({tq[k][1]:.2f} %)" for k, n in enumerate(("roll", "hip", "knee"))))
