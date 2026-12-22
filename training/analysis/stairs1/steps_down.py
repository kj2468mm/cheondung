"""Steps descended over time on a stairs_down dump (cheondung_stairs_check.py --dump fwd).

Usage: python steps_down.py <dump tag> [...]
Per level: robots that are at least 1 / 2 / 3 / 4 / 6 steps down at the end (base height drop / step height >= n - 0.2),
median steps at the end, tipped over, median time from 0.5 steps down to 2.5 steps down (s per 2 steps), forward
speed after the first step (median of the upright robots, m/s), longest stop (|vx| < 0.05 m/s) after the first edge.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

for tag in sys.argv[1:]:
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, g, v, lvl = d["pos"], d["g"], d["v"], d["level"]
    lo, hi, tread, plat = (float(x) for x in d["geom"][0])
    dt = float(d["dt"]); T = pos.shape[0]
    r = np.abs(pos[..., :2]).max(-1)
    print(f"=== {tag} ({T * dt:.0f} s, command {d['cmd'][0][0]:.1f} m/s)")
    print("  h cm   n | >=1 >=2 >=3 >=4 >=6 | med steps | tipped | s per 2 steps | vx on the stairs | longest stop s")
    for lv in range(3, 10):
        h = lo + (lv + 0.5) / 10 * (hi - lo)
        idx = np.nonzero(lvl == lv)[0]
        se, tip, t2, vx, stop = [], [], [], [], []
        for i in idx:
            up = g[:, i, 2] < -0.5
            ok = np.nonzero(up)[0]
            e = ok[-1] if len(ok) else 0
            drop = (pos[0, i, 2] - pos[:e + 1, i, 2]) / h
            se.append(drop[-1]); tip.append((~up).any())
            a = np.nonzero(drop >= 0.5)[0]; b = np.nonzero(drop >= 2.5)[0]
            t2.append((b[0] - a[0]) * dt if len(a) and len(b) else np.nan)
            on = np.nonzero(r[:e + 1, i] > plat / 2)[0]
            if len(on) > 10:
                vv = v[on[0]:e + 1, i, 0]
                vx.append(np.median(vv))
                s = np.abs(vv) < 0.05
                best = cur = 0
                for q in s:
                    cur = cur + 1 if q else 0
                    best = max(best, cur)
                stop.append(best * dt)
        se = np.array(se)
        f = lambda x: f"{np.nanmedian(x):.1f}" if len(x) and np.isfinite(np.array(x, dtype=float)).any() else "  -"
        print(f"  {h * 100:5.1f} {len(idx):3d} | " + " ".join(f"{int(np.sum(se >= n - 0.2)):3d}" for n in (1, 2, 3, 4, 6))
              + f" | {np.median(se):5.1f} | {int(np.sum(tip)):3d} | {f(t2):>5s} | {f(vx):>5s} | {f(stop):>5s}")
