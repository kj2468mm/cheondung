import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
for tag in sys.argv[1:]:
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, g, lvl = d["pos"], d["g"], d["level"]
    lo, hi, tread, plat = (float(v) for v in d["geom"][0])
    dt = float(d["dt"]); T = pos.shape[0]
    print(f"=== {tag}  ({T*dt:.0f} s)")
    for lv in (3, 4, 5, 6):
        h = lo + (lv + 0.5) / 10 * (hi - lo)
        idx = np.nonzero(lvl == lv)[0]
        z = pos[:, idx, 2]
        up = g[:, idx, 2] < -0.5
        steps_end, steps_max, tip, t2 = [], [], [], []
        for j in range(len(idx)):
            ok = np.nonzero(up[:, j])[0]
            e = ok[-1] if len(ok) else 0
            tipped = (~up[:, j]).any()
            rise = (z[:e + 1, j] - z[0, j]) / h
            steps_end.append(rise[-1]); steps_max.append(rise.max()); tip.append(tipped)
            k = np.nonzero(rise >= 1.8)[0]
            t2.append(k[0] * dt if len(k) else np.nan)
        s = np.array(steps_end); tip = np.array(tip); t2 = np.array(t2)
        # climbing rate in the second half for upright robots
        print(f" {h*100:5.1f} cm n {len(idx)} | steps at the end med {np.median(s):.1f} | >=1: {np.sum(s>=0.8)} >=2: {np.sum(s>=1.8)} >=3: {np.sum(s>=2.8)} >=4: {np.sum(s>=3.8)} | tipped {tip.sum()} "
              f"(of them after >=2 steps: {np.sum(tip & (np.array(steps_max)>=1.8))}) | time to 2 steps med {np.nanmedian(t2) if np.isfinite(t2).any() else float('nan'):.1f} s")
