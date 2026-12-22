"""In which stance do the robots tip over or get stuck on the staircase (stairs_up dump of cheondung_stairs_check.py)?

Usage: python stairs_stance.py <dump tag> [min level]      (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
Feet order FL FR RL RR. Level of a body end = step number its loaded feet stand on (foot height above its start
height / step height, rounded; held while the feet are in the air).
Per level:
  seq       most common order of "end reaches a new step" events (F1 = front pair on step 1, R1 = rear pair on step 1)
  split     share of the upright time spent with the front end 0 / 1 / 2 / 3+ steps above the rear end
  tip at    stance (front level - rear level) in the last 0.3 s before the tip-over, counts
  pitch     median nose-up pitch [deg] in the split-1 and split-2 stances
  crouch    median base height above the mean loaded foot height [cm] in the split-1 stance (standing = 24.5)
  reach     median fore-aft distance front feet - rear feet in the split-1 stance [cm] (wheelbase 30)
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
from collections import Counter

import numpy as np

D = np.degrees


def main():
    tag = sys.argv[1]
    lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    dt = float(d["dt"])
    pos, g, foot = d["pos"], d["g"], d["foot"]
    force = np.linalg.norm(d["force"], axis=-1)
    T, N = g.shape[:2]
    lvl = d["level"]
    h0, h1, tread = (float(x) for x in d["geom"][0][:3])
    pitch = D(np.arctan2(-g[..., 0], -g[..., 2]))
    tip = g[..., 2] > -0.5
    loaded = force > 5.0
    fz = foot[..., 2] - foot[0][None, ..., 2]  # [T, N, 4]
    print(f"=== {tag}: {N} robots, {T * dt:.0f} s, tread {tread:.2f} m, command {d['cmd'][0]}")
    for L in range(lmin, 10):
        idx = np.flatnonzero(lvl == L)
        if len(idx) == 0:
            continue
        h = h0 + (h1 - h0) * (L + 0.5) / 10
        seqs, tips = Counter(), Counter()
        split_t = np.zeros(4)
        p1, p2, crouch, reach = [], [], [], []
        for i in idx:
            ke = int(tip[:, i].argmax()) if tip[:, i].any() else T
            lev = np.zeros((T, 2), dtype=int)
            cur = [0, 0]
            ev = []
            for t in range(ke):
                for e, legs in enumerate(((0, 1), (2, 3))):
                    on = [k for k in legs if loaded[t, i, k]]
                    if len(on) == 2:  # both feet of the end loaded: its level = the lower foot
                        n = int(np.floor(min(fz[t, i, k] for k in on) / h + 0.4))
                        if n > cur[e]:
                            ev.append(("F", "R")[e] + str(n))
                        cur[e] = max(n, 0) if n != cur[e] else cur[e]
                lev[t] = cur
            seqs[" ".join(ev[:6]) or "-"] += 1
            sp = np.clip(lev[:ke, 0] - lev[:ke, 1], 0, 3)
            for s in range(4):
                split_t[s] += (sp == s).sum()
            if ke < T:
                k0 = max(ke - int(0.3 / dt), 0)
                tips[f"F{lev[k0, 0]} R{lev[k0, 1]}"] += 1
            # heading from the travel direction of the run
            dxy = pos[max(ke - 1, 0), i, :2] - pos[0, i, :2]
            n = np.linalg.norm(dxy)
            u = dxy / n if n > 0.05 else np.array([1.0, 0.0])
            for t in range(0, ke, 5):
                if not loaded[t, i].all():
                    continue
                s = lev[t, 0] - lev[t, 1]
                if s == 1:
                    p1.append(pitch[t, i])
                    crouch.append(pos[t, i, 2] - foot[t, i, :, 2].mean())
                    f = foot[t, i, :2, :2].mean(0) @ u
                    r = foot[t, i, 2:, :2].mean(0) @ u
                    reach.append(f - r)
                elif s == 2:
                    p2.append(pitch[t, i])
        tot = max(split_t.sum(), 1)
        med = lambda x, k=1.0: f"{k * np.median(x):5.1f}" if len(x) else "    -"
        print(f"lv {L} {h * 100:4.1f} cm n {len(idx)} | split 0/1/2/3+ {100 * split_t[0] / tot:3.0f} {100 * split_t[1] / tot:3.0f}"
              f" {100 * split_t[2] / tot:3.0f} {100 * split_t[3] / tot:3.0f} % | pitch split1 {med(p1)} split2 {med(p2)} |"
              f" crouch {med(crouch, 100)} cm reach {med(reach, 100)} cm")
        print("      tip at: " + ", ".join(f"{k} x{v}" for k, v in tips.most_common(6)))
        print("      seq   : " + " | ".join(f"{k} x{v}" for k, v in seqs.most_common(5)))


if __name__ == "__main__":
    main()
