"""How robots tip over while climbing stairs (dump of cheondung_stairs_check.py --dump fwd on stairs_up).

Usage: python up_tip_study.py <dump tag> [min level] [max level]
Per tipped robot: time, steps climbed (base rise / step height), pitch (nose up +) and roll at the tip frame and
0.3 / 0.6 s before, pitch rate, front-minus-rear foot height in steps 0.6 s before, base speed. Then summaries:
direction of the tip, stance (front - rear feet in steps) share of time for survivors vs the last second of tippers.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

tag = sys.argv[1]
l0 = int(sys.argv[2]) if len(sys.argv) > 2 else 4
l1 = int(sys.argv[3]) if len(sys.argv) > 3 else 6
d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
pos, g, v, w, lvl, foot = d["pos"], d["g"], d["v"], d["w"], d["level"], d["foot"]
lo, hi, tread, plat = (float(x) for x in d["geom"][0])
dt = float(d["dt"]); T = pos.shape[0]
pitch = np.degrees(np.arctan2(-g[..., 0], -g[..., 2]))  # as rewards.nose_dive: nose down negative
roll = np.degrees(np.arctan2(g[..., 1], -g[..., 2]))
k3, k6 = int(0.3 / dt), int(0.6 / dt)
# foot order FEET_ORDERED: check which are front by the body-frame x at t = 0 (world positions, robots spawn with yaw)
rows, surv_gap, tip_gap = [], [], []
for lv in range(l0, l1 + 1):
    h = lo + (lv + 0.5) / 10 * (hi - lo)
    for i in np.nonzero(lvl == lv)[0]:
        fz = foot[:, i, :, 2]
        gap = (fz[:, :2].mean(1) - fz[:, 2:].mean(1)) / h  # first two feet minus last two, in steps
        up = g[:, i, 2] < -0.5
        if up.all():
            surv_gap.append(gap); continue
        e = int(np.argmin(up))
        a, b = max(e - k3, 0), max(e - k6, 0)
        tip_gap.append(gap[max(e - int(1.0 / dt), 0):e])
        rows.append((h * 100, e * dt, (pos[e, i, 2] - pos[0, i, 2]) / h, pitch[e, i], roll[e, i], pitch[a, i], roll[a, i],
                     pitch[b, i], roll[b, i], np.degrees(w[a:e + 1, i, 1]).mean() if e > a else 0.0, gap[b],
                     np.linalg.norm(v[b, i, :2]), v[b, i, 0]))
rows = np.array(rows)
print(f"=== {tag}: levels {l0}-{l1}, {len(rows)} tipped, {len(surv_gap)} upright to the end")
print("  h cm  t s  steps | pitch roll at tip | -0.3 s | -0.6 s | pitch rate deg/s | feet gap steps -0.6 s | speed vx")
for r in rows:
    print(f"  {r[0]:4.1f} {r[1]:5.1f} {r[2]:5.1f} | {r[3]:6.0f} {r[4]:5.0f} | {r[5]:5.0f} {r[6]:5.0f} | {r[7]:5.0f} {r[8]:5.0f} |"
          f" {r[9]:6.0f} | {r[10]:5.1f} | {r[11]:4.2f} {r[12]:5.2f}")
if len(rows):
    back = np.sum((rows[:, 3] > 45) & (np.abs(rows[:, 4]) < 45)); side = np.sum(np.abs(rows[:, 4]) >= 45)
    fwd = np.sum((rows[:, 3] < -45) & (np.abs(rows[:, 4]) < 45))
    print(f"direction at the tip frame: backward {back}, sideways {side}, forward {fwd}, other {len(rows) - back - side - fwd}")
    print(f"pitch 0.6 s before the tip: median {np.median(rows[:, 7]):.0f}, p10 {np.percentile(rows[:, 7], 10):.0f}, p90 {np.percentile(rows[:, 7], 90):.0f};"
          f" |roll| median {np.median(np.abs(rows[:, 8])):.0f}")
    print(f"steps climbed at the tip: median {np.median(rows[:, 2]):.1f}; time median {np.median(rows[:, 1]):.1f} s")
def share(x):
    x = np.concatenate(x) if len(x) else np.zeros(0)
    return " ".join(f"{np.mean((x >= a) & (x < b)) * 100:4.0f}" for a, b in ((-9, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 9)))
print("time share by |first two feet - last two feet| in steps  <0.5  0.5-1.5  1.5-2.5  >2.5")
print("  upright robots (whole run):", share(surv_gap)); print("  last 1 s before a tip:     ", share(tip_gap))
s = np.concatenate([pitch[:, i] for i in np.nonzero((lvl >= l0) & (lvl <= l1) & (g[..., 2] < -0.5).all(0))[0]]) if len(surv_gap) else np.zeros(1)
print(f"upright robots pitch: median {np.median(s):.0f}, p90 {np.percentile(s, 90):.0f}, p99 {np.percentile(s, 99):.0f}, max {s.max():.0f}")
