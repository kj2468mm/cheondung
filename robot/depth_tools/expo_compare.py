"""D405 depth noise by exposure time and body motion (recordings made with ~/depth/d405_exposure.txt = "compare 4").
python expo_compare.py <rec folder> [<pi log npz>]     without a log: all frames together (robot standing)
Per group: residual of the depth to a plane through the floor (robust sigma), share of cells off by > 1 / 2 cm, cells without a value.
Frames where less than 60 % of the cells lie on that plane (people, furniture close by) are left out."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec_check as RC
pre = RC.pre
R = RC.load(sys.argv[1]); d = R["d405"]; i = R["info"]["cams"]["d405"]; r0 = (pre.H // pre.DECIMATE - pre.OUT_H) // 2
rate = np.zeros(len(d["t_cap"])); cmd = np.zeros(len(rate))
if len(sys.argv) > 2:
    import rec_video as RV
    L = np.load(sys.argv[2]); name, j0 = RV.log_clock(sys.argv[1]); t = d["t_cap"] - j0; tl = L["t"] - L["t"][0]
    print("Pi log of this recording:", name, "| file:", os.path.basename(sys.argv[2]))
    rate = np.interp(t, tl, np.linalg.norm(L["w"], axis=1)); cmd = np.interp(t, tl, np.abs(L["cmd"][:, 0]))
    rate[(t < 0) | (t > tl[-1])] = np.nan
v, u = np.mgrid[0:pre.OUT_H, 0:pre.OUT_W]; k = pre.DECIMATE
X = np.stack([(u - i["cx"] / k) / (i["fx"] / k), (v - (i["cy"] / k - r0)) / (i["fy"] / k), np.ones(u.shape)], -1)
e0 = d["exp"]
if not len(e0): raise SystemExit("this recording has no exposure values (made before v191)")
settled = np.r_[False, e0[1:] == e0[:-1]] & np.r_[e0[:-1] == e0[1:], False]
rows = []
for n in range(len(e0)):
    if not settled[n] or not np.isfinite(rate[n]): continue
    z = d["raw"][n, r0:r0 + pre.OUT_H] * d["scale"]; ok = (z >= pre.RANGE["d405"][0]) & (z <= pre.RANGE["d405"][1])
    if ok.mean() < 0.4: continue
    P, w = X[ok], 1 / z[ok]; g = np.ones(len(w), bool)
    for _ in range(4):
        c = np.linalg.lstsq(P[g], w[g], rcond=None)[0]; e = 1 / np.maximum(P @ c, 0.2) - z[ok]; g = np.abs(e) < 3 * 1.4826 * np.median(np.abs(e)) + 1e-4
    s = 1.4826 * np.median(np.abs(e))
    if (np.abs(e) < 0.03).mean() < 0.6: continue
    rows.append((e0[n] / 1e3, rate[n], cmd[n], 1e3 * s, 100 * (np.abs(e) > .01).mean(), 100 * (np.abs(e) > .02).mean(), 100 * (z[z <= 0].size / z.size)))
r = np.array(rows); print(f"{len(r)} of {len(e0)} frames used")
for a, b, ttl in ((0, .3, "still"), (.3, .8, "slow body motion"), (.8, 1.5, "0.8-1.5 rad/s"), (1.5, 9, "> 1.5 rad/s")):
    for lo, hi, nm in ((0, 6, "short"), (6, 20, "middle"), (20, 99, "long")):
        m = (r[:, 1] >= a) & (r[:, 1] < b) & (r[:, 0] > lo) & (r[:, 0] <= hi)
        if m.sum() >= 8:
            q = r[m]; print(f"  {ttl:17s} {nm:6s} {np.median(q[:, 0]):5.1f} ms  {m.sum():5d} frames  sigma {np.median(q[:, 3]):5.2f} mm (p90 {np.percentile(q[:, 3], 90):5.2f})  > 1 cm {q[:, 4].mean():5.2f} %  > 2 cm {q[:, 5].mean():5.2f} %  no value {q[:, 6].mean():5.2f} %")
