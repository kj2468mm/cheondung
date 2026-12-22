"""What happens in the "front pair on step 1, rear pair on the floor" stance of a stairs_up dump.

Usage: python stairs_f1r0.py <dump tag> [min level]
Per level, over the time from the front pair standing on step 1 until the rear pair stands on step 1, the tip-over
or the end: duration, body pitch, how far the front feet and the nose (0.116 m ahead of the front hip axis; hip axis
0.15 m ahead of the base origin) are past the first riser (riser 2 is one tread further), base height above the
floor, rear hip height above step 1, highest rear foot lift [in steps], body contact share, outcome.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

D = np.degrees
tag = sys.argv[1]
lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 0
d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
dt = float(d["dt"])
pos, g, foot = d["pos"], d["g"], d["foot"]
force = np.linalg.norm(d["force"], axis=-1)
T, N = g.shape[:2]
lvl = d["level"]
h0, h1, tread, plat = (float(x) for x in d["geom"][0][:4])
pitch = np.arctan2(-g[..., 0], -g[..., 2])
tip = g[..., 2] > -0.5
loaded = force > 5.0
fz = foot[..., 2] - foot[0][None, ..., 2]
hit = d["base_hit"] > 0.5
print(f"=== {tag}: tread {tread:.2f} m, platform {plat:.1f} m (riser 1 at {plat / 2:.2f} m from the centre)")
print("lv  h cm | n in stance | time s | pitch med / max deg | front feet past riser 1 cm | nose past riser 1 cm (riser 2 at"
      f" {tread * 100:.0f}) | base z cm | rear hip above step 1 cm | rear foot lift max steps | body hit % | -> R1 / tip / stay")
for L in range(lmin, 10):
    idx = np.flatnonzero(lvl == L)
    h = h0 + (h1 - h0) * (L + 0.5) / 10
    rows, out = [], [0, 0, 0]
    for i in idx:
        ke = int(tip[:, i].argmax()) if tip[:, i].any() else T
        f1 = np.flatnonzero(loaded[:ke, i, 0] & loaded[:ke, i, 1] & (fz[:ke, i, :2].min(1) > 0.6 * h))
        if len(f1) == 0:
            continue
        t0 = f1[0]
        r1 = np.flatnonzero(loaded[t0:ke, i, 2] & loaded[t0:ke, i, 3] & (fz[t0:ke, i, 2:].min(1) > 0.6 * h))
        t1 = t0 + r1[0] if len(r1) else ke
        out[0 if len(r1) else (1 if ke < T else 2)] += 1
        if t1 - t0 < 3:
            continue
        # heading = direction from the start to the front feet at t0
        u = foot[t0, i, :2, :2].mean(0) - pos[0, i, :2]
        u /= np.linalg.norm(u)
        s = slice(t0, t1)
        c = (pos[0, i, :2] @ u)
        ff = foot[s, i, :2, :2].mean(1) @ u - c - plat / 2
        th = pitch[s, i]
        hipf = pos[s, i, :2] @ u - c + 0.15 * np.cos(th)
        nose = hipf + 0.116 * np.cos(th) - plat / 2
        bz = pos[s, i, 2] - foot[0, i, :, 2].mean()
        rh = bz - 0.15 * np.sin(th) - h
        rows.append(((t1 - t0) * dt, D(np.median(th)), D(th.max()), 100 * np.median(ff), 100 * np.median(nose),
                     100 * nose.max(), 100 * np.median(bz), 100 * np.median(rh), fz[s, i, 2:].max() / h,
                     100 * hit[s, i].mean()))
    if not rows:
        print(f"{L:2d} {h * 100:5.1f} | none reached the stance")
        continue
    r = np.median(np.array(rows), axis=0)
    print(f"{L:2d} {h * 100:5.1f} | {len(rows):2d} | {r[0]:4.1f} | {r[1]:+4.0f} / {r[2]:+4.0f} | {r[3]:5.1f} | {r[4]:5.1f} (max {r[5]:5.1f})"
          f" | {r[6]:5.1f} | {r[7]:+5.1f} | {r[8]:4.2f} | {r[9]:4.1f} | {out[0]} / {out[1]} / {out[2]}")
