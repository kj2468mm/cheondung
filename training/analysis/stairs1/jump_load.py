"""Manoeuvre and hardware load of the forward robots in a cheondung_stairs_check.py dump (stairs_up or climb_up).

Usage: python jump_load.py <dump tag> [min level] [h0 cm h1 cm]      (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
Per level (step / ledge height = level midpoint of the tile's height range stored in the dump):
  rise      base height gained at the end [cm] (median, best) and, on stairs, the same in steps
  top       share of robots with all four feet on a higher level at the end (>= 0.6 step above the start)
  air4      share of the time with no foot loaded (flight) [%] and the longest single flight [s] (median, max)
  frontair  longest time both front feet are unloaded together [s] (median) = rearing / front hop
  vz        highest upward base speed [m/s] (median, max)
  pitch     most nose-up / most nose-down body pitch [deg] (median of the robots)
  tip       tipped over [%], touch = mean body contact time [s]
Load, all robots of levels >= min level, whole run:
  foot force peak per robot [N] and as a multiple of the weight (11.1 kg -> 109 N), share of steps above 220 N
  joint torque |tau| p95 / p99.9 / max against the limits, share above 90 % of the limit
  joint speed |qd| p95 / p99.9 / max against the no-load speed
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

D = np.degrees
EFFORT = {"roll": 16.6, "hip": 25.6, "knee": 20.5}
NO_LOAD = {"roll": 23.2, "hip": 15.1, "knee": 18.9}
WEIGHT = 11.1 * 9.81


def run_max(b):
    """longest run of True along axis 0 for every column of b [T, N] -> [N] (in steps)."""
    best = np.zeros(b.shape[1], dtype=int)
    cur = np.zeros(b.shape[1], dtype=int)
    for row in b:
        cur = np.where(row, cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def main():
    tag = sys.argv[1]
    lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    dt = float(d["dt"])
    pos, g, qd, tau = d["pos"], d["g"], d["qd"], d["tau"]
    foot = d["foot"]
    force = np.linalg.norm(d["force"], axis=-1)  # [T, N, 4]
    T, N = g.shape[:2]
    lvl = d["level"]
    name = str(d["terrains"][0])
    h0, h1 = (float(x) for x in d["geom"][0][:2])
    if len(sys.argv) > 4:  # ledge tiles store no height range in the dump: give it in cm
        h0, h1 = float(sys.argv[3]) / 100, float(sys.argv[4]) / 100
    stairs = "stairs" in name
    pitch = D(np.arctan2(-g[..., 0], -g[..., 2]))  # + = nose up
    tip = g[..., 2] > -0.5
    hit = d["base_hit"] > 0.5
    z0 = pos[0, :, 2]
    loaded = force > 5.0
    vz = np.gradient(pos[..., 2], dt, axis=0)
    print(f"=== {tag}: {name}, {N} robots, {T * dt:.0f} s, command {d['cmd'][0]}, height range {h0 * 100:.0f}-{h1 * 100:.0f} cm")
    print("lv  h cm  n | rise cm med / best" + (" (steps)" if stairs else "") + " | top % | air4 % time, longest s med / max |"
          " frontair s | vz up m/s med / max | pitch up / down deg | tip % | touch s")
    for L in range(lmin, 10):
        idx = np.flatnonzero(lvl == L)
        if len(idx) == 0:
            continue
        h = h0 + (h1 - h0) * (L + 0.5) / 10
        ke = np.array([(tip[:, i].argmax() if tip[:, i].any() else T) for i in idx])
        rise = np.array([pos[max(k - 25, 0):k, i, 2].mean() - z0[i] if k > 0 else 0.0 for i, k in zip(idx, ke)])
        fz_end = foot[-1, idx, :, 2]
        top = (fz_end > 0.6 * h).all(1) & ~tip[-1, idx]
        air4 = ~loaded[:, idx].any(-1)  # [T, n]
        air_share = 100 * air4.mean(0)
        air_long = run_max(air4) * dt
        fa = run_max(~loaded[:, idx, 0] & ~loaded[:, idx, 1]) * dt
        vzm = vz[:, idx].max(0)
        pu, pd = pitch[:, idx].max(0), pitch[:, idx].min(0)
        steps_txt = f" ({np.median(rise) / h:4.1f} / {rise.max() / h:4.1f})" if stairs else ""
        print(f"{L:2d} {h * 100:5.1f} {len(idx):2d} | {100 * np.median(rise):5.1f} / {100 * rise.max():5.1f}{steps_txt} |"
              f" {100 * top.mean():4.0f} | {np.median(air_share):4.1f}  {np.median(air_long):.2f} / {air_long.max():.2f} |"
              f" {np.median(fa):.2f} | {np.median(vzm):.2f} / {vzm.max():.2f} | {np.median(pu):+4.0f} / {np.median(pd):+4.0f} |"
              f" {100 * tip[:, idx].any(0).mean():3.0f} | {(hit[:, idx].sum(0) * dt).mean():.2f}")

    sel = np.flatnonzero(lvl >= lmin)
    f = force[:, sel]
    peak = f.max(axis=(0, 2))
    print()
    print(f"Load, levels >= {lmin} ({len(sel)} robots):")
    print(f"  foot force peak per robot: median {np.median(peak):.0f} N ({np.median(peak) / WEIGHT:.1f} x weight),"
          f" p95 {np.percentile(peak, 95):.0f} N, max {peak.max():.0f} N ({peak.max() / WEIGHT:.1f} x);"
          f" loaded steps above 220 N: {100 * np.mean(f[f > 5.0] > 220.0):.2f} %")
    for jn, jo in (("roll", 0), ("hip", 1), ("knee", 2)):
        cols = [3 * j + jo for j in range(4)]
        t = np.abs(tau[:, sel][:, :, cols]).ravel()
        s = np.abs(qd[:, sel][:, :, cols]).ravel()
        print(f"  {jn:4s} torque p95 {np.percentile(t, 95):5.1f}  p99.9 {np.percentile(t, 99.9):5.1f}  max {t.max():5.1f} N*m"
              f" (limit {EFFORT[jn]}; above 90 %: {100 * np.mean(t > 0.9 * EFFORT[jn]):.2f} % of steps) |"
              f" speed p95 {np.percentile(s, 95):5.1f}  p99.9 {np.percentile(s, 99.9):5.1f}  max {s.max():5.1f} rad/s"
              f" (no-load {NO_LOAD[jn]})")
    for half, legs in (("front", (0, 1)), ("rear", (2, 3))):
        for jn, jo in (("hip", 1), ("knee", 2)):
            cols = [3 * j + jo for j in legs]
            t = np.abs(tau[:, sel][:, :, cols]).ravel()
            print(f"  {half:5s} {jn:4s} torque p95 {np.percentile(t, 95):5.1f}, above 90 % of the limit {100 * np.mean(t > 0.9 * EFFORT[jn]):.2f} %")


if __name__ == "__main__":
    main()
