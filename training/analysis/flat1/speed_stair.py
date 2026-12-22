"""True forward speed per command level of speed-stair sim logs (walkcmd_speedstair.npz replays).
Usage (<Isaac Lab>): uv run --no-sync python speed_stair.py SPD_29600 [SPD_flat1_32199 ...]
Per level: the plateau of the 4 s forward segment (0.5 s after the command arrived, at most the last 2 s), without the
2 s after an episode reset (step 998 + 1000 k). Median over the robots (p10..p90)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np

DT = 0.02
LEVELS = (0.5, 1.0, 1.25, 1.5, 1.75, 2.0)
BLOCK = 11.5
resets = [(998 + 1000 * k) * DT for k in range(5)]


def window(k, vx):
    t0 = BLOCK * k + 2.0
    a, b = max(t0 + vx / 1.0 + 0.5, t0 + 2.0), t0 + 4.0
    idx = np.arange(int(round(a / DT)), int(round(b / DT)))
    t = idx * DT
    keep = np.ones(len(idx), bool)
    for r in resets:
        keep &= ~((t >= r - 0.02) & (t < r + 2.0))
    return idx[keep]


for tag in sys.argv[1:]:
    d = np.load(_cp.ISAACLAB + "/scripts/sim_log_%s.npz" % tag)
    print("== %s (%d robots)" % (tag, d["v"].shape[1]))
    print("  cmd   n   true vx m/s (p10..p90)   vx/cmd   roll rate  pitch rate deg/s   pitch deg   tipped")
    for k, vx in enumerate(LEVELS):
        i = window(k, vx)
        v = d["v"][i, :, 0].mean(0)
        w = np.degrees(d["w"][i])
        g = d["g"][i]
        pitch = np.degrees(np.arcsin(np.clip(g[:, :, 0], -1, 1))).mean(0)      # > 0 nose down (g_x > 0)
        tipped = (g[:, :, 2] > -0.5).any(0).mean() * 100
        print("  %4.2f %3d   %5.2f (%5.2f..%5.2f)      %4.2f     %5.1f      %5.1f        %5.1f     %3.0f %%" % (
            vx, len(i), np.median(v), np.percentile(v, 10), np.percentile(v, 90), np.median(v) / vx,
            np.median(np.sqrt((w[:, :, 0] ** 2).mean(0))), np.median(np.sqrt((w[:, :, 1] ** 2).mean(0))), np.median(pitch), tipped))
