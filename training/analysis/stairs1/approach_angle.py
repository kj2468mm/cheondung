"""Does the approach angle to the stairs matter? (cheondung_stairs_check.py --dump fwd dumps of stairs_up / stairs_down)

The eval spawns every robot at the tile centre with a random yaw, so the forward robots meet the pyramid stairs at
every angle between square on (0 deg) and towards a corner (45 deg). Per robot: approach angle = angle between its
travel direction (start -> last position before leaving the platform, or the end) and the normal of the stair face it
walks to; treads = how many treads past the platform edge the base centre is at the end (max norm, tread from the
dump geometry); tipped = the dump's tip-over flag.

Usage: python approach_angle.py <min level> <max level> <dump tag> [<dump tag> ...]   (robots of the tags are pooled)
Prints per angle bin: robots, tipped %, treads median / mean, share with >= 1.5 and >= 2.5 treads, and the body
pitch median at the end; plus the same split by level for the two outer bins.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

BINS = ((0, 10), (10, 20), (20, 30), (30, 38), (38, 45.01))


def load(tag):
    d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
    pos, g = d["pos"], d["g"]
    lo, hi, tread, plat = (float(v) for v in d["geom"][0])
    half = plat / 2.0
    T, N = pos.shape[:2]
    r = np.abs(pos[..., :2]).max(-1)  # [T, N] max norm from the tile centre
    out = []
    for i in range(N):
        on = np.nonzero(r[:, i] < half)[0]
        k = on[-1] if len(on) else 0  # last step on the platform
        k = max(k, 10)
        dxy = pos[k, i, :2] - pos[0, i, :2]
        if np.linalg.norm(dxy) < 0.15:
            continue  # did not walk
        a, b = abs(dxy[0]), abs(dxy[1])
        ang = np.degrees(np.arctan2(min(a, b), max(a, b)))
        # last upright step (before a tip-over) for the reached distance
        up = np.nonzero(g[:, i, 2] < -0.5)[0]
        e = up[-1] if len(up) else T - 1
        treads = (r[:e + 1, i].max() - half) / tread
        pitch = np.degrees(np.arctan2(-g[e, i, 0], -g[e, i, 2]))
        out.append((int(d["level"][i]), ang, treads, bool(d["tipped"][i]), pitch, float(d["touch_s"][i])))
    h = [lo + (lv + 0.5) / 10 * (hi - lo) for lv in range(10)]
    return out, h, tread


def line(rows):
    n = len(rows)
    if n == 0:
        return "   0"
    tr = np.array([r[2] for r in rows])
    tip = np.mean([r[3] for r in rows]) * 100
    return (f"{n:4d} | tipped {tip:5.1f} % | treads med {np.median(tr):4.1f} mean {tr.mean():4.1f} | "
            f">=1.5: {np.mean(tr >= 1.5) * 100:5.1f} %  >=2.5: {np.mean(tr >= 2.5) * 100:5.1f} % | "
            f"touch {np.mean([r[5] for r in rows]):4.2f} s")


def main():
    lmin, lmax = int(sys.argv[1]), int(sys.argv[2])
    rows, h, tread = [], None, None
    for tag in sys.argv[3:]:
        o, h, tread = load(tag)
        rows += o
    rows = [r for r in rows if lmin <= r[0] <= lmax]
    print(f"=== {' + '.join(sys.argv[3:])}: levels {lmin}-{lmax} (steps {h[lmin] * 100:.1f}-{h[lmax] * 100:.1f} cm), "
          f"tread {tread:.2f} m, {len(rows)} robots")
    print("angle to the face normal")
    for a0, a1 in BINS:
        print(f"  {a0:4.0f}-{a1:4.0f} deg  " + line([r for r in rows if a0 <= r[1] < a1]))
    print("by level, square on (< 15 deg) | oblique (20-38 deg)")
    for lv in range(lmin, lmax + 1):
        sq = [r for r in rows if r[0] == lv and r[1] < 15]
        ob = [r for r in rows if r[0] == lv and 20 <= r[1] < 38]
        print(f"  lv {lv} {h[lv] * 100:5.1f} cm  sq " + line(sq))
        print(f"  {'':15s}  ob " + line(ob))


if __name__ == "__main__":
    main()
