"""What the "fell" count on stairs_up is made of (stairs_up dump of cheondung_stairs_check.py --dump fwd|back).

Usage: python stairs_fall_kind.py <dump tag> [<dump tag> ...]      (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
Per level (step height = level midpoint of 4-20 cm): robots, fallen, first event of the fallen ones
(base hit with the body still upright / tipped over: gravity z > -0.5), body pitch and base rise at that event,
share that tips over afterwards, and the base rise of the robots that did not fall (median, in steps).
Pitch sign: + = nose up.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np


def main():
    for tag in sys.argv[1:]:
        d = np.load(f"{_cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz")
        pos, g, lvl, fell = d["pos"], d["g"], d["level"], d["fell"]
        tip = g[..., 2] > -0.5
        hit = d["base_hit"] > 0.5
        pitch = -np.degrees(np.arcsin(np.clip(g[..., 0], -1, 1)))  # projected gravity x < 0 = nose up
        rise = pos[..., 2] - pos[0, :, 2]
        print(f"=== {tag}: {len(lvl)} robots, {pos.shape[0] * float(d['dt']):.0f} s, direction {d['direction']}")
        print("level step cm |  n fell | first event: base hit / tipped | pitch deg, base rise cm at the event (median)"
              " | later tipped % | not fallen: rise in steps (median)")
        for L in range(10):
            h = 0.04 + 0.16 * (L + 0.5) / 10
            idx = np.flatnonzero(lvl == L)
            f = [i for i in idx if fell[i]]
            nh = nt = 0
            pe, re, later = [], [], []
            for i in f:
                bad = tip[:, i] | hit[:, i]
                if not bad.any():
                    continue
                k = int(np.argmax(bad))
                if hit[k, i] and not tip[k, i]:
                    nh += 1
                else:
                    nt += 1
                pe.append(pitch[k, i])
                re.append(100 * rise[k, i])
                later.append(tip[k:, i].any())
            ok = [i for i in idx if not fell[i]]
            steps = np.median([rise[-1, i] / h for i in ok]) if ok else float("nan")
            pm = f"{np.median(pe):+5.0f} {np.median(re):+6.1f}" if pe else "    -      -"
            lt = f"{100 * np.mean(later):3.0f}" if later else "  -"
            print(f"{L:5d} {h * 100:7.1f} | {len(idx):2d} {len(f):4d} | {nh:3d} / {nt:3d} | {pm} | {lt} | {steps:5.1f}")


if __name__ == "__main__":
    main()
