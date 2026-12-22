"""Front feet at the first step edge on stairs down (dump from cheondung_stairs_check.py --dump fwd).
Usage: python edge_gait.py <dump tag> [...]
(a) leg reach limit: largest height of the base centre above a foot seen anywhere in the dump.
(b) per level: the swing of the first front foot that lands below the platform: time in the air, and whether the
    other front foot left the ground before it landed (= no front support), and for how long.
(c) the same quantities on the platform before the edge as the reference."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
for tag in sys.argv[1:]:
    d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
    lo, hi, width, plat = d['geom'][0]
    lvl = d['level']; h = lo + (lvl + 0.5) / 10 * (hi - lo)
    roll, pitch = angles(d['g'])
    first, bad = fall_step(d)
    fc = np.linalg.norm(d['force'], axis=-1) > 1.0
    reach = d['pos'][..., 2][..., None] - d['foot'][..., 2]
    up = ~bad.cumsum(0).astype(bool)                                    # before any event
    print(f'=== {tag}')
    print(f'(a) base centre above the foot centre [cm], robots before any event: front p50 {np.percentile(reach[..., :2][up], 50) * 100:.1f} p99 {np.percentile(reach[..., :2][up], 99) * 100:.1f} '
          f'max {reach[..., :2][up].max() * 100:.1f} | rear p50 {np.percentile(reach[..., 2:][up], 50) * 100:.1f} p99 {np.percentile(reach[..., 2:][up], 99) * 100:.1f} max {reach[..., 2:][up].max() * 100:.1f}')
    print('(b) level step cm  n | first front swing over the edge: air time s p50 p90 | other front foot lifted before it landed % | no-front-support s p50 p90 | pitch at its landing p50 | event %  || platform swing air s p50, no-front s p90')
    for L in range(3, 10):
        air, gap, early, pl, ev, ref_air, ref_gap = [], [], [], [], [], [], []
        for i in np.flatnonzero(lvl == L):
            # foot position along the outward direction: use max norm of the foot xy
            rf = np.abs(d['foot'][:, i, :2, :2]).max(-1)                # [T, 2] front feet distance from centre
            c = fc[:, i, :2]
            # reference: swings fully on the platform (take-off and landing with r < plat/2 - 0.05), t > 1 s
            for f_ in (0, 1):
                off = np.flatnonzero(c[:-1, f_] & ~c[1:, f_]) + 1
                for a in off:
                    on = np.flatnonzero(c[a:, f_])
                    if len(on) == 0:
                        continue
                    b = a + on[0]
                    if a > 50 and rf[b, f_] < plat / 2 - 0.05:
                        ref_air.append((b - a) * dt)
                        ref_gap.append((~c[a:b, 1 - f_]).sum() * dt)
            # first front touchdown beyond the edge
            best = None
            for f_ in (0, 1):
                off = np.flatnonzero(c[:-1, f_] & ~c[1:, f_]) + 1
                for a in off:
                    on = np.flatnonzero(c[a:, f_])
                    b = a + on[0] if len(on) else T - 1
                    if rf[a - 1, f_] < plat / 2 and rf[b, f_] > plat / 2 + 0.01:
                        if best is None or a < best[0]:
                            best = (a, b, f_, len(on) > 0)
                        break
            if best is None:
                continue
            a, b, f_, landed = best
            air.append((b - a) * dt)
            g = (~c[a:b, 1 - f_]).sum() * dt
            gap.append(g); early.append(g > 0.04)
            pl.append(pitch[b, i]); ev.append(first[i] >= 0)
        if air:
            print(f'    {L}  {(lo + (L + 0.5) / 10 * (hi - lo)) * 100:5.1f} {len(air):4d} | {np.percentile(air, 50):.2f} {np.percentile(air, 90):.2f} | {np.mean(early) * 100:4.0f} | '
                  f'{np.percentile(gap, 50):.2f} {np.percentile(gap, 90):.2f} | {np.percentile(pl, 50):6.1f} | {np.mean(ev) * 100:4.0f}  || {np.percentile(ref_air, 50):.2f}, {np.percentile(ref_gap, 90):.2f}')
