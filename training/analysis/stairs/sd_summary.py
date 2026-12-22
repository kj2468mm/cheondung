"""One line per dump: what the forward stairs-down "falls" on levels 7-9 are, and the first-edge numbers.
Usage: python sd_summary.py <dump tag> [...]   (terrain_dump_<tag>.npz from cheondung_stairs_check.py --dump fwd)
Columns: robots on levels 7-9; events % (tip over or any base hit = what the eval counts as fell); tipped over %;
hit and stuck % (forward speed after the hit < 0.2 m/s); hit and walked on %; first front swing over the edge: air
time p50 / p90 s, other front foot lifted before it landed %, no-front-support p90 s, pitch at its landing p50 deg;
deepest pitch p50 / p5 in the 2 s around the edge; travel ratio (distance / commanded)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
print('tag                    n | events tipped stuck walked-on % | swing air p50 / p90 | other lifted % | no-front p90 s | landing pitch | deepest pitch p50 / p5 | ratio')
for tag in sys.argv[1:]:
    try:
        d = load(tag)
    except FileNotFoundError:
        print(f'{tag:20s} missing'); continue
    dt = float(d['dt']); T, N = d['g'].shape[:2]
    lo, hi, width, plat = d['geom'][0]
    lvl = d['level']; roll, pitch = angles(d['g'])
    r = np.abs(d['pos'][..., :2]).max(-1)
    first, bad = fall_step(d); tip = (d['g'][..., 2] > -0.5)
    fc = np.linalg.norm(d['force'], axis=-1) > 1.0
    sel = np.flatnonzero(lvl >= 7)
    kinds = [0, 0, 0]; air, early, gap, pl, deep = [], [], [], [], []
    for i in sel:
        k = first[i]
        if k >= 0:
            v_after = d['v'][min(k + 25, T - 1):, i, 0].mean() if k + 25 < T else 0.0
            kinds[0 if tip[k:, i].any() else (2 if v_after > 0.2 else 1)] += 1
        rf = np.abs(d['foot'][:, i, :2, :2]).max(-1); c = fc[:, i, :2]; best = None
        for f_ in (0, 1):
            off = np.flatnonzero(c[:-1, f_] & ~c[1:, f_]) + 1
            for a in off:
                on = np.flatnonzero(c[a:, f_]); b = a + on[0] if len(on) else T - 1
                if rf[a - 1, f_] < plat / 2 and rf[b, f_] > plat / 2 + 0.01:
                    if best is None or a < best[0]:
                        best = (a, b, f_)
                    break
        if best:
            a, b, f_ = best; g = (~c[a:b, 1 - f_]).sum() * dt
            air.append((b - a) * dt); gap.append(g); early.append(g > 0.04); pl.append(pitch[b, i])
        cross = np.flatnonzero(r[:, i] > plat / 2)
        if len(cross) and 30 <= cross[0] <= T - 80:
            deep.append(pitch[cross[0] - 25:cross[0] + 75, i].min())
    n = len(sel); ratio = float(np.mean(d['ratio'][sel])) if 'ratio' in d else float('nan')
    print(f'{tag:20s} {n:4d} | {sum(kinds) / n * 100:5.1f} {kinds[0] / n * 100:5.1f} {kinds[1] / n * 100:5.1f} {kinds[2] / n * 100:5.1f} | '
          f'{np.percentile(air, 50):.2f} / {np.percentile(air, 90):.2f} | {np.mean(early) * 100:4.0f} | {np.percentile(gap, 90):.2f} | {np.percentile(pl, 50):6.1f} | '
          f'{np.percentile(deep, 50):6.1f} / {np.percentile(deep, 5):6.1f} | {ratio:.2f}')
