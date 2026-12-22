"""What happens around a "fall" on stairs down (dump from cheondung_stairs_check.py --dump fwd).
Usage: python fall_detail.py <dump tag> [min level]
Splits the robots that were counted as fallen into: base hit only (the body touched something for a moment and the
robot walked on), base hit and stuck, tipped over. Prints the state at the first base hit and what followed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
tag = sys.argv[1]; Lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 5
d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
lo, hi, width, plat = d['geom'][0]
lvl = d['level']; h = lo + (lvl + 0.5) / 10 * (hi - lo)
roll, pitch = angles(d['g'])
r = np.abs(d['pos'][..., :2]).max(-1)                      # distance from the tile centre (max norm) [T, N]
nstep = np.clip(np.ceil((r - plat / 2) / width), 0, None)  # steps below the platform under the base centre
first, bad = fall_step(d)
tip = d['g'][..., 2] > -0.5; hit = d['base_hit'] > 0.5
sel = np.flatnonzero((lvl >= Lmin))
fallen = [i for i in sel if first[i] >= 0]
print(f'=== {tag}: levels {Lmin}-9, {len(sel)} robots, {len(fallen)} counted as fallen')
cat = {'hit, walked on': [], 'hit, stuck': [], 'tipped over': []}
rows = []
for i in fallen:
    k = first[i]
    tipped = tip[k:, i].any()
    hit_time = hit[:, i].sum() * dt
    # progress after the event: distance covered in the rest of the run against the command
    rest = (T - k) * dt
    prog = (r[-1, i] - r[k, i]) / max(0.4 * rest, 1e-6) if rest > 1.0 else np.nan
    v_after = d['v'][min(k + 25, T - 1):, i, 0].mean() if k + 25 < T else np.nan
    if tipped:
        c = 'tipped over'
    elif (not np.isnan(v_after)) and v_after > 0.2:
        c = 'hit, walked on'
    else:
        c = 'hit, stuck'
    cat[c].append(i)
    rows.append((i, lvl[i], k * dt, c, pitch[k, i], roll[k, i], d['pos'][k, i, 2] + nstep[k, i] * h[i], r[k, i], (r[k, i] - plat / 2) / width, hit_time, v_after,
                 d['w'][k, i, 1], d['v'][k, i, 0], d['v'][k, i, 2]))
for c, ids in cat.items():
    print(f'  {c}: {len(ids)}')
print('robot lvl  t s  kind            pitch  roll  base height over the tread under it cm  r m  treads from the platform edge  base-hit time s  fwd speed after  pitch rate  vx  vz')
for row in sorted(rows, key=lambda x: (x[3], x[1])):
    print('%5d %3d %5.2f  %-15s %6.1f %5.1f %6.1f %6.2f %5.2f %6.2f %6.2f %6.2f %5.2f %5.2f' % (row[0], row[1], row[2], row[3], row[4], row[5], row[6] * 100, row[7], row[8], row[9], row[10], row[11], row[12], row[13]))
# reference: robots of the same levels that did not fall: pitch and base height while on the stairs
ok = [i for i in sel if first[i] < 0]
on = (r[:, ok] > plat / 2 + 0.1) & (r[:, ok] < plat / 2 + 4 * width)
hb = d['pos'][:, ok, 2] + nstep[:, ok] * h[ok][None]
print(f'not fallen ({len(ok)}), while on the first 4 treads: pitch mean {pitch[:, ok][on].mean():.1f} p5 {np.percentile(pitch[:, ok][on], 5):.1f} deg, base height over its tread mean {hb[on].mean() * 100:.1f} p5 {np.percentile(hb[on], 5) * 100:.1f} cm, vx mean {d["v"][:, ok, 0][on].mean():.2f}')
