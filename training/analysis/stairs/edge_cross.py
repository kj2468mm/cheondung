"""The first step edge on stairs down: what the robots do in the second around it, by outcome and by policy.
Usage: python edge_cross.py <dump tag> [...] [L=7]   (levels L..9; dumps from cheondung_stairs_check.py --dump fwd)
Time 0 = the base centre passes the platform edge. Per group (no event / body hit / tipped over later) medians of:
forward speed before the edge, deepest nose-down pitch and fastest nose-down rate in -0.5..+1.5 s, lowest base
height over the tread under it, longest time without any front foot on the ground, how far below the base the
front feet reach (leg stretch), and the mean time course of pitch."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
args = [a for a in sys.argv[1:] if not a.startswith('L=')]
Lmin = int([a for a in sys.argv[1:] if a.startswith('L=')][0][2:]) if any(a.startswith('L=') for a in sys.argv[1:]) else 7
for tag in args:
    d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
    lo, hi, width, plat = d['geom'][0]
    lvl = d['level']; h = lo + (lvl + 0.5) / 10 * (hi - lo)
    roll, pitch = angles(d['g'])
    r = np.abs(d['pos'][..., :2]).max(-1)
    nstep = np.clip(np.ceil((r - plat / 2) / width), 0, None)
    hb = d['pos'][..., 2] + nstep * h[None]
    first, bad = fall_step(d); tip = (d['g'][..., 2] > -0.5).any(0)
    fc = np.linalg.norm(d['force'], axis=-1) > 1.0                     # [T, N, 4] foot contact
    reach = d['pos'][..., 2][..., None] - d['foot'][..., 2]             # base centre height above each foot centre
    groups = {'no event': [], 'body hit': [], 'tipped over': []}
    stats = {}
    for i in np.flatnonzero(lvl >= Lmin):
        cross = np.flatnonzero(r[:, i] > plat / 2)
        if len(cross) == 0 or cross[0] < 30 or cross[0] > T - 80:
            continue
        k = cross[0]; a, b = k - 25, k + 75
        g = 'tipped over' if tip[i] else ('body hit' if first[i] >= 0 else 'no event')
        groups[g].append(i)
        nofront = ~(fc[a:b, i, 0] | fc[a:b, i, 1]); run = best = 0
        for x in nofront:
            run = run + 1 if x else 0; best = max(best, run)
        stats[i] = (d['v'][k - 50:k - 10, i, 0].mean(), pitch[a:b, i].min(), d['w'][a:b, i, 1].max(), hb[a:b, i].min() * 100,
                    best * dt, reach[a:b, i, :2].max() * 100, pitch[a - 25:b, i], (first[i] - k) * dt if first[i] >= 0 else np.nan,
                    d['v'][a:b, i, 2].min(), reach[k - 50:k - 10, i, :2].mean() * 100, pitch[k - 50:k - 10, i].mean())
    print(f'=== {tag}: levels {Lmin}-9 (steps {(lo + (Lmin + 0.5) / 10 * (hi - lo)) * 100:.1f}-{(lo + 0.95 * (hi - lo)) * 100:.1f} cm)')
    print('group         n | vx before | pitch before | deepest pitch | max nose-down rate rad/s | lowest base cm | no front foot s | front reach before / max cm | min vz | event after the edge s')
    for g, ids in groups.items():
        if not ids:
            continue
        S = np.array([[stats[i][j] for j in (0, 10, 1, 2, 3, 4, 9, 5, 8, 7)] for i in ids])
        m = np.nanmedian(S, 0)
        print(f'{g:12s} {len(ids):3d} | {m[0]:5.2f} | {m[1]:6.1f} | {m[2]:6.1f} | {m[3]:5.2f} | {m[4]:5.1f} | {m[5]:5.2f} | {m[6]:5.1f} / {m[7]:5.1f} | {m[8]:5.2f} | {m[9]:5.2f}')
    for g, ids in groups.items():
        if ids:
            P = np.mean([stats[i][6] for i in ids], 0)
            print(f'  pitch course {g:12s} t = -1.0 .. +1.5 s every 0.25 s: ' + ' '.join(f'{P[j]:6.1f}' for j in range(0, len(P), 12)))
