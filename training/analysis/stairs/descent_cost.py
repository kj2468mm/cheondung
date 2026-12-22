"""Recompute the swing_descent_near_ground cost (vertical part) from a stairs-down dump, per place and policy.
Usage: python descent_cost.py <dump tag> [...]        (levels 7-9, forward robots, before any event)
cost rate = sum over swing feet of w * down^2 [m^2/s^2], w = clamp(1 - (tip - lift) / 0.03, 0, 1), lift = tip
height at the last contact (the reward's definition: w = 1 for the whole way below the lift-off level).
'true ground' variant: w from the height above the tread the foot lands on next (its height at the next contact).
'below band' variant (Fix7): the weight also fades to 0 from the lift-off level to 0.03 m below it.
Printed as reward per second with the weight -2 (reward = -2 * cost), on the platform and on the stairs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
BAND = 0.03; W = -2.0
print('tag                 | platform: reward/s now, true-ground, below-band | stairs: reward/s now, true-ground, below-band | stairs: foot descent speed while below the lift level p50 m/s | swing time on stairs p50 s | vx on stairs')
for tag in sys.argv[1:]:
    d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
    lo, hi, width, plat = d['geom'][0]
    lvl = d['level']; r = np.abs(d['pos'][..., :2]).max(-1)
    first, bad = fall_step(d)
    fc = np.linalg.norm(d['force'], axis=-1) > 1.0
    z = d['foot'][..., 2]                                  # sphere centre; offsets cancel in differences
    sel = np.flatnonzero(lvl >= 7)
    acc = {'p': [0.0, 0.0, 0.0, 0.0], 's': [0.0, 0.0, 0.0, 0.0]}; below = []; swing = []; vxs = []
    for i in sel:
        kend = first[i] if first[i] >= 0 else T
        if kend < 60:
            continue
        zi = z[:kend, i]; ci = fc[:kend, i]
        lift = np.zeros_like(zi); nxt = np.zeros_like(zi)
        for f in range(4):
            last = zi[0, f]
            for k in range(kend):
                if ci[k, f]:
                    last = zi[k, f]
                lift[k, f] = last
            nx = zi[kend - 1, f]
            for k in range(kend - 1, -1, -1):
                if ci[k, f]:
                    nx = zi[k, f]
                nxt[k, f] = nx
            # swing durations that start on the stairs
            off = np.flatnonzero(ci[:-1, f] & ~ci[1:, f]) + 1
            for a in off:
                on = np.flatnonzero(ci[a:, f])
                if len(on) and r[a, i] > plat / 2 + 0.05:
                    swing.append(on[0] * dt)
        down = np.clip(-np.diff(zi, axis=0, prepend=zi[:1]) / dt, 0, None)
        air = ~ci
        w_now = np.clip(1 - (zi - lift) / BAND, 0, 1) * air
        w_true = np.clip(1 - (zi - nxt) / BAND, 0, 1) * air
        w_sym = w_now * np.clip(1 - (lift - zi) / BAND, 0, 1)
        c_now = (w_now * down ** 2).sum(1); c_true = (w_true * down ** 2).sum(1); c_sym = (w_sym * down ** 2).sum(1)
        on_st = (r[:kend, i] > plat / 2 + 0.05); on_pl = (r[:kend, i] < plat / 2 - 0.15) & (np.arange(kend) > 50)
        for key, m in (('p', on_pl), ('s', on_st)):
            acc[key][0] += c_now[m].sum(); acc[key][1] += c_true[m].sum(); acc[key][2] += m.sum(); acc[key][3] += c_sym[m].sum()
        mb = air & (zi < lift - 0.005) & (down > 0.02) & on_st[:, None]
        below += list(down[mb]); vxs += list(d['v'][:kend, i, 0][on_st])
    p, s = acc['p'], acc['s']
    print(f'{tag:19s} | {W * p[0] / max(p[2], 1):6.3f} {W * p[1] / max(p[2], 1):6.3f} {W * p[3] / max(p[2], 1):6.3f} | {W * s[0] / max(s[2], 1):6.3f} {W * s[1] / max(s[2], 1):6.3f} {W * s[3] / max(s[2], 1):6.3f} | '
          f'{np.percentile(below, 50):.2f} | {np.percentile(swing, 50):.2f} | {np.mean(vxs):.2f}')
