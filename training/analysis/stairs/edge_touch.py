"""How the first front foot comes down over the first step edge, and what the 'stuck' robots do.
Usage: python edge_touch.py <dump tag> [...]      (levels 7-9, dumps from cheondung_stairs_check.py --dump fwd)
(a) first front swing that lands below the platform: air time, foot descent speed in the last 0.06 s before contact,
    largest descent speed during the swing, base forward speed during the swing, time the foot spends within 3 cm of
    its lowest point before contact (hovering), drop of the foot below the platform.
(b) end state of the robots (last 1 s): forward speed, pitch, feet on the ground, base hit share, distance."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fall_scan import load, angles, fall_step
for tag in sys.argv[1:]:
    d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
    lo, hi, width, plat = d['geom'][0]
    lvl = d['level']; roll, pitch = angles(d['g'])
    r = np.abs(d['pos'][..., :2]).max(-1)
    first, bad = fall_step(d); tip = (d['g'][..., 2] > -0.5)
    fc = np.linalg.norm(d['force'], axis=-1) > 1.0
    fz = d['foot'][..., 2]
    sel = np.flatnonzero(lvl >= 7)
    S = []
    for i in sel:
        rf = np.abs(d['foot'][:, i, :2, :2]).max(-1); c = fc[:, i, :2]; best = None
        for f_ in (0, 1):
            off = np.flatnonzero(c[:-1, f_] & ~c[1:, f_]) + 1
            for a in off:
                on = np.flatnonzero(c[a:, f_]); b = a + on[0] if len(on) else T - 1
                if rf[a - 1, f_] < plat / 2 and rf[b, f_] > plat / 2 + 0.01:
                    if best is None or a < best[0]:
                        best = (a, b, f_)
                    break
        if not best or best[1] - best[0] < 4:
            continue
        a, b, f_ = best; z = fz[a:b + 1, i, f_]; vz = np.diff(z) / dt
        hover = (z[:-1] < z.min() + 0.03).sum() * dt
        ev = first[i] >= 0
        S.append(((b - a) * dt, -vz[-3:].mean(), -vz.min(), d['v'][a:b, i, 0].mean(), hover, (z[0] - z[-1]) * 100, ev,
                  d['w'][a:b, i, 1].max(), pitch[a, i], pitch[b, i]))
    S = np.array(S, float); ev = S[:, 6] > 0.5
    print(f'=== {tag}: {len(S)} first front swings over the edge, levels 7-9')
    print('group      n | air s p50 / p90 | descent before contact m/s p50 | max descent p50 | base vx in the swing | hover s p50 / p90 | foot drop cm p50 | pitch at lift / landing')
    for lab, m in (('no event', ~ev), ('event', ev)):
        if m.sum() == 0:
            continue
        x = S[m]
        print(f'{lab:9s} {m.sum():3d} | {np.percentile(x[:, 0], 50):.2f} / {np.percentile(x[:, 0], 90):.2f} | {np.percentile(x[:, 1], 50):.2f} | {np.percentile(x[:, 2], 50):.2f} | '
              f'{np.percentile(x[:, 3], 50):.2f} | {np.percentile(x[:, 4], 50):.2f} / {np.percentile(x[:, 4], 90):.2f} | {np.percentile(x[:, 5], 50):.1f} | {np.percentile(x[:, 8], 50):.1f} / {np.percentile(x[:, 9], 50):.1f}')
    # end state
    end = slice(T - 50, T)
    v_end = d['v'][end][:, sel, 0].mean(0); p_end = pitch[end][:, sel].mean(0); hit_end = (d['base_hit'][end][:, sel] > 0.5).mean(0)
    nfeet = fc[end][:, sel].sum(-1).mean(0); r_end = r[-1, sel]; tipped = tip[:, sel].any(0); evs = first[sel] >= 0
    print('end state (last 1 s): group n | vx | pitch | feet down | base hit share | distance from centre m')
    for lab, m in (('no event', ~evs), ('event, moving', evs & ~tipped & (v_end > 0.2)), ('event, stopped', evs & ~tipped & (v_end <= 0.2)), ('tipped', tipped)):
        if m.sum():
            print(f'  {lab:15s} {m.sum():3d} | {np.median(v_end[m]):5.2f} | {np.median(p_end[m]):6.1f} | {np.median(nfeet[m]):.1f} | {np.mean(hit_end[m]):.2f} | {np.median(r_end[m]):.2f}')
