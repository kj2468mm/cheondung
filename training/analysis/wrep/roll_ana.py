"""Roll joint in the chirp replays (RL44 log with 7 sweeps): amplitude [deg] and lag [ms] of the roll joints per
band, robot vs sim sets, mean of the 4 legs and left / right split; in the sweeps where roll is not driven the
amplitude is the motion the hip / knee sweep induces in the roll joint.
Usage: python roll_ana.py <replay tag> [set,set,...] [--link]   (--link: also the sim link-side roll)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
from wrep_ana import motor_side


def cfit(x, ph, w):
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    c = np.linalg.lstsq(B, x[w], rcond=None)[0]
    return c[0] + 1j * c[1]


def main(tag, pick, link):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    log = np.load(str(r['log']), allow_pickle=True)
    names = [str(x) for x in r['set_names']]; pick = pick or names
    tp = np.vstack([r['tgt'][:1], r['tgt'][:-1]]); R = (0, 3, 6, 9)
    nsw = len(log['chirp_plan'])
    mask = log['chirp_mask'] if 'chirp_mask' in log.files else np.ones((nsw, 3))
    score = {nm: [] for nm in pick}
    for s in range(nsw):
        a, f0, f1, dur = log['chirp_plan'][s]; m = r['seg'] == s; tt = np.arange(m.sum()) * 0.02
        f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
        ed = np.linspace(f0, f1, 5); W = [(f >= ed[i]) & (f < ed[i + 1]) & (tt > 1) & (tt < dur - 1) for i in range(4)]
        driven = mask[s][0] > 0
        print(f'\nsweep {s + 1} ({"roll driven" if driven else "roll held: induced motion"}, x{a}, bands ' + ' / '.join(f'{ed[i]:.1f}-{ed[i + 1]:.1f}' for i in range(4)) + ' Hz)')
        def line(nm, q, ref=None):
            A = np.array([[cfit(q[:, j], ph, w) for j in R] for w in W])            # [band, leg]
            T = np.array([[cfit(r['tgt'][m][:, j], ph, w) for j in R] for w in W])
            amp = np.degrees(np.abs(A))
            txt = f'  {nm:12s} amp ' + ' '.join(f'{x:4.1f}' for x in amp.mean(1)) + '   L/R ' + ' '.join(f'{amp[i, [0, 2]].mean():3.1f}/{amp[i, [1, 3]].mean():3.1f}' for i in range(4))
            if driven:
                lag = np.angle(T / A) / (2 * np.pi * (ed[:-1] + ed[1:])[:, None] / 2) * 1000
                txt += '   lag ms ' + ' '.join(f'{x:4.0f}' for x in lag.mean(1))
            print(txt)
            return amp
        ar = line('ROBOT', r['q_real'][m])
        for nm in pick:
            si = names.index(nm)
            qs = motor_side(r['q_sim'][:, si], tp)[m]
            am = line(nm, qs)
            e = np.degrees(qs - r['q_real'][m])[:, R]
            score[nm].append((float(np.sqrt((e ** 2).mean())), float(np.abs(am - ar).mean())))
            if link:
                line(nm + ' link', r['q_sim'][:, si][m])
    print('\nroll RMSE [deg] per sweep (time domain, motor side) and mean:')
    for nm in sorted(pick, key=lambda n: np.mean([x[0] for x in score[n]])):
        print(f'  {nm:14s} ' + ' '.join(f'{x[0]:4.2f}' for x in score[nm]) + f'   mean {np.mean([x[0] for x in score[nm]]):.2f}   amp err mean {np.mean([x[1] for x in score[nm]]):.2f}')


a = [x for x in sys.argv[1:] if x != '--link']
main(a[0], a[1].split(',') if len(a) > 1 else None, '--link' in sys.argv)
