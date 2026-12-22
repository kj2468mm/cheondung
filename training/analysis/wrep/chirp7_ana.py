"""Single-joint chirp (RL44, 7 sweeps): robot vs sim sets, per sweep and band: amplitude of hip and knee [deg]
(mean of the 4 legs) from a sin / cos fit at the sweep frequency. Shows the driven-joint gain and the motion
induced in the joint whose target is held (hip -> knee coupling).
Usage: python chirp7_ana.py <replay tag> [set,set,...]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
from wrep_ana import motor_side


def amp(x, ph, w):
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    c = np.linalg.lstsq(B, x[w], rcond=None)[0]
    return np.degrees(np.hypot(c[0], c[1])).reshape(4, 3).mean(0)


def main(tag, pick=None):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    log = np.load(str(r['log']), allow_pickle=True)
    names = [str(x) for x in r['set_names']]; pick = pick or names
    tp = np.vstack([r['tgt'][:1], r['tgt'][:-1]])
    title = {3: 'knee only', 4: 'hip only', 5: 'knee only x2', 6: 'hip + knee in phase', 2: 'all joints, knee 90 deg behind'}
    for s in (3, 4, 5, 6, 2):
        a, f0, f1, dur = log['chirp_plan'][s]; m = r['seg'] == s; tt = np.arange(m.sum()) * 0.02
        f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
        nb = 4; edges = np.linspace(f0, f1, nb + 1)
        W = [(f >= edges[i]) & (f < edges[i + 1]) & (tt > 1) & (tt < dur - 1) for i in range(nb)]
        tg = [amp(r['tgt'][m], ph, w) for w in W]
        print(f'\nsweep {s + 1}: {title[s]}   bands ' + ' / '.join(f'{edges[i]:.1f}-{edges[i + 1]:.1f}' for i in range(nb)) + f' Hz   target hip {tg[0][1]:.1f} knee {tg[0][2]:.1f} deg')
        def line(nm, q):
            A = [amp(q, ph, w) for w in W]
            print(f'  {nm:10s} hip amp ' + ' '.join(f'{x[1]:5.1f}' for x in A) + '   knee amp ' + ' '.join(f'{x[2]:5.1f}' for x in A))
        line('ROBOT', r['q_real'][m])
        for si, nm in enumerate(names):
            if nm in pick:
                line(nm, motor_side(r['q_sim'][:, si], tp)[m])
                if nm == 'm':
                    line('m (link)', r['q_sim'][:, si][m])


main(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else None)
