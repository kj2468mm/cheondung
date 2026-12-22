"""Single-joint chirp (RL44, 7 sweeps): rank the sim sets of one or more replay tags against the robot.
Per set: time-domain RMSE [deg] of hip and knee (robot motor-side coordinates, mean of 4 legs' squared error) over
the slow sweeps (1-2) and the fast sweeps (3-7), and the amplitude error [deg] of hip and knee per fast sweep
(mean |sim - robot| over 4 bands, incl. the joint that is held).
Usage: python chirp7_score.py <replay tag> [tag ...] [--top N]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
from wrep_ana import motor_side


def amp(x, ph, w):
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    c = np.linalg.lstsq(B, x[w], rcond=None)[0]
    return np.degrees(np.hypot(c[0], c[1])).reshape(4, 3).mean(0)


def rows(tag):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    log = np.load(str(r['log']), allow_pickle=True)
    names = [str(x) for x in r['set_names']]
    tp = np.vstack([r['tgt'][:1], r['tgt'][:-1]]); seg = r['seg']; qr = r['q_real']
    out = []
    for si, nm in enumerate(names):
        q = motor_side(r['q_sim'][:, si], tp)
        e = np.degrees(q - qr)
        def rm(mask, k):
            return float(np.sqrt((e[mask][:, k::3] ** 2).mean()))
        slow = (seg == 0) | (seg == 1); fast = (seg >= 2)
        ae = []
        for s in (2, 3, 4, 5, 6):
            a, f0, f1, dur = log['chirp_plan'][s]; m = seg == s; tt = np.arange(m.sum()) * 0.02
            f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
            ed = np.linspace(f0, f1, 5)
            d = [np.abs(amp(q[m], ph, w) - amp(qr[m], ph, w))[1:] for w in
                 [(f >= ed[i]) & (f < ed[i + 1]) & (tt > 1) & (tt < dur - 1) for i in range(4)]]
            ae.append(np.mean(d, 0))
        ae = np.array(ae)
        out.append((rm(fast, 1) + rm(fast, 2) + 0.5 * (rm(slow, 1) + rm(slow, 2)), tag, nm, rm(slow, 1), rm(slow, 2), rm(fast, 1), rm(fast, 2), ae))
    return out


if __name__ == '__main__':
    args = sys.argv[1:]; top = 12
    if '--top' in args:
        i = args.index('--top'); top = int(args[i + 1]); del args[i:i + 2]
    R = sorted(sum((rows(t) for t in args), []), key=lambda x: x[0])
    print('score = fast RMSE hip + knee + half of slow RMSE hip + knee [deg]; amp err columns: hip/knee per sweep 3 (all), 4 (knee only), 5 (hip only), 6 (knee x2), 7 (in phase)')
    print(f'{"tag":38s} {"set":14s} score | slow h  k | fast h  k | amp err s3      s4       s5       s6       s7')
    for sc, tag, nm, sh, sk, fh, fk, ae in R[:top]:
        print(f'{tag[-38:]:38s} {nm:14s} {sc:5.2f} | {sh:4.2f} {sk:4.2f} | {fh:4.2f} {fk:4.2f} | ' + '  '.join(f'{a[0]:3.1f}/{a[1]:3.1f}' for a in ae))
