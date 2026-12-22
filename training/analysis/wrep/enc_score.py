"""Modelled encoder reading of a chirp replay (file chirp_replay_<tag>_enc.npz written by cheondung_chirp_replay.py)
against the robot's encoder: RMSE [deg] per joint type and set, and the roll amplitude left / right in the fast sweep.
Usage: python enc_score.py <tag> [--top N]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np


def cfit(x, ph, w):
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    c = np.linalg.lstsq(B, x[w], rcond=None)[0]
    return np.degrees(np.hypot(c[0], c[1]))


def main(tag):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    qe = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}_enc.npz')['q_enc']       # [T, N, 12]
    log = np.load(str(r['log']), allow_pickle=True)
    names = [str(x) for x in r['set_names']]; qr = r['q_real']; seg = r['seg']; ql = r['q_sim']
    s = 2; a, f0, f1, dur = log['chirp_plan'][s]; m = seg == s; tt = np.arange(m.sum()) * 0.02
    f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
    W = [(f >= lo) & (f < hi) & (tt > 1) & (tt < dur - 1) for lo, hi in ((2, 4), (4, 6))]
    amp = lambda q: [[np.mean([cfit(q[m][:, j], ph, w) for j in jj]) for jj in ((0, 6), (3, 9))] for w in W]
    ar = amp(qr)
    print(f'{tag}: encoder RMSE deg (roll: sweeps 1-2 / sweep 3 | hip | knee) and roll amplitude L/R in sweep 3 at 2-4 / 4-6 Hz')
    print(f'  {"ROBOT":12s} {"":34s} roll amp {ar[0][0]:.1f}/{ar[0][1]:.1f}  {ar[1][0]:.1f}/{ar[1][1]:.1f}')
    rows = []
    for i, nm in enumerate(names):
        e = np.degrees(qe[:, i] - qr)
        rm = lambda k, w: float(np.sqrt((e[w][:, k::3] ** 2).mean()))
        A = amp(qe[:, i]); L = amp(ql[:, i])
        rows.append((rm(0, seg < 3), nm, rm(0, seg < 2), rm(0, seg == 2), rm(1, seg >= 0), rm(2, seg >= 0), A, L))
    for tot, nm, r1, r3, h, k, A, L in sorted(rows):
        print(f'  {nm:12s} roll {r1:.2f} / {r3:.2f}  hip {h:.2f}  knee {k:.2f}   roll amp {A[0][0]:.1f}/{A[0][1]:.1f}  {A[1][0]:.1f}/{A[1][1]:.1f}   link {L[0][0]:.1f}/{L[0][1]:.1f}  {L[1][0]:.1f}/{L[1][1]:.1f}')


main(sys.argv[1])
