"""Fast chirp sweep (2-6 Hz, sweep index 2 of rl_chirp_20261211_160411 and later): gain |q| / |tgt| and lag of the
robot and of each sim actuator set in a chirp replay file, per joint type and frequency band.
Usage: python chirp3_ana.py <replay tag, file chirp_replay_<tag>.npz> [sweep index, default 2]
Sim angles are converted to the motor-side (encoder) reading like in wrep_ana. Score = mean over bands and
joint types of |log(gain_sim / gain_robot)| + |lag_sim - lag_robot| / 50 ms."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
from wrep_ana import motor_side

BANDS = ((2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 5.5), (5.5, 6))


def resp(q, tg, ph, f, tt, dur, lo, hi):
    w = (f >= lo) & (f < hi) & (tt > 1) & (tt < dur - 1)
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    ct = np.linalg.lstsq(B, tg[w], rcond=None)[0]; cq = np.linalg.lstsq(B, q[w], rcond=None)[0]
    g = np.hypot(cq[0], cq[1]) / np.hypot(ct[0], ct[1])
    d = np.arctan2(ct[1], ct[0]) - np.arctan2(cq[1], cq[0]); d = (d + np.pi) % (2 * np.pi) - np.pi
    return g, -d / (2 * np.pi * (lo + hi) / 2) * 1000      # gain [12], lag ms [12] (positive = behind)


def main(tag, s=2):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    log = np.load(str(r['log']), allow_pickle=True) if 'log' in r.files and _os.path.exists(str(r['log'])) else None
    plan = (log['chirp_plan'] if log is not None else np.array([[1, .1, 2, 20], [.6, .2, 2.5, 15], [.75, 2, 6, 15]]))[s]
    a, f0, f1, dur = plan; m = r['seg'] == s; tt = np.arange(m.sum()) * 0.02
    f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
    tg = r['tgt'][m]; qr = r['q_real'][m]; names = [str(x) for x in r['set_names']]
    tp = np.vstack([r['tgt'][:1], r['tgt'][:-1]])
    R = [resp(qr, tg, ph, f, tt, dur, lo, hi) for lo, hi in BANDS]
    ty = lambda x: np.asarray(x).reshape(4, 3).mean(0)
    print('robot      ' + ' '.join(f'{lo:.1f}' for lo, _ in BANDS) + '  (band start Hz)')
    for k, nm in enumerate(('roll', 'hip', 'knee')):
        print(f'  {nm:5s} gain ' + ' '.join(f'{ty(g)[k]:4.2f}' for g, _ in R) + '   lag ms ' + ' '.join(f'{ty(l)[k]:4.0f}' for _, l in R))
    print('  knee gain per leg FL/FR/RL/RR: ' + '  '.join('/'.join(f'{x:.2f}' for x in np.asarray(g).reshape(4, 3)[:, 2]) for g, _ in R[::2]))
    rows = []
    for si, nm in enumerate(names):
        qs = motor_side(r['q_sim'][:, si], tp)[m]
        S = [resp(qs, tg, ph, f, tt, dur, lo, hi) for lo, hi in BANDS]
        ge = np.array([np.log(ty(S[b][0]) / ty(R[b][0])) for b in range(len(BANDS))])      # [B, 3]
        le = np.array([ty(S[b][1]) - ty(R[b][1]) for b in range(len(BANDS))])
        sc = np.abs(ge).mean(0) + np.abs(le).mean(0) / 50
        rmse = np.degrees(np.sqrt(((qs - qr) ** 2).mean(0))).reshape(4, 3).mean(0)
        rows.append((sc[1:].mean(), nm, S, sc, rmse))
    print('\nset        score(hip,knee) | score roll/hip/knee | RMSE deg r/h/k   | hip gain by band                         | knee gain by band                        | hip lag | knee lag')
    for tot, nm, S, sc, rmse in sorted(rows, key=lambda x: x[0]):
        hg = ' '.join(f'{ty(g)[1]:4.2f}' for g, _ in S); kg = ' '.join(f'{ty(g)[2]:4.2f}' for g, _ in S)
        print(f'{nm:10s} {tot:5.2f}           | {sc[0]:.2f} {sc[1]:.2f} {sc[2]:.2f}      | {rmse[0]:4.1f} {rmse[1]:4.1f} {rmse[2]:4.1f}   | {hg} | {kg} | {np.mean([ty(l)[1] for _, l in S]):4.0f}    | {np.mean([ty(l)[2] for _, l in S]):4.0f}')


main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
