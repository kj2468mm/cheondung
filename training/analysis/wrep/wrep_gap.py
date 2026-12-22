"""Walking replay (fixed base, robot targets through the sim actuators): swing rise / fall of sim vs robot per set.
Usage: python wrep_gap.py <replay tag suffix, e.g. a0.5_gap1> <log> [<log> ...]   (files chirp_replay_wrep_<log>_<suffix>.npz)
Per set: rise = swing apex above the height at swing start [mm] sim / robot ratio, fall = fastest descent in the
last 5 steps before the robot touchdown [m/s] sim / robot ratio, dz4 = sim - robot foot height 4 steps before
touchdown [mm], joint RMSE hip / knee over the last 200 ms of the swing [deg]."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
from wrep_ana import motor_side, swing_rmse
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V


def height(q, g):
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    return np.einsum('...lk,...k->...l', V.feet(q), up) * 1000


def swings(d):
    q, g, cmd, mode = d['q'], d['g'], d['cmd'], d['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.30) & (np.abs(cmd[:, 2]) < 0.3); valid[:150] = False
    h = height(q, g); ev = {}
    for li in range(4):
        s = list(V.STANCE[li]); rel = h[:, li] - h[:, s].mean(1); out = []
        for j in V.touchdowns(rel, valid):
            if j < 160 or j + 3 >= len(q) or not valid[j - 8:j + 1].all(): continue
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            if j - k >= 5: out.append((k, j))
        ev[li] = out
    return ev


def main(suffix, logs):
    res = {}
    for lg in logs:
        w = np.load(f'{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz')
        r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_wrep_{lg}_{suffix}.npz', allow_pickle=True)
        names = [str(x) for x in r['set_names']]; g = w['g']; qr = w['q']; tgt = w['tgt']
        tp = np.vstack([tgt[:1], tgt[:-1]])
        ev = swings(w); hr = height(qr, g)
        n = sum(len(v) for v in ev.values())
        for si, nm in enumerate(names):
            qs = motor_side(r['q_sim'][:, si], tp); hs = height(qs, g)
            rr, ff, dz, per = [], [], [], {li: [] for li in range(4)}
            for li in range(4):
                for k, j in ev[li]:
                    a_r = hr[k:j, li].max() - hr[k, li]; a_s = hs[k:j, li].max() - hs[k, li]
                    f_r = -np.diff(hr[j - 5:j + 1, li]).min() / 20; f_s = -np.diff(hs[j - 5:j + 1, li]).min() / 20
                    rr.append(a_s / max(a_r, 1.0)); ff.append(f_s / max(f_r, 0.05)); dz.append(hs[j - 4, li] - hr[j - 4, li])
                    per[li].append(a_s / max(a_r, 1.0))
            e = swing_rmse(qs, qr, {li: [j for _, j in ev[li]] for li in range(4)})
            res.setdefault(nm, {})[lg] = (np.median(rr), np.median(ff), np.median(dz), e[1], e[2], n, [np.median(per[li]) for li in range(4)])
    print(f'{"set":10s} ' + ' '.join(f'| {lg:>8s}: rise  fall  dz4mm hipE kneE (n) rise FL/FR/RL/RR' for lg in logs) + ' | score')
    rows = []
    for nm, v in res.items():
        sc = np.mean([abs(np.log(x[0])) + abs(np.log(x[1])) + abs(x[2]) / 20 for x in v.values()])
        rows.append((sc, nm, v))
    for sc, nm, v in sorted(rows):
        print(f'{nm:10s} ' + ' '.join(f'| {v[lg][0]:14.2f} {v[lg][1]:5.2f} {v[lg][2]:6.1f} {v[lg][3]:4.1f} {v[lg][4]:4.1f} ({v[lg][5]:3d}) ' + '/'.join(f'{x:.2f}' for x in v[lg][6]) for lg in logs) + f' | {sc:.3f}')


main(sys.argv[1], sys.argv[2:])
