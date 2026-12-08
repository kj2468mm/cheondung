# Per-leg stance tracking error (proxy for leg load) and stance foot x/y position: robot vs sim
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
def ana(q, qd, g, tgt, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, _, _ = V.frames(g, P, Vv)
    o = np.argsort(h, 1); lo2 = o[:, :2]
    gap = np.take_along_axis(h, o[:, 2:3], 1)[:, 0] - np.take_along_axis(h, lo2, 1).mean(1)
    sel = valid & (gap > 0.015)
    for li in range(4):
        st = sel & ((lo2[:, 0] == li) | (lo2[:, 1] == li))
        e = np.degrees(tgt[st, 3 * li:3 * li + 3] - q[st, 3 * li:3 * li + 3])
        acc.setdefault(li, []).append(np.concatenate([e, P[st, li, :2] * 1000], 1))
def show(tag, acc):
    print(tag.ljust(10) + ' | '.join(f"{V.LEGS[li]} roll {np.median(np.concatenate(acc[li])[:, 0]):+5.1f} hip {np.median(np.concatenate(acc[li])[:, 1]):+5.1f} knee {np.median(np.concatenate(acc[li])[:, 2]):+6.1f} y {np.median(np.concatenate(acc[li])[:, 4]):+5.0f}" for li in range(4)))
acc = {}
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc)
show('ROBOT', acc)
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = {}
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc)
    show(tag.replace('s2r9b29600_', ''), acc)
