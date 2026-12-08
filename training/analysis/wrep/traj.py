# Median target and foot height / forward position around touchdown (front legs), robot vs sim
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
W0, W1 = 20, 6
def ana(q, qd, g, tgt, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    Pt = V.feet(tgt); ht, _, _ = V.frames(g, Pt, Vv)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True); fx = np.zeros_like(up); fx[..., 0] = 1
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    x = np.einsum('...lk,...k->...l', P, fwd); xt = np.einsum('...lk,...k->...l', Pt, fwd)
    for li in (0, 1):
        s = list(V.STANCE[li]); hs = h[:, s].mean(1); xs = x[:, s].mean(1)
        rel = (h[:, li] - hs) * 1000
        for j in V.touchdowns(rel, valid):
            if j < W0 or j + W1 >= len(q) or not valid[j - W0:j + W1].all(): continue
            sl = slice(j - W0, j + W1)
            acc.append(np.stack([rel[sl], (ht[sl, li] - hs[sl]) * 1000, (x[sl, li] - xs[sl]) * 1000, (xt[sl, li] - xs[sl]) * 1000]))
def table(tag, acc):
    m = np.median(np.array(acc), 0)
    print(tag, 'n', len(acc))
    print(' ms   foot_z  tgt_z  foot_x  tgt_x')
    for i in range(0, W0 + W1, 2):
        print(f'{(i - W0) * 20:4d} {m[0, i]:7.1f} {m[1, i]:6.1f} {m[2, i]:7.1f} {m[3, i]:6.1f}')
    return m
acc = []
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc)
mr = table('ROBOT', acc)
res = {'robot': mr}
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = []
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc)
    res[tag] = table(tag, acc)
np.save(f'{_cp.CACHE}/traj.npy', res, allow_pickle=True)
