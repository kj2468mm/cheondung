# At measured touchdowns, compare target-foot path (FK of joint targets) with measured foot path: robot vs sim variants
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load

def acc_new(): return {li: {k: [] for k in ('t_over', 'm_over', 't_depth', 'lead')} for li in range(4)}

def run(q, tgt, qd, g, valid, acc):
    P = V.feet(q); Pt = V.feet(tgt); Vv = V.feet_vel(q, qd)
    h, vz, vx = V.frames(g, P, Vv)
    ht, _, _ = V.frames(g, Pt, Vv)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    fx = np.zeros_like(up); fx[..., 0] = 1.0
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    x = np.einsum('...lk,...k->...l', P, fwd); xt = np.einsum('...lk,...k->...l', Pt, fwd)
    for li in range(4):
        s = list(V.STANCE[li])
        rel = (h[:, li] - h[:, s].mean(1)) * 1000
        relt = (ht[:, li] - h[:, s].mean(1)) * 1000
        xg = x[:, li] - x[:, s].mean(1); xtg = xt[:, li] - x[:, s].mean(1)
        for j in V.touchdowns(rel, valid):
            if j < 12 or j + 3 >= len(q) or not valid[j - 6:j + 1].all(): continue
            acc[li]['m_over'].append((xg[j - 6:j + 1] - xg[j]).max() * 1000)
            acc[li]['t_over'].append((xtg[j - 6:j + 1] - xtg[j]).max() * 1000)
            acc[li]['t_depth'].append(relt[j - 2:j + 3].min())
            # how far target leads measured forward at j-3 (mm)
            acc[li]['lead'].append((xtg[j - 3] - xg[j - 3]) * 1000)

def show(tag, acc):
    print(f'{tag:10s} ' + ' | '.join(f"{V.LEGS[li]} tOver {np.median(acc[li]['t_over']):4.1f} mOver {np.median(acc[li]['m_over']):4.1f} tDepth {np.median(acc[li]['t_depth']):5.1f} lead {np.median(acc[li]['lead']):5.1f}" for li in range(4)))

acc = acc_new()
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']:
    L, _ = load(base); q, qd, g, cmd, mode, tgt = L['q'], L['qd'], L['g'], L['cmd'], L['mode'], L['tgt']
    st = np.ones(len(q), bool); r = 0
    for i in range(1, len(q)):
        r = r + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.02 else 0; st[i] = r >= 50
    valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1) & (cmd[:, 0] >= V.BIN[0]) & (cmd[:, 0] < V.BIN[1])
    run(q, tgt, qd, g, valid, acc)
show('ROBOT', acc)
for tag in ['Id2', 'IdHK2', 'IdS2']:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b29600_{tag}_r.npz'); T, N = d['q'].shape[:2]; acc = acc_new()
    for r in range(N):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= V.BIN[0]) & (cmd[:, 0] < V.BIN[1]) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(T, bool); k = 0
        for i in range(T): k = k + 1 if m[i] else 0; held[i] = k >= 75
        run(d['q_enc'][:, r], d['tgt'][:, r], d['qd'][:, r], d['g'][:, r], held, acc)
    show(tag, acc)
