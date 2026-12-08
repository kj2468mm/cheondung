# Posture and target-cycle timing: robot vs sim (body height over stance feet, pitch, target peak -> touchdown time)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load

def ana(q, qd, g, tgt, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    Pt = V.feet(tgt); ht, _, _ = V.frames(g, Pt, Vv)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True); fx = np.zeros_like(up); fx[..., 0] = 1
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    xt = np.einsum('...lk,...k->...l', Pt, fwd); x = np.einsum('...lk,...k->...l', P, fwd)
    acc['height'].append(-h[valid].min(1))           # body origin above the lowest foot [m]
    acc['pitch'].append(np.degrees(np.arcsin(np.clip(g[valid, 0], -1, 1))))
    for li in range(4):
        s = list(V.STANCE[li]); rel = (h[:, li] - h[:, s].mean(1)) * 1000
        for j in V.touchdowns(rel, valid):
            if j < 20 or not valid[j - 15:j + 1].all(): continue
            w = xt[j - 15:j + 1, li]; k = int(np.argmax(w))
            acc['tpk'].append((15 - k) * 20)            # ms from target forward peak to touchdown
            wm = x[j - 15:j + 1, li]; acc['mpk'].append((15 - int(np.argmax(wm))) * 20)
            acc['xtd'].append((x[j, li] - x[j, s].mean()) * 1000 if False else x[j, li] * 1000)
            acc['leg'].append(li)

def show(tag, acc):
    leg = np.array(acc['leg']); xtd = np.array(acc['xtd'])
    print(f"{tag:8s} height {np.median(np.concatenate(acc['height'])) * 1000:5.1f} mm  pitch {np.median(np.concatenate(acc['pitch'])):+5.1f} deg  "
          f"target peak->TD {np.median(acc['tpk']):4.0f} ms  foot peak->TD {np.median(acc['mpk']):4.0f} ms  "
          f"TD foot x body FL/FR/RL/RR " + '/'.join(f"{np.median(xtd[leg == li]):5.0f}" for li in range(4)))

acc = {k: [] for k in ('height', 'pitch', 'tpk', 'mpk', 'xtd', 'leg')}
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc)
show('ROBOT', acc)
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = {k: [] for k in ('height', 'pitch', 'tpk', 'mpk', 'xtd', 'leg')}
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc)
    show(tag.replace('s2r9b29600_', ''), acc)
