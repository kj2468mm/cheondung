# Touchdown approach path from the encoder log (rl_odo link FK), velocities relative to the stance diagonal
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np, sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from foot import feet, LEGS
from anlib import load
from land import feet_vel, frames, touchdowns
DT = 0.02
STANCE = {0: (1, 2), 3: (1, 2), 1: (0, 3), 2: (0, 3)}   # trot: FL+RR swing while FR+RL stand, and the reverse
WIN = range(-6, 3)                                        # samples around touchdown: -120 ms .. +40 ms

def analyse(P, V, g, valid_fn):
    h, vz, vx = frames(g, P, V)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    fx = np.zeros_like(up); fx[..., 0] = 1.0
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    x = np.einsum('...lk,...k->...l', P, fwd)
    out = {li: {'path': [], 'vz': [], 'vx': [], 'ang': [], 'slip': []} for li in range(4)}
    return h, vz, vx, x, out

def collect(h, vz, vx, x, valid, out):
    T = len(h)
    for li in range(4):
        s = STANCE[li]
        ref_h = h[:, list(s)].mean(1); ref_vz = vz[:, list(s)].mean(1); ref_vx = vx[:, list(s)].mean(1); ref_x = x[:, list(s)].mean(1)
        rel = (h[:, li] - ref_h) * 1000
        vzg = vz[:, li] - ref_vz; vxg = vx[:, li] - ref_vx
        xg = x[:, li] - ref_x                                   # foot x relative to the stance feet (ground fixed)
        for j in touchdowns(rel, valid):
            if j + 3 >= T or j < 7: continue
            if not valid[j - 6:j + 3].all(): continue
            out[li]['path'].append([(xg[j + k] - xg[j]) * 1000 for k in WIN] + [rel[j + k] for k in WIN])
            vzl = vzg[j - 1]; vxl = vxg[j - 1]
            out[li]['vz'].append(-vzl); out[li]['vx'].append(vxl)
            out[li]['ang'].append(np.degrees(np.arctan2(-vzl, vxl)))   # 90 = straight down, <90 = still moving forward
            out[li]['slip'].append((xg[j + 3] - xg[j]) * 1000)        # foot travel over the ground in the first 60 ms

def report(tag, out):
    print(tag)
    for li, L in enumerate(LEGS):
        o = out[li]
        if len(o['vz']) < 5: continue
        path = np.median(np.array(o['path']), 0); n = len(WIN)
        pts = ' '.join(f'({path[k]:+4.0f},{path[n+k]:3.0f})' for k in range(n))
        print(f'  {L} n{len(o["vz"]):4d} | last-sample v_down {np.median(o["vz"]):4.2f} m/s, v_fwd {np.median(o["vx"]):+5.2f} m/s, '
              f'approach angle {np.median(o["ang"]):5.1f} deg (p10 {np.percentile(o["ang"],10):5.1f}), slip 60 ms {np.median(o["slip"]):+4.0f} mm')
        print(f'      path (x fwd mm, z mm) at -120..+40 ms: {pts}')
    return out

BIN = (0.45, 0.70)
rob = None
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']:
    L, _ = load(base)
    q, qd, g, cmd, mode = L['q'], L['qd'], L['g'], L['cmd'], L['mode']
    P = feet(q); V = feet_vel(q, qd)
    h, vz, vx, x, out = analyse(P, V, g, None)
    if rob is None: rob = out
    steady = np.ones(len(q), bool); run = 0
    for i in range(1, len(q)):
        run = run + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.02 else 0; steady[i] = run >= 50
    valid = steady & (mode == 0) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1) & (cmd[:, 0] >= BIN[0]) & (cmd[:, 0] < BIN[1])
    collect(h, vz, vx, x, valid, rob)
report(f'ROBOT policy {BIN}', rob)

d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b2id2_29600_r.npz')
T, N = d['q'].shape[:2]
qe, qdd, g, cmd = d['q_enc'], d['qd'], d['g'], d['cmd']
sim = None
for r in range(N):
    P = feet(qe[:, r]); V = feet_vel(qe[:, r], qdd[:, r])
    h, vz, vx, x, out = analyse(P, V, g[:, r], None)
    if sim is None: sim = out
    m = (cmd[:, r, 0] >= BIN[0]) & (cmd[:, r, 0] < BIN[1]) & (np.abs(cmd[:, r, 1]) < 0.05) & (np.abs(cmd[:, r, 2]) < 0.1)
    held = np.zeros(T, bool); run = 0
    for i in range(T): run = run + 1 if m[i] else 0; held[i] = run >= 75
    collect(h, vz, vx, x, held, sim)
report(f'SIM policy {BIN}', sim)
np.save(f'{_cp.CACHE}/land2.npy', {'rob': rob, 'sim': sim}, allow_pickle=True)
