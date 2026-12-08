# Gait timing robot vs sim: step period, swing time, target down-crossing -> touchdown, speed
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load

def ana(q, qd, g, tgt, valid, acc, vel=None):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    Pt = V.feet(tgt); ht, _, _ = V.frames(g, Pt, Vv)
    for li in range(4):
        s = list(V.STANCE[li]); rel = (h[:, li] - h[:, s].mean(1)) * 1000
        relt = (ht[:, li] - h[:, s].mean(1)) * 1000
        tds = [j for j in V.touchdowns(rel, valid) if j > 20 and valid[j - 20:j + 1].all()]
        for a, b in zip(tds[:-1], tds[1:]):
            if b - a < 60: acc['period'].append((b - a) * 20)
        for j in tds:
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            acc['swing'].append((j - k) * 20)
            # target crosses the stance level (0 mm) going down before touchdown
            c = j
            while c > k and relt[c] < 0: c -= 1
            acc['tdown'].append((j - c) * 20)
            acc['tmin'].append(relt[j - 3:j + 4].min())
            acc['apex_t'].append(relt[k:j + 1].max())
    if vel is not None: acc['v'].append(vel[valid])

def show(tag, acc):
    v = f"  speed {np.median(np.concatenate(acc['v'])):4.2f} m/s" if acc['v'] else ''
    print(f"{tag:8s} period {np.median(acc['period']):4.0f} ms  swing {np.median(acc['swing']):4.0f} ms  "
          f"target below stance -> TD {np.median(acc['tdown']):4.0f} ms  target apex {np.median(acc['apex_t']):4.0f} mm  target min near TD {np.median(acc['tmin']):4.0f} mm{v}")

new = lambda: {k: [] for k in ('period', 'swing', 'tdown', 'tmin', 'apex_t', 'v')}
acc = new()
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc, L['odo'][:, 0])
show('ROBOT', acc)
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = new()
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc, d['v'][:, r, 0])
    show(tag.replace('s2r9b29600_', ''), acc)
