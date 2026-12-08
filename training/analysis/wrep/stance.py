# Stance height: measured (encoder FK) vs commanded (target FK) for the stance diagonal, robot vs sim
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
def ana(q, qd, g, tgt, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, _, _ = V.frames(g, P, Vv)
    Pt = V.feet(tgt); ht, _, _ = V.frames(g, Pt, Vv)
    # stance feet = the two lowest measured feet; mid-stance samples only (both diagonal feet low, others >15 mm up)
    o = np.argsort(h, 1); lo2 = o[:, :2]
    hm = np.take_along_axis(h, lo2, 1).mean(1); htm = np.take_along_axis(ht, lo2, 1).mean(1)
    gap = np.take_along_axis(h, o[:, 2:3], 1)[:, 0] - hm
    sel = valid & (gap > 0.015)
    acc['meas'].append(-hm[sel]); acc['cmd'].append(-htm[sel])
    # per joint: stance knee / hip tracking error tgt - q [deg]
    for li in range(4):
        st = sel & ((lo2[:, 0] == li) | (lo2[:, 1] == li))
        acc['eh'].append(np.degrees(tgt[st, 3 * li + 1] - q[st, 3 * li + 1])); acc['ek'].append(np.degrees(tgt[st, 3 * li + 2] - q[st, 3 * li + 2]))
def show(tag, acc):
    m = np.concatenate(acc['meas']) * 1000; c = np.concatenate(acc['cmd']) * 1000
    print(f"{tag:8s} stance height measured {np.median(m):5.1f} mm  commanded {np.median(c):5.1f} mm  sag {np.median(c - m):+5.1f} mm  "
          f"hip err {np.median(np.concatenate(acc['eh'])):+5.2f} deg  knee err {np.median(np.concatenate(acc['ek'])):+5.2f} deg")
new = lambda: {k: [] for k in ('meas', 'cmd', 'eh', 'ek')}
acc = new()
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc)
show('ROBOT', acc)
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = new()
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc)
    show(tag.replace('s2r9b29600_', ''), acc)
    # also true link
