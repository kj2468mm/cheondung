# Joint tracking lag (q vs tgt cross-correlation) and amplitude ratio during walking: robot vs sim variants
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
J = ['roll', 'hip', 'knee']

def lag_amp(q, tgt, valid, out):
    idx = np.where(valid)[0]
    if len(idx) < 200: return
    # contiguous segments
    segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    for s in segs:
        if len(s) < 150: continue
        for j in range(12):
            a = tgt[s, j] - tgt[s, j].mean(); b = q[s, j] - q[s, j].mean()
            if a.std() < 1e-3: continue
            cc = [np.dot(a[:len(a) - k], b[k:]) for k in range(0, 10)]
            k = int(np.argmax(cc))
            out[j % 3].append((k * 20, b.std() / a.std()))

def show(tag, out):
    print(f'{tag:8s} ' + ' | '.join(f'{J[i]} lag {np.median([x[0] for x in out[i]]):4.0f} ms amp {np.median([x[1] for x in out[i]]):.2f}' for i in range(3)))

out = {0: [], 1: [], 2: []}
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']:
    L, _ = load(base); q, cmd, mode, tgt = L['q'], L['cmd'], L['mode'], L['tgt']
    valid = (mode == 0) & (cmd[:, 0] >= V.BIN[0]) & (cmd[:, 0] < V.BIN[1]) & (np.abs(cmd[:, 2]) < 0.1)
    lag_amp(q, tgt, valid, out)
show('ROBOT', out)
for tag in sys.argv[1:] or ['Id2']:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b29600_{tag}_r.npz'); out = {0: [], 1: [], 2: []}
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        valid = (cmd[:, 0] >= V.BIN[0]) & (cmd[:, 0] < V.BIN[1]) & (np.abs(cmd[:, 2]) < 0.1)
        lag_amp(d['q_enc'][:, r], d['tgt'][:, r], valid, out)
    show(tag, out)
