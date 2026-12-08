# Body height over the stance diagonal around swing-foot touchdown (front legs), and swing foot z in body frame
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
W0, W1 = 14, 4
def ana(q, qd, g, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, _, _ = V.frames(g, P, Vv)
    for li in range(4):
        s = list(V.STANCE[li]); hs = h[:, s].mean(1); rel = (h[:, li] - hs) * 1000
        for j in V.touchdowns(rel, valid):
            if j < W0 or j + W1 >= len(q) or not valid[j - W0:j + W1].all(): continue
            sl = slice(j - W0, j + W1)
            acc.append(np.stack([-hs[sl] * 1000, -h[sl, li] * 1000]))
def table(tag, acc, ref=None):
    m = np.median(np.array(acc), 0); m = m - m[:, -W1 - 1:-W1]
    print(tag, ' '.join(f'{x:5.1f}' for x in m[0, ::2]), '|', ' '.join(f'{x:5.1f}' for x in m[1, ::2]))
acc = []
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_011449']:
    L, _ = load(base); cmd, mode = L['cmd'], L['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
    ana(L['q'], L['qd'], L['g'], valid, acc)
print('t ms   ', ' '.join(f'{(i - W0) * 20:5d}' for i in range(0, W0 + W1, 2)), '  (left: body over stance feet rel. to TD [mm]; right: swing foot depth below body rel. to TD)')
table('ROBOT  ', acc)
for tag in sys.argv[1:]:
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); acc = []
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        ana(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], held, acc)
    table(tag.replace('s2r9b29600_', '')[:7].ljust(7), acc)
