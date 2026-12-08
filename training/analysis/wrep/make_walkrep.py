# Convert robot walking log windows into chirp-replay format (t, seg, q, tgt, g, chirp_plan, tick)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
from anlib import load
WIN = {'190147': ('rl_log_20261130_190147', 5945), '191318': ('rl_log_20261130_191318', 4756),
       '011449': ('rl_log_20261201_011449', 123661)}
N = 1500
for tag, (base, i0) in WIN.items():
    L, _ = load(base)
    sl = slice(i0, i0 + N)
    t = L['t'][sl] - L['t'][i0]
    seg = np.zeros(N, np.int8); seg[N // 2:] = 1
    plan = np.array([[1.0, 0.1, 2.0, N // 2 * 0.02], [0.6, 0.2, 2.5, N // 2 * 0.02]])
    out = dict(t=t.astype(np.float64), seg=seg, q=L['q'][sl].astype(np.float64), tgt=np.asarray(L['tgt'][sl], np.float64),
               g=L['g'][sl].astype(np.float64), chirp_plan=plan, tick=np.float64(0.02),
               qd=L['qd'][sl].astype(np.float64), cmd=L['cmd'][sl], mode=L['mode'][sl])
    np.savez(f'{_cp.ISAAC_SCRIPTS}/walkrep_{tag}.npz', **out)
    print(tag, out['q'].shape, out['tgt'].shape, np.round(out['g'].mean(0), 2), 'cmd mean', np.round(out['cmd'].mean(0), 2))
