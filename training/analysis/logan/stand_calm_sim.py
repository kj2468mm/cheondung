"""Sim log: at a zero command (>= 3 s into the stop), how often is the body outside the stand_quiet calm gate.
Usage: python stand_calm_sim.py NAME=simlog_tag [...]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np
for arg in sys.argv[1:]:
    name, tag = arg.split('=')
    d = np.load(f'{_cp.ISAACLAB}/scripts/sim_log_{tag}_r.npz')
    cmd, w, v, ct = (d[k] for k in ('cmd', 'w', 'v', 'contact'))
    T, N = cmd.shape[:2]
    zero = np.abs(cmd).max(axis=2) < 0.02
    age = np.zeros((T, N), int)
    for k in range(1, T):
        age[k] = np.where(zero[k], age[k - 1] + 1, 0)
    mk = age >= 150
    sp = np.linalg.norm(v[mk][:, :2], axis=1)
    wz = np.abs(w[mk][:, 2])
    calm = (sp < 0.15) & (wz < 0.3)
    air = ct[mk].sum(axis=1) < 4
    print(f'{name}: speed mean {sp.mean():.3f} p90 {np.percentile(sp, 90):.3f} | |wz| mean {wz.mean():.3f} p90 '
          f'{np.percentile(wz, 90):.3f} | calm {calm.mean() * 100:.0f} % | air when calm {air[calm].mean() * 100 if calm.any() else 0:.0f} % '
          f'| air when not calm {air[~calm].mean() * 100 if (~calm).any() else 0:.0f} %')
    # per env: share of time in the air
    pe = [(ct[:, n][mk[:, n]].sum(axis=1) < 4).mean() for n in range(N) if mk[:, n].sum() > 20]
    print('   per env air %: ' + ' '.join(f'{x * 100:.0f}' for x in pe))
