"""Sim log (cheondung_sim_log.py) check of standing at zero command and roll spread by speed.
Usage: python stand_roll_sim.py NAME=simlog_tag [...]   (<Isaac Lab>/scripts/sim_log_<tag>_r.npz)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np
DEG = 180 / np.pi
for arg in sys.argv[1:]:
    name, tag = arg.split('=')
    d = np.load(f'{_cp.ISAACLAB}/scripts/sim_log_{tag}_r.npz')
    cmd, q, qd, w, v, a, ct = (d[k] for k in ('cmd', 'q', 'qd', 'w', 'v', 'a', 'contact'))
    T, N = cmd.shape[:2]
    zero = np.abs(cmd).max(axis=2) < 0.02                      # (T, N)
    # steps that are >= 1 s into a zero-command stretch, and the stretch follows walking
    age = np.zeros((T, N), int)
    for k in range(1, T):
        age[k] = np.where(zero[k], age[k - 1] + 1, 0)
    moved = np.maximum.accumulate(~zero, axis=0)
    out = [name]
    for lab, mk in (('stand before first cmd', (age >= 50) & ~moved), ('stand after walking', (age >= 50) & moved)):
        if mk.sum() < 50:
            out.append(f'  {lab}: none'); continue
        air = (ct[mk].sum(axis=1) < 4).mean()
        da = np.diff(a, axis=0)[mk[1:]]
        out.append(f'  {lab}: {mk.sum() * 0.02 / N:.1f} s/env | joint vel rms {np.sqrt((qd[mk] ** 2).mean()):.3f} | gyro rms '
                   f'{np.sqrt((w[mk] ** 2).mean()):.3f} | action step rms {np.sqrt((da ** 2).mean()):.3f} | '
                   f'time with a foot in the air {air * 100:.0f} % | base speed {np.linalg.norm(v[mk][:, :2], axis=1).mean():.3f}')
    for lo, hi in ((0.45, 0.70), (0.90, 1.05)):
        mk = (cmd[..., 0] >= lo) & (cmd[..., 0] < hi) & (np.abs(cmd[..., 1]) < 0.1) & (np.abs(cmd[..., 2]) < 0.2)
        if mk.sum() < 50: continue
        rq = q[mk][:, [0, 3, 6, 9]] * DEG
        sw = np.percentile(rq, 95, axis=0) - np.percentile(rq, 5, axis=0)
        out.append(f'  fwd {lo}-{hi}: v/cmd {v[mk][:, 0].mean() / cmd[mk][:, 0].mean():.2f} | roll swing p5-p95 deg '
                   + ' '.join(f'{x:.1f}' for x in sw) + ' | roll abs max deg ' + ' '.join(f'{x:.1f}' for x in np.abs(rq).max(axis=0))
                   + ' | roll abs p99 ' + ' '.join(f'{x:.1f}' for x in np.percentile(np.abs(rq), 99, axis=0)))
    print('\n'.join(out))
