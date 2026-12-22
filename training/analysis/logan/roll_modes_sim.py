"""Sim log: roll joint angles split into the reward's modes (lateral, yaw, splay, diagonal) for fast straight walking.
Usage: python roll_modes_sim.py NAME=simlog_tag [...]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np
M = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) * 0.5
for arg in sys.argv[1:]:
    name, tag = arg.split('=')
    d = np.load(f'{_cp.ISAACLAB}/scripts/sim_log_{tag}_r.npz'); cmd, q, qd = d['cmd'], d['q'], d['qd']
    for lo, hi in ((0.45, 0.70), (0.90, 1.05)):
        mk = (cmd[..., 0] >= lo) & (cmd[..., 0] < hi) & (np.abs(cmd[..., 1]) < 0.1) & (np.abs(cmd[..., 2]) < 0.2)
        x = q[mk][:, [0, 3, 6, 9]] @ M.T * 57.3
        xd = qd[mk][:, [0, 3, 6, 9]] @ M.T
        print(f'{name} {lo}: mode mean deg', np.round(x.mean(0), 1), '| std', np.round(x.std(0), 1), '| abs p99', np.round(np.percentile(np.abs(x), 99, 0), 1),
              '| speed rms rad/s', np.round(np.sqrt((xd ** 2).mean(0)), 2))
