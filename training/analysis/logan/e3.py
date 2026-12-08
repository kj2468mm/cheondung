# E3 stops 11-30 logs (4 fixed logs): when FL hip / knee encoders froze before each stop, last 30 steps, last Get_Iq answers.
import numpy as np
from anlib import load, NAMES, NODE
for b in ['rl_log_20261130_174200', 'rl_log_20261130_210319', 'rl_log_20261130_210539', 'rl_log_20261130_212508']:
    L, _ = load(b); t = L['t']; q = L['q']; qd = L['qd']; tg = L['tgt']; n = len(t)
    print(f'\n=== {b}  end t {t[-1]:.2f}')
    for i in (1, 2):   # FL hip, FL knee
        dq = np.nonzero(np.diff(q[:, i]) != 0)[0]
        print(f'  {NAMES[i]}: last change at step {dq[-1]+1} (t {t[dq[-1]+1]:.2f}), frozen {n-1-(dq[-1]+1)} steps')
    # other joints last changes
    print('  others last-change gap:', [int(n-1-(np.nonzero(np.diff(q[:, i]) != 0)[0][-1]+1)) for i in range(12)])
    k0 = n - 30
    print('  last 30 steps FL_hip q, qd, tgt-q [deg, deg/s]:')
    for j in range(k0, n, 3):
        print(f'   t {t[j]:7.2f}  hip q {np.degrees(q[j,1]):7.2f} qd {np.degrees(qd[j,1]):7.1f} err {np.degrees(tg[j,1]-q[j,1]):6.2f} | '
              f'knee q {np.degrees(q[j,2]):7.2f} qd {np.degrees(qd[j,2]):7.1f} err {np.degrees(tg[j,2]-q[j,2]):6.2f} | mode {L["mode"][j]:.0f}')
    if 'iq_t' in L:
        for i in L['iq_nodes_policy']:
            m = L['iq_node'] == NODE[i]; tt = L['iq_t'][m]; v = L['iq_meas'][m]; s = L['iq_set'][m]
            sel = tt > t[-1] - 1.5
            print(f'  {NAMES[i]} iq last answer t {tt[-1]:.2f}; last 1.5 s meas max {np.abs(v[sel]).max() if sel.any() else 0:.1f} A; tail', np.round(v[-6:],1))
