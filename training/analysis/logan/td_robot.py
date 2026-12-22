"""Touchdown metrics (varcmp) of single robot logs with a looser steady-command filter (short joystick bursts).
Usage: python td_robot.py NAME=log_base[,log_base...] ...   bands and filter below."""
import sys, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
HOLD = 25          # steps the command must be steady (0.5 s)
BANDS = ((0.30, 0.45), (0.45, 0.70), (0.70, 1.05), (-0.70, -0.25))
for arg in sys.argv[1:]:
    name, bases = arg.split('=')
    for lo, hi in BANDS:
        acc = V.new_acc(); tot = 0
        for base in bases.split(','):
            L, _ = load(base); q, qd, g, cmd, mode = L['q'], L['qd'], L['g'], L['cmd'], L['mode']
            st = np.ones(len(q), bool); run = 0
            for i in range(1, len(q)):
                run = run + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = run >= HOLD
            valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= lo) & (cmd[:, 0] < hi)
            tot += valid.sum(); V.metrics_from(q, qd, g, valid, acc)
        try:
            s = V.summary(acc)
        except Exception as e:
            print(f'{name:12s} cmd {lo:5.2f}..{hi:5.2f}  {tot * 0.02:5.1f} s  -'); continue
        ks = [k for k in ('n', 'ang', 'over', 'vz', 'apex', 'vx', 'swing') if k in s[0]]
        print(f'{name:12s} cmd {lo:5.2f}..{hi:5.2f}  {tot * 0.02:5.1f} s | ' + ' | '.join(
            k + ' ' + '/'.join((f'{s[l][k]:.2f}' if k in ('vz', 'vx') else f'{s[l][k]:.0f}' if k in ('n', 'ang') else f'{s[l][k]:.1f}') for l in range(4)) for k in ks))
