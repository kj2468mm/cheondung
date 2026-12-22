"""Scan default-clock logs: per file steps, time range, roll tracking error (FL, FR, RL, RR), heat, command."""
import glob, sys, zipfile
import numpy as np
R = [0, 3, 6, 9]                      # roll joints in policy order: FL, FR, RL, RR
files = sorted(glob.glob('/home/pi/rl/rl_log_20250909_*'))
print('file  steps  t0-t1  key_heat  roll err rms FL FR RL RR [deg]  roll err last 2 s max  heat max  |cmd| mean  inode-order')
for f in files:
    try:
        d = np.load(f)
        t = d['t']; q = d['q']; tg = d['tgt']
        e = np.degrees(tg[:, R] - q[:, R])
        rms = np.sqrt((e ** 2).mean(0))
        last = np.abs(e[t > t[-1] - 2.0]).max(0)
        heat = float(d['heat'].max()) if 'heat' in d.files else -9
        cmd = float(np.abs(d['cmd'][:, 0]).mean()) if 'cmd' in d.files else -9
        iqn = len(d['iq_t']) if 'iq_t' in d.files else -1
        print(f"{f[21:]:44s} {len(t):6d} {t[0]:7.1f}-{t[-1]:7.1f} rms {rms[0]:5.2f} {rms[1]:5.2f} {rms[2]:5.2f} {rms[3]:5.2f}"
              f"  last {last[0]:5.1f} {last[1]:5.1f} {last[2]:5.1f} {last[3]:5.1f}  heat {heat:6.1f} cmd {cmd:4.2f} iq {iqn}")
    except Exception as ex:
        print(f"{f[21:]:44s} unreadable: {type(ex).__name__} {str(ex)[:60]}")
