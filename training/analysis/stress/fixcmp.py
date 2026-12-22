"""Key numbers of sim logs (cheondung_sim_log.py, profile robot and profile stand) side by side.
Usage: python fixcmp.py <label>=<robot-profile tag>[:<stand-profile tag>] ...
Robot profile: v/cmd at 0.46 fwd, 1.0 fwd, 0.46 back (from 1.5 s into each segment), |body roll| p99 [deg] at 0.46 / 1.0,
body pitch mean at 0.46 [deg], foot apex p95 [mm] FL FR RL RR at 0.46, standing in the last stop from 3 s on: share of
time with any foot in the air [%], joint speed rms [rad/s], roll gap (target - encoder reading) [deg] and sum I^2 [A^2].
Stand profile (60 s standing): the same standing numbers from 20 s into the stop."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np
D = _cp.ISAACLAB + "/scripts"; R = [0, 3, 6, 9]; K = 24.2
SEG = [(2.0, 0, 0, 0), (6.0, 0.46, 0, 0), (2.0, 0, 0, 0), (6.0, -0.46, 0, 0), (2.0, 0, 0, 0), (4.0, 1.0, 0, 0), (2.0, 0, 0, 0),
       (4.0, -1.0, 0, 0), (2.0, 0, 0, 0), (4.0, 0, 0.4, 0), (2.0, 0, 0, 0), (4.0, 0, 0, 1.6), (8.0, 0, 0, 0)]
def win(i, skip=1.5):
    t0 = sum(s[0] for s in SEG[:i]); return t0 + skip, t0 + SEG[i][0]
def stand(s, a, b):
    t = s['t']; m = (t >= a) & (t < b)
    qe = s['q_enc'] if 'q_enc' in s.files else s['q']
    gap = np.degrees(s['tgt'] - qe)[m][:, :, R]; A = np.radians(np.abs(gap)) * K
    air = (~(s['contact'][m] > 0.5)).any(-1).mean() * 100
    qd = np.sqrt((s['qd'][m] ** 2).mean())
    return f"air {air:4.1f} %  qd {qd:.2f}  roll gap " + " ".join(f"{x:5.1f}" for x in gap.mean((0, 1))) + f"  sum I^2 {(A ** 2).sum(-1).mean():5.1f} A^2 (p90 robot {np.percentile((A ** 2).sum(-1).mean(0), 90):5.1f})"
for arg in sys.argv[1:]:
    lab, tags = arg.split("="); tg = tags.split(":")
    s = np.load(f"{D}/sim_log_{tg[0]}.npz"); t = s['t']
    def seg(i):
        a, b = win(i); return (t >= a) & (t < b)
    v = s['v'][..., 0]; g = s['g']
    roll = np.degrees(np.arcsin(np.clip(g[..., 1], -1, 1))); pitch = np.degrees(np.arcsin(np.clip(-g[..., 0], -1, 1)))
    f = seg(1); bk = seg(3); fast = seg(5)
    fz = s['foot_z'][f] * 1000
    print(f"\n{lab} ({tg[0]})")
    print(f"  v/cmd 0.46 {v[f].mean() / 0.46:.2f}  1.0 {v[fast].mean():.2f}  back {v[bk].mean() / -0.46:.2f} | |roll| p99 0.46 {np.percentile(np.abs(roll[f]), 99):4.1f}  1.0 {np.percentile(np.abs(roll[fast]), 99):4.1f} | pitch mean 0.46 {pitch[f].mean():+.1f}  1.0 {pitch[fast].mean():+.1f} | apex p95 mm "
          + " ".join(f"{np.percentile(fz[..., i], 95) - np.percentile(fz[..., i], 5):3.0f}" for i in range(4)) + f" | fell {(g[..., 2] > -0.5).any(0).mean() * 100:.0f} %")
    a0 = sum(x[0] for x in SEG[:12]); print("  last stop 3-8 s : " + stand(s, a0 + 3.0, a0 + 8.0))
    if len(tg) > 1:
        s2 = np.load(f"{D}/sim_log_{tg[1]}.npz"); print("  standing 20-60 s: " + stand(s2, 26.0, 66.0))
