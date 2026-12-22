# Round report: touchdown metrics + speed tracking (matched env sim_log) and terrain / push ratios vs 29600
# usage: python3 round_report.py <name>=<simlog_tag>:<terrainM_tag>:<terrain8_tag> ...   (terrain8 may be '-')
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, re, os, numpy as np
sys.path.insert(0, f'{_cp.WREP}')
import fullcmp as F
D = f'{_cp.ISAAC_SCRIPTS}'

def tracking(tag):
    d = np.load(f'{D}/sim_log_{tag}_r.npz'); cmd = d['cmd']; v = d['v']; T, N = cmd.shape[:2]; out = []
    for lo, hi in [(0.45, 0.70), (0.9, 1.05), (-0.6, -0.3)]:
        m = (cmd[..., 0] >= lo) & (cmd[..., 0] < hi) & (np.abs(cmd[..., 1]) < 0.05) & (np.abs(cmd[..., 2]) < 0.1)
        held = np.zeros_like(m)
        for r in range(N):
            k = 0
            for i in range(T): k = k + 1 if m[i, r] else 0; held[i, r] = k >= 75
        out.append(np.mean(v[..., 0][held]) / np.mean(cmd[..., 0][held]))
    return out

def stand_roll(tag):
    """Standing at a zero command after walking: % of time with a foot in the air (>= 1 s into the stop, and
    >= 3 s where the log has such a long stop) and joint speed rms; |roll| p99 [deg] of the worst leg at
    0.45-0.70 and 0.9-1.05 m/s forward. Added 2026-12-10 (31600 stepped in place and splayed on the robot)."""
    d = np.load(f'{D}/sim_log_{tag}_r.npz'); cmd, q, qd, ct = d['cmd'], d['q'], d['qd'], d['contact']; T, N = cmd.shape[:2]
    zero = np.abs(cmd).max(axis=2) < 0.02; age = np.zeros((T, N), int)
    for k in range(1, T): age[k] = np.where(zero[k], age[k - 1] + 1, 0)
    moved = np.maximum.accumulate(~zero, axis=0); out = []
    for n in (50, 150):
        mk = (age >= n) & moved
        out += [100 * (ct[mk].sum(axis=1) < 4).mean(), np.sqrt((qd[mk] ** 2).mean())] if mk.sum() > 50 else [float('nan')] * 2
    for lo, hi in ((0.45, 0.70), (0.9, 1.05)):
        mk = (cmd[..., 0] >= lo) & (cmd[..., 0] < hi) & (np.abs(cmd[..., 1]) < 0.1) & (np.abs(cmd[..., 2]) < 0.2)
        out.append(np.percentile(np.abs(np.degrees(q[mk][:, [0, 3, 6, 9]])), 99, axis=0).max())
    return out

def terrain(tag):
    res = {}
    for suf in ('', '_p'):
        p = f'{D}/terrain_eval_{tag}{suf}_log.txt'
        if not os.path.exists(p): continue
        for line in open(p):
            m = re.match(r'\[(\w+) (\w+)\s*\] all levels: fell (\d+) %, ratio ([\d.]+)', line)
            if m: res[('push ' if suf else '') + f'{m.group(1)} {m.group(2)}'] = (float(m.group(4)), int(m.group(3)))
    return res

if __name__ == '__main__':
    r = F.robot(); rows = []
    for a in sys.argv[1:]:
        name, spec = a.split('='); sl, tm, t8 = spec.split(':')
        s = F.sim(sl); rows.append((name, s, tracking(sl), terrain(tm), terrain(t8) if t8 != '-' else {}))
    print(F.line('ROBOT', r))
    for name, s, tr, tm, t8 in rows:
        print(F.line(name[:14], s, r) + f" | v/cmd {tr[0]:.2f}/{tr[1]:.2f}/{tr[2]:.2f}")
    print('standing after walking: foot in the air % / joint speed rms, >= 1 s into the stop | same >= 3 s in | |roll| p99 deg worst leg at 0.45-0.70 | at 0.9-1.05')
    for name, s, tr, tm, t8 in rows:
        sl = dict(a.split('=') for a in sys.argv[1:])[name].split(':')[0]; x = stand_roll(sl)
        print(f'{name[:14]:14s} {x[0]:3.0f} % / {x[1]:.2f} | {x[2]:3.0f} % / {x[3]:.2f} | {x[4]:4.1f} | {x[5]:4.1f}')
    keys = ['flat fwd', 'flat back', 'flat side', 'stairs_up fwd', 'stairs_down fwd', 'slope_up fwd', 'push flat fwd', 'push flat back']
    print('terrain (matched env) ratio/fell%: ' + ' | '.join(keys))
    for name, s, tr, tm, t8 in rows:
        print(f'{name[:14]:14s} ' + ' | '.join(f"{tm[k][0]:.2f}/{tm[k][1]}" if k in tm else '  -  ' for k in keys))
    if any(t8 for *_, t8 in rows):
        print('terrain (S2R8 env):')
        for name, s, tr, tm, t8 in rows:
            if t8: print(f'{name[:14]:14s} ' + ' | '.join(f"{t8[k][0]:.2f}/{t8[k][1]}" if k in t8 else '  -  ' for k in keys))
