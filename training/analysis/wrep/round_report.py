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
    keys = ['flat fwd', 'flat back', 'flat side', 'stairs_up fwd', 'stairs_down fwd', 'slope_up fwd', 'push flat fwd', 'push flat back']
    print('terrain (matched env) ratio/fell%: ' + ' | '.join(keys))
    for name, s, tr, tm, t8 in rows:
        print(f'{name[:14]:14s} ' + ' | '.join(f"{tm[k][0]:.2f}/{tm[k][1]}" if k in tm else '  -  ' for k in keys))
    if any(t8 for *_, t8 in rows):
        print('terrain (S2R8 env):')
        for name, s, tr, tm, t8 in rows:
            if t8: print(f'{name[:14]:14s} ' + ' | '.join(f"{t8[k][0]:.2f}/{t8[k][1]}" if k in t8 else '  -  ' for k in keys))
