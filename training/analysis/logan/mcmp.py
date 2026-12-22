"""Closed-loop comparison of sim model variants against the robot, one policy, command 0.45-0.70 m/s straight:
speed, body rates, body tilt swing, joint reading swing, joint speed as the policy sees it (sim: qd_enc when the log
has it), reading lag behind the command, worst body tilt.
Usage: python mcmp.py NAME=<sim tag>[,<sim tag>...]:<robot log[,log]> ..."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
from anlib import load
_a = sys.argv; sys.argv = [_a[0]]
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'enc_walk.py')).read().split('for arg in sys.argv')[0].split('from anlib import load')[1])
sys.argv = _a


def one(q, qd, tgt, g, w, valid, acc):
    idx = np.where(valid)[0]
    if len(idx) < 100: return
    acc['w'].append(np.sqrt((w[idx] ** 2).mean(0)))
    acc['tilt'].append(np.degrees(np.arcsin(np.clip(g[idx, :2], -1, 1))).std(0)[::-1])
    acc['swing'].append((np.degrees(np.percentile(q[idx], 95, 0) - np.percentile(q[idx], 5, 0))).reshape(4, 3).mean(0))
    acc['qd'].append(np.sqrt((qd[idx] ** 2).mean(0)).reshape(4, 3).mean(0))
    up = -g[idx, 2] / np.linalg.norm(g[idx], axis=-1)
    acc['worst'].append(np.degrees(np.arccos(np.clip(up, -1, 1))).max())
    la = {k: [[], [], []] for k in ('lag', 'ratio', 'err', 'amp')}; stats(q, tgt, valid, la)
    acc['lag'].append([np.median(la['lag'][i]) for i in range(3)])


def show(name, acc, v):
    m = lambda k: np.mean(acc[k], axis=0)
    f = lambda x, p=2: ' '.join(f'{y:.{p}f}' for y in x)
    print(f'  {name:18s} speed {v:.2f} | rate r/p/y {f(m("w"))} | tilt r/p {f(m("tilt"), 1)} | reading swing r/h/k {f(m("swing"), 0)} | speed seen r/h/k {f(m("qd"))} | lag ms {f(m("lag"), 0)} | worst tilt {np.max(acc["worst"]):.0f}')


for arg in sys.argv[1:]:
    name, rest = arg.split('='); tags, bases = rest.split(':')
    print(name)
    keys = ('w', 'tilt', 'swing', 'qd', 'worst', 'lag')
    acc = {k: [] for k in keys}; vv = []
    for b in bases.split(','):
        with contextlib.redirect_stdout(io.StringIO()):
            L, _ = load(b)
        cmd, mode = L['cmd'], L['mode']
        st = np.ones(len(cmd), bool); c = 0
        for i in range(1, len(cmd)):
            c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = c >= 25
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
        one(L['q'], L['qd'], L['tgt'], L['g'], L['w'], valid, acc)
        if 'odo' in L: vv.append(L['odo'][valid, 0].mean())
    show('ROBOT', acc, np.mean(vv) if vv else float('nan'))
    for tag in tags.split(','):
        acc = {k: [] for k in keys}; vv = []
        d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); T, N = d['q'].shape[:2]
        qdk = 'qd_enc' if 'qd_enc' in d.files else 'qd'
        for r in range(N):
            cmd = d['cmd'][:, r]
            m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
            held = np.zeros(T, bool); c = 0
            for i in range(T): c = c + 1 if m[i] else 0; held[i] = c >= 75
            one(d['q_enc'][:, r], d[qdk][:, r], d['tgt'][:, r], d['g'][:, r], d['w'][:, r], held, acc)
            if held.sum() >= 100: vv.append(d['v'][held, r, 0].mean())
        show('sim ' + tag.replace('fix1c_', ''), acc, np.mean(vv))
