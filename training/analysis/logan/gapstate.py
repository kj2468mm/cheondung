"""Closed-loop state statistics, sim log vs robot log of one policy, command 0.45-0.70 m/s straight:
body rates, gravity vector swing, joint speed roughness, stance tracking error / height, gait timing.
Usage: python gapstate.py NAME=<sim tag>:<robot log[,log]> ..."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load


def stats(q, qd, tgt, g, w, a, valid, acc):
    if valid.sum() < 100: return
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    h = np.einsum('...lk,...k->...l', V.feet(q), up) * 1000
    idx = np.where(valid)[0]
    acc['w'].append(np.sqrt((w[idx] ** 2).mean(0))); acc['g'].append(np.degrees(np.arcsin(np.clip(g[idx, :2], -1, 1))).std(0))
    acc['gm'].append(np.degrees(np.arcsin(np.clip(g[idx, :2], -1, 1))).mean(0))
    acc['qd'].append(np.sqrt((qd[idx].reshape(-1, 4, 3) ** 2).mean((0, 1))))
    acc['rough'].append(np.abs(np.diff(qd, axis=0))[idx[:-1]].reshape(-1, 4, 3).mean((0, 1)))
    acc['astep'].append(np.abs(np.diff(a, axis=0))[idx[:-1]].reshape(-1, 4, 3).mean((0, 1)))
    acc['amp'].append((np.percentile(tgt[idx], 95, 0) - np.percentile(tgt[idx], 5, 0)).reshape(4, 3))
    acc['qamp'].append((np.percentile(q[idx], 95, 0) - np.percentile(q[idx], 5, 0)).reshape(4, 3))
    for li in range(4):
        s = list(V.STANCE[li]); rel = h[:, li] - h[:, s].mean(1)
        st = valid & (rel < 3)
        if st.sum() > 50:
            acc['st_knee'].append(np.degrees(tgt[st, li * 3 + 2] - q[st, li * 3 + 2]).mean())
            acc['st_hip'].append(np.degrees(tgt[st, li * 3 + 1] - q[st, li * 3 + 1]).mean())
        acc['duty'].append(st.sum() / max(valid.sum(), 1))
        td = [j for j in V.touchdowns(rel, valid)]
        if len(td) > 3: acc['period'].append(np.median(np.diff(td)) * 0.02)
    acc['height'].append(-np.sort(h[idx], axis=1)[:, :2].mean())


def show(name, acc, v):
    m = lambda k: np.mean(acc[k], axis=0)
    print(f'\n=== {name}   speed {v:.2f} m/s')
    print(f'  body rate rms roll/pitch/yaw [rad/s]   {np.round(m("w"), 2)}')
    print(f'  body tilt swing roll/pitch [deg std]   {np.round(m("g")[::-1], 2)}   mean {np.round(m("gm")[::-1], 1)}')
    print(f'  joint speed rms roll/hip/knee [rad/s]  {np.round(m("qd"), 2)}   step-to-step change {np.round(m("rough"), 2)}')
    print(f'  action change per step roll/hip/knee   {np.round(m("astep"), 3)}')
    print(f'  target swing p5-p95 hip/knee [deg] FL FR RL RR  {np.round(np.degrees(m("amp"))[:, 1], 0)} / {np.round(np.degrees(m("amp"))[:, 2], 0)}')
    print(f'  joint  swing p5-p95 hip/knee [deg] FL FR RL RR  {np.round(np.degrees(m("qamp"))[:, 1], 0)} / {np.round(np.degrees(m("qamp"))[:, 2], 0)}')
    print(f'  stance target-measured knee / hip [deg] {np.mean(acc["st_knee"]):.1f} / {np.mean(acc["st_hip"]):.1f}   body height {np.mean(acc["height"]):.0f} mm')
    print(f'  stride period {np.mean(acc["period"]):.2f} s   stance share {np.mean(acc["duty"]):.2f}   stride length {v * np.mean(acc["period"]) * 1000:.0f} mm')


for arg in sys.argv[1:]:
    name, rest = arg.split('='); tag, bases = rest.split(':')
    acc = {k: [] for k in ('w', 'g', 'gm', 'qd', 'rough', 'astep', 'amp', 'qamp', 'st_knee', 'st_hip', 'duty', 'period', 'height')}; vv = []
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); T, N = d['q'].shape[:2]
    for r in range(N):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(T, bool); c = 0
        for i in range(T): c = c + 1 if m[i] else 0; held[i] = c >= 75
        stats(d['q_enc'][:, r], d['qd'][:, r], d['tgt'][:, r], d['g'][:, r], d['w'][:, r], d['a'][:, r], held, acc)
        if held.sum() >= 100: vv.append(d['v'][held, r, 0].mean())
    show(name + ' SIM', acc, np.mean(vv))
    acc = {k: [] for k in acc}; vv = []
    for b in bases.split(','):
        L, _ = load(b); cmd, mode = L['cmd'], L['mode']
        st = np.ones(len(cmd), bool); c = 0
        for i in range(1, len(cmd)):
            c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = c >= 25
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
        stats(L['q'], L['qd'], L['tgt'], L['g'], L['w'], L['a'], valid, acc)
        if valid.sum() >= 100 and 'odo' in L: vv.append(L['odo'][valid, 0].mean())
    show(name + ' ROBOT', acc, np.mean(vv) if vv else float('nan'))
