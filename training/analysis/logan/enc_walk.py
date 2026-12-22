"""Encoder reading vs command while walking (command 0.45-0.70 m/s straight), sim log vs robot log:
per joint type the lag of the reading behind the target [ms] (peak of the cross-correlation), the amplitude ratio
reading / target (std) and the rms of target - reading [deg]. Checks the encoder model of the sim in closed loop.
Usage: python enc_walk.py NAME=<sim tag>[,<sim tag>...]:<robot log[,log]> ..."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib, numpy as np
from anlib import load


def runs(valid, n=100):
    out = []; i = 0; T = len(valid)
    while i < T:
        if valid[i]:
            j = i
            while j < T and valid[j]: j += 1
            if j - i >= n: out.append((i, j))
            i = j
        else: i += 1
    return out


def lag_ms(t, q):
    """Lag of q behind t for one joint over one run: cross-correlation peak, parabolic sub-step."""
    t = t - t.mean(); q = q - q.mean(); K = 12
    c = np.array([np.dot(t[:len(t) - k], q[k:]) for k in range(K)])
    k = int(np.argmax(c))
    if 0 < k < K - 1:
        d = c[k - 1] - 2 * c[k] + c[k + 1]
        k = k + (0.5 * (c[k - 1] - c[k + 1]) / d if d != 0 else 0.0)
    return k * 20.0


def stats(q, tgt, valid, acc):
    for a, b in runs(valid):
        for j in range(12):
            acc['lag'][j % 3].append(lag_ms(tgt[a:b, j], q[a:b, j]))
            acc['ratio'][j % 3].append(q[a:b, j].std() / max(tgt[a:b, j].std(), 1e-9))
            acc['err'][j % 3].append(np.degrees(tgt[a:b, j] - q[a:b, j]).std())
            acc['amp'][j % 3].append(np.degrees(np.percentile(q[a:b, j], 95) - np.percentile(q[a:b, j], 5)))


def show(name, acc):
    f = lambda k: '  '.join(f'{np.median(acc[k][i]):6.2f}' if k != 'lag' else f'{np.median(acc[k][i]):6.0f}' for i in range(3))
    print(f'  {name:22s} lag ms {f("lag")}   reading/target {f("ratio")}   target-reading std deg {f("err")}   reading swing deg {f("amp")}')


for arg in sys.argv[1:]:
    name, rest = arg.split('='); tags, bases = rest.split(':')
    print(f'{name}  (roll  hip  knee)')
    acc = {k: [[], [], []] for k in ('lag', 'ratio', 'err', 'amp')}
    for b in bases.split(','):
        with contextlib.redirect_stdout(io.StringIO()):
            L, _ = load(b)
        cmd, mode = L['cmd'], L['mode']
        st = np.ones(len(cmd), bool); c = 0
        for i in range(1, len(cmd)):
            c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = c >= 25
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
        stats(L['q'], L['tgt'], valid, acc)
    show('ROBOT', acc)
    for tag in tags.split(','):
        acc = {k: [[], [], []] for k in ('lag', 'ratio', 'err', 'amp')}
        d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); T, N = d['q'].shape[:2]
        for r in range(N):
            cmd = d['cmd'][:, r]
            m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
            held = np.zeros(T, bool); c = 0
            for i in range(T): c = c + 1 if m[i] else 0; held[i] = c >= 75
            stats(d['q_enc'][:, r], d['tgt'][:, r], held, acc)
        show('sim ' + tag, acc)
