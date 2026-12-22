"""Touchdown sim-to-real gap: the same FK touchdown analysis on a sim log and on robot logs of one policy.
Usage: python gapdiag.py NAME=<sim_log tag or '-'>:<robot log base[,base...]> ...
Per leg, medians over the touchdowns at command 0.45-0.70 m/s (straight): descent speed from the logged joint
speeds (vz_qd, the round_report number) and from differences of the joint angles (vz_fd), the same for the
target path (vz_tgt), apex, swing time, body drop speed at touchdown (stance feet rising relative to the body),
knee / hip tracking error (target - measured) before touchdown, and mean profiles of the last 10 steps."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
LEG = ('FL', 'FR', 'RL', 'RR'); K = 10; DT = 0.02


def new(): return {li: {k: [] for k in ('vz_qd', 'vz_fd', 'vz_tgt', 'apex', 'apex_tgt', 'swing', 'body', 'e_knee', 'e_hip', 'prof_h', 'prof_ht', 'prof_v', 'prof_ek', 'qdn')} for li in range(4)}


def run(q, qd, tgt, g, valid, acc):
    P, Pt = V.feet(q), V.feet(tgt)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    h = np.einsum('...lk,...k->...l', P, up); ht = np.einsum('...lk,...k->...l', Pt, up)
    hq = np.einsum('...lk,...k->...l', V.feet_vel(q, qd), up)
    T = len(q)
    for li in range(4):
        s = list(V.STANCE[li])
        base = h[:, s].mean(1)
        rel = (h[:, li] - base) * 1000; relt = (ht[:, li] - base) * 1000
        vq = hq[:, li] - hq[:, s].mean(1)
        for j in V.touchdowns(rel, valid):
            if j < K + 4 or j + 3 >= T or not valid[j - K:j + 1].all(): continue
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            a = acc[li]
            a['vz_qd'].append(-vq[j - 3:j].min())
            fd = np.diff(rel[j - 4:j + 1]) / 1000 / DT
            a['vz_fd'].append(-fd.min())
            a['vz_tgt'].append(-(np.diff(relt[j - 5:j + 1]) / 1000 / DT).min())
            a['apex'].append(rel[k:j].max()); a['apex_tgt'].append(relt[k:j].max()); a['swing'].append((j - k) * DT)
            a['body'].append(-(base[j] - base[j - 3]) / (3 * DT))      # > 0: stance feet come up = body sinks
            a['e_knee'].append(np.degrees(tgt[j - 4:j, li * 3 + 2] - q[j - 4:j, li * 3 + 2]).mean())
            a['e_hip'].append(np.degrees(tgt[j - 4:j, li * 3 + 1] - q[j - 4:j, li * 3 + 1]).mean())
            a['prof_h'].append(rel[j - K:j + 3]); a['prof_ht'].append(relt[j - K:j + 3])
            a['prof_v'].append(np.gradient(rel[j - K:j + 3]) / 1000 / DT)
            a['prof_ek'].append(np.degrees(tgt[j - K:j + 3, li * 3 + 2] - q[j - K:j + 3, li * 3 + 2]))
            a['qdn'].append(np.abs(np.diff(qd[j - K:j, li * 3 + 2], 2)).mean())


def sim(tag):
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'); T, N = d['q'].shape[:2]; acc = new(); vv = []
    for r in range(N):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(T, bool); c = 0
        for i in range(T): c = c + 1 if m[i] else 0; held[i] = c >= 75
        run(d['q_enc'][:, r], d['qd'][:, r], d['tgt'][:, r], d['g'][:, r], held, acc)
        if held.any(): vv.append(d['v'][held, r, 0].mean())
    return acc, float(np.mean(vv))


def robot(bases):
    acc = new(); vv = []
    for b in bases.split(','):
        L, _ = load(b); q, qd, g, cmd, mode, tgt = L['q'], L['qd'], L['g'], L['cmd'], L['mode'], L['tgt']
        st = np.ones(len(q), bool); c = 0
        for i in range(1, len(q)):
            c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = c >= 25
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
        run(q, qd, tgt, g, valid, acc)
        if valid.any() and 'odo' in L: vv.append(L['odo'][valid, 0].mean())
    return acc, float(np.mean(vv)) if vv else float('nan')


def show(name, acc, v):
    n = [len(acc[li]['vz_qd']) for li in range(4)]
    print(f'\n=== {name}  touchdowns {n}  mean speed {v:.2f} m/s')
    if min(n) == 0: return
    med = lambda k: ' / '.join(f'{np.median(acc[li][k]):6.2f}' for li in range(4))
    for k, lab in (('vz_qd', 'descent speed, joint speeds [m/s]'), ('vz_fd', 'descent speed, angle differences [m/s]'),
                   ('vz_tgt', 'descent speed of the target path [m/s]'), ('apex', 'apex [mm]'), ('apex_tgt', 'apex of the target path [mm]'),
                   ('swing', 'swing time [s]'), ('body', 'body sink speed at touchdown [m/s]'),
                   ('e_knee', 'knee target - measured, last 4 steps [deg]'), ('e_hip', 'hip target - measured, last 4 steps [deg]'),
                   ('qdn', 'knee speed roughness')):
        print(f'  {lab:46s} {med(k)}')
    for li in (0, 3):
        a = acc[li]
        print(f'  {LEG[li]} mean profile, steps -{K}..+2 (touchdown = 0):')
        for k, lab in (('prof_h', 'height mm '), ('prof_ht', 'target mm '), ('prof_v', 'vz m/s    '), ('prof_ek', 'knee err d')):
            print('    ' + lab + ' '.join(f'{x:6.1f}' if k != 'prof_v' else f'{x:6.2f}' for x in np.mean(a[k], axis=0)))

def compact(tags):
    """python gapdiag.py --sim tag tag ... : one line per sim log (re-ranking of checkpoints)."""
    print(f'{"tag":28s} | vz sample (old) FL/FR/RL/RR | vz by angle diff      | vz of target path     | apex mm         | apex / target apex  | mean fd')
    for tag in tags:
        try:
            acc, v = sim(tag)
        except Exception as e:
            print(f'{tag:28s} | {type(e).__name__} {e}'); continue
        m = lambda k: [float(np.median(acc[li][k])) for li in range(4)]
        f = lambda xs, p=2: '/'.join(f'{x:.{p}f}' for x in xs)
        a, at = m('apex'), m('apex_tgt')
        print(f'{tag:28s} | {f(m("vz_qd")):22s} | {f(m("vz_fd")):21s} | {f(m("vz_tgt")):21s} | {f(a, 0):15s} | {f([x / y for x, y in zip(a, at)]):19s} | {np.mean(m("vz_fd")):.2f}')


if len(sys.argv) > 1 and sys.argv[1] == '--sim':
    compact(sys.argv[2:])
else:
    for arg in sys.argv[1:]:
        name, rest = arg.split('=')
        tag, bases = rest.split(':')
        if tag != '-':
            show(name + ' SIM', *sim(tag))
        show(name + ' ROBOT', *robot(bases))
