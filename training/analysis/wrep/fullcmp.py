# Closed-loop sim vs robot: touchdown (angle, overshoot, vz, apex), target-cross -> TD, stance sag, knee error, speed
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, os, pickle, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load
ROBOT_LOGS = ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']

def extra(q, qd, g, tgt, valid, acc):
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, _, _ = V.frames(g, P, Vv)
    Pt = V.feet(tgt); ht, _, _ = V.frames(g, Pt, Vv)
    for li in range(4):
        s = list(V.STANCE[li]); rel = (h[:, li] - h[:, s].mean(1)) * 1000; relt = (ht[:, li] - h[:, s].mean(1)) * 1000
        for j in V.touchdowns(rel, valid):
            if j < 20 or not valid[j - 20:j + 1].all(): continue
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            c = j
            while c > k and relt[c] < 0: c -= 1
            acc['tcross'].append((j - c) * 20)
    o = np.argsort(h, 1); lo2 = o[:, :2]
    hm = np.take_along_axis(h, lo2, 1).mean(1); htm = np.take_along_axis(ht, lo2, 1).mean(1)
    gap = np.take_along_axis(h, o[:, 2:3], 1)[:, 0] - hm
    sel = valid & (gap > 0.015)
    acc['height'].append(-hm[sel] * 1000); acc['sag'].append((hm[sel] - htm[sel]) * 1000)
    for li in range(4):
        st = sel & ((lo2[:, 0] == li) | (lo2[:, 1] == li))
        acc['ek'].append(np.degrees(tgt[st, 3 * li + 2] - q[st, 3 * li + 2]))

def summ(td, acc):
    out = {f'{k}{li}': td[li][k] for li in range(4) for k in ('ang', 'over', 'vz', 'apex')}
    out.update(tcross=np.median(acc['tcross']), height=np.median(np.concatenate(acc['height'])),
               sag=np.median(np.concatenate(acc['sag'])), ek=np.median(np.concatenate(acc['ek'])))
    return out

def robot():
    cp = f'{_cp.CACHE}/robot_ref_full.pkl'
    if os.path.exists(cp): return pickle.load(open(cp, 'rb'))
    td = V.robot_ref(); acc = {k: [] for k in ('tcross', 'height', 'sag', 'ek')}
    for base in ROBOT_LOGS:
        L, _ = load(base); cmd, mode = L['cmd'], L['mode']
        valid = (mode == 0) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 2]) < 0.1) & (np.abs(cmd[:, 1]) < 0.05)
        extra(L['q'], L['qd'], L['g'], np.asarray(L['tgt']), valid, acc)
    r = summ(td, acc); pickle.dump(r, open(cp, 'wb')); return r

def sim(tag):
    cp = f'{_cp.CACHE}/simref_{tag}.pkl'
    p = f'{_cp.ISAAC_SCRIPTS}/sim_log_{tag}_r.npz'
    if os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(p): return pickle.load(open(cp, 'rb'))
    td = V.sim_metrics(p); d = np.load(p); acc = {k: [] for k in ('tcross', 'height', 'sag', 'ek')}
    for r in range(d['q'].shape[1]):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(len(m), bool); k = 0
        for i in range(len(m)): k = k + 1 if m[i] else 0; held[i] = k >= 75
        extra(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], d['tgt'][:, r], held, acc)
    out = summ(td, acc); pickle.dump(out, open(cp, 'wb')); return out

SC = {'ang': 30, 'over': 5, 'vz': 0.1, 'apex': 5}
def dist(s, r):
    e = [(s[f'{k}{li}'] - r[f'{k}{li}']) / sc for li in range(4) for k, sc in SC.items()]
    e += [(s['tcross'] - r['tcross']) / 20, (s['sag'] - r['sag']) / 3]
    return float(np.sqrt(np.mean(np.square(e))))

def line(name, s, r=None):
    d = f'd {dist(s, r):4.2f}' if r else '      '
    return (f"{name:14s} {d} | ang {'/'.join(f'{s[f'ang{li}']:3.0f}' for li in range(4))} | over {'/'.join(f'{s[f'over{li}']:4.1f}' for li in range(4))}"
            f" | vz {'/'.join(f'{s[f'vz{li}']:4.2f}' for li in range(4))} | apex {'/'.join(f'{s[f'apex{li}']:4.1f}' for li in range(4))}"
            f" | tcross {s['tcross']:3.0f} | sag {s['sag']:4.1f} | knee err {s['ek']:5.1f}")

if __name__ == '__main__':
    r = robot(); print(line('ROBOT', r))
    rows = [(t, sim(t)) for t in sys.argv[1:] if os.path.exists(f'{_cp.ISAAC_SCRIPTS}/sim_log_{t}_r.npz')]
    for t, s in sorted(rows, key=lambda x: dist(x[1], r)): print(line(t.replace('s2r9b29600_', ''), s, r))
