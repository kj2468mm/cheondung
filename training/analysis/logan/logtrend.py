"""One line per robot log: straight walking at command 0.45-0.70 m/s - speed / command, swing apex, descent speed by
height differences, body rates, knee swing, stance knee error. Finds when the robot itself changed.
Usage: python logtrend.py [min seconds, default 15] [name filter]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, io, glob, os, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
from anlib import load

MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
FILT = sys.argv[2] if len(sys.argv) > 2 else ''
logs = sorted(f for f in glob.glob(os.path.join(os.path.dirname(_cp.__file__), '..', '..', 'cheondung_pi_rl', 'logs', 'rl_log_*.npz')) if 'part' not in f and FILT in f)
print(f'{"log":24s} walk s  cmd  v/cmd | apex mm FL/FR/RL/RR | descent m/s FL/FR/RL/RR | body rate r/p/y   | roll qd | knee swing F / R | stance knee err | period')
for f in logs:
    b = os.path.basename(f)[:-4]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            L, _ = load(b)
    except Exception as e:
        print(b, 'load failed', type(e).__name__); continue
    if 'odo' not in L or 'mode' not in L: continue
    cmd, mode, q, g = L['cmd'], L['mode'], L['q'], L['g']
    st = np.ones(len(cmd), bool); c = 0
    for i in range(1, len(cmd)):
        c = c + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.03 else 0; st[i] = c >= 25
    valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2) & (cmd[:, 0] >= 0.45) & (cmd[:, 0] < 0.70)
    if valid.sum() * 0.02 < MIN: continue
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    h = np.einsum('...lk,...k->...l', V.feet(q), up) * 1000
    apex, fall, per, ske = [], [], [], []
    for li in range(4):
        s = list(V.STANCE[li]); rel = h[:, li] - h[:, s].mean(1); a, d = [], []
        td = [j for j in V.touchdowns(rel, valid) if j >= 160 and j + 3 < len(q) and valid[j - 8:j + 1].all()]
        for j in td:
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            if j - k >= 5:
                a.append(rel[k:j].max()); d.append(-np.diff(h[j - 5:j + 1, li]).min() / 20)
        apex.append(np.median(a) if a else np.nan); fall.append(np.median(d) if d else np.nan)
        if len(td) > 3: per.append(np.median(np.diff(td)) * 0.02)
        sm = valid & (rel < 3)
        ske.append(np.degrees(L['tgt'][sm, li * 3 + 2] - q[sm, li * 3 + 2]).mean())
    idx = np.where(valid)[0]
    w = np.sqrt((L['w'][idx] ** 2).mean(0)); rq = np.sqrt((L['qd'][idx][:, 0::3] ** 2).mean())
    ks = np.degrees(np.percentile(q[idx][:, 2::3], 95, 0) - np.percentile(q[idx][:, 2::3], 5, 0))
    f4 = lambda x, p: '/'.join(f'{v:.{p}f}' for v in x)
    print(f'{b[7:]:24s} {valid.sum() * 0.02:5.0f}  {cmd[idx, 0].mean():.2f}  {L["odo"][idx, 0].mean() / cmd[idx, 0].mean():.2f} | {f4(apex, 0):19s} | {f4(fall, 2):23s} | {f4(w, 2):17s} | {rq:5.2f}   | {ks[:2].mean():4.0f} / {ks[2:].mean():4.0f}      | {np.mean(ske):6.1f}          | {np.mean(per) if per else float("nan"):.2f}')
