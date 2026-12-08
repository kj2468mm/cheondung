# Touchdown diagnosis: foot approach speed relative to the ground at touchdown, robot vs sim (same FK method)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np
from anlib import load, NODE
from foot import feet, LEGS
DT = 0.02
KNEE_IDX = [2, 5, 8, 11]

def feet_vel(q, qd, eps=1e-3):
    return (feet(q + qd * eps) - feet(q)) / eps          # foot velocity relative to the body (body frame) [m/s]

def frames(g, P, V, heading_x=True):
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    # gravity-aligned forward axis: body x with the up component removed
    fx = np.zeros_like(up); fx[..., 0] = 1.0
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    h = np.einsum('...lk,...k->...l', P, up)
    vz = np.einsum('...lk,...k->...l', V, up)
    vx = np.einsum('...lk,...k->...l', V, fwd)
    return h, vz, vx

def ground_rel(h, vz, vx):
    """Height above the stance level and velocities relative to the stance feet (two lowest)."""
    order = np.argsort(h, axis=-1)
    low2 = order[..., :2]
    take = lambda a: np.take_along_axis(a, low2, axis=-1).mean(-1, keepdims=True)
    return (h - take(h)) * 1000, vz - take(vz), vx - take(vx)

def touchdowns(rel, valid, hi=8.0, lo=3.0):
    """Indices where a swing (rel > hi) ends (first rel < lo after it)."""
    out = []; T = len(rel); i = 0
    while i < T:
        if rel[i] > hi and valid[i]:
            j = i
            while j < T and rel[j] > lo: j += 1
            if j < T and j - i >= 3 and valid[max(0, j - 4):j + 1].all(): out.append(j)
            i = j + 1
        else: i += 1
    return np.array(out, int)

def summarize(tag, rows):
    rows = np.array(rows)
    if len(rows) == 0: return
    s = f'{tag:30s}'
    for li, L in enumerate(LEGS):
        r = rows[rows[:, 0] == li]
        if len(r) < 5: s += f' | {L} n{len(r)}'; continue
        s += f' | {L} vz {np.median(r[:,1]):5.2f} (p90 {np.percentile(r[:,1],90):4.2f}) vx {np.median(r[:,2]):+5.2f} n{len(r)}'
    print(s)
    return rows

# ---------------- robot ----------------
BINS = [('policy 0.45-0.70', 0.45, 0.70), ('policy 0.90-1.05', 0.90, 1.05)]
robot = {b[0]: [] for b in BINS}; robot_iq = {b[0]: [] for b in BINS}
for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']:
    try: L, _ = load(base)
    except Exception as e: print('skip', base, e); continue
    if 'q' not in L: continue
    q, qd, g, cmd, mode, t = L['q'], L['qd'], L['g'], L['cmd'], L['mode'], L['t']
    P = feet(q); V = feet_vel(q, qd)
    h, vz, vx = frames(g, P, V)
    rel, vzg, vxg = ground_rel(h, vz, vx)
    steady = np.ones(len(t), bool); run = 0
    for i in range(1, len(t)):
        run = run + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.02 else 0; steady[i] = run >= 50
    steady &= (mode == 0) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
    has_iq = 'iq_t' in L and len(L.get('iq_t', [])) > 0
    for name, lo, hi in BINS:
        m = steady & (cmd[:, 0] >= lo) & (cmd[:, 0] < hi)
        if m.sum() < 100: continue
        for li in range(4):
            for j in touchdowns(rel[:, li], m):
                k = slice(j - 3, j)                      # last 60 ms before touchdown
                v_down = -vzg[k, li].min()               # max downward speed [m/s]
                robot[name].append((li, v_down, vxg[j - 1, li]))
                if has_iq:
                    node = NODE[KNEE_IDX[li]]
                    sel = L['iq_node'] == node
                    it, iv = L['iq_t'][sel], np.abs(L['iq_meas'][sel])
                    t0 = t[j]
                    pk = iv[(it >= t0 - 0.02) & (it <= t0 + 0.10)]
                    pre = iv[(it >= t0 - 0.25) & (it <= t0 - 0.08)]
                    if len(pk) and len(pre): robot_iq[name].append((li, pk.max(), np.median(pre)))
print('ROBOT touchdown: vz = max downward foot speed vs stance feet in the last 60 ms [m/s], vx = foot fwd speed vs stance feet at the last sample before touchdown [m/s]')
for name in robot: summarize('robot ' + name, robot[name])
print('ROBOT knee |Iq| peak in [-20, +100] ms around touchdown vs median before [A]')
for name, rows in robot_iq.items():
    rows = np.array(rows)
    if len(rows) == 0: continue
    print(f'  {name:18s} ' + ' | '.join(f'{L} peak {np.median(rows[rows[:,0]==li,1]):4.1f} (p90 {np.percentile(rows[rows[:,0]==li,1],90):4.1f}) pre {np.median(rows[rows[:,0]==li,2]):4.1f} n{(rows[:,0]==li).sum()}' for li, L in enumerate(LEGS) if (rows[:,0]==li).sum() > 5))

# ---------------- sim (same FK method + ground truth) ----------------
d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b2id2_29600_r.npz')
T, N = d['q'].shape[:2]
cmd = d['cmd']; qe = d['q_enc']; qdd = d['qd']; g = d['g']; fz = d['foot_z']; ct = d['contact'] > 0.5; tau = d['tau']
P = feet(qe.reshape(-1, 12)).reshape(T, N, 4, 3); V = feet_vel(qe.reshape(-1, 12), qdd.reshape(-1, 12)).reshape(T, N, 4, 3)
h, vz, vx = frames(g, P, V); rel, vzg, vxg = ground_rel(h, vz, vx)
print('sim cmd vx levels', np.unique(np.round(cmd[:, 0, 0], 2)))
for name, lo, hi in BINS:
    rows, true_rows, tq = [], [], []
    for r in range(N):
        m = (cmd[:, r, 0] >= lo) & (cmd[:, r, 0] < hi) & (np.abs(cmd[:, r, 1]) < 0.05) & (np.abs(cmd[:, r, 2]) < 0.1)
        held = np.zeros(T, bool); run = 0
        for i in range(T): run = run + 1 if m[i] else 0; held[i] = run >= 75
        for li in range(4):
            for j in touchdowns(rel[:, r, li], held):
                rows.append((li, -vzg[j - 3:j, r, li].min(), vxg[j - 1, r, li]))
            # ground truth: contact onset, true foot height derivative
            c = ct[:, r, li]
            on = np.where(c[1:] & ~c[:-1])[0] + 1
            for j in on:
                if j < 4 or not held[j - 4:j + 1].all(): continue
                vt = -(np.diff(fz[j - 4:j + 1, r, li]) / DT).min()
                true_rows.append((li, vt, 0.0))
                tq.append((li, np.abs(tau[j - 1:j + 5, r, KNEE_IDX[li]]).max(), np.median(np.abs(tau[max(0, j - 12):j - 4, r, KNEE_IDX[li]]))))
    summarize('sim FK ' + name, rows)
    summarize('sim TRUE ' + name, true_rows)
    tq = np.array(tq)
    if len(tq): print(f'  sim knee |tau| peak around contact vs before [N*m]: ' + ' | '.join(f'{L} {np.median(tq[tq[:,0]==li,1]):4.2f} / {np.median(tq[tq[:,0]==li,2]):4.2f}' for li, L in enumerate(LEGS)))
