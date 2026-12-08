# Compare touchdown kinematics of sim logs (actuator variants, policy 29600) against the robot, same FK method
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np, sys, glob, io, contextlib, os
with contextlib.redirect_stdout(io.StringIO()):
    from foot import feet, LEGS
from anlib import load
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

STANCE = {0: (1, 2), 3: (1, 2), 1: (0, 3), 2: (0, 3)}
BIN = (0.45, 0.70)

def metrics_from(q, qd, g, valid, acc):
    P = feet(q); V = feet_vel(q, qd)
    h, vz, vx = frames(g, P, V)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True)
    fx = np.zeros_like(up); fx[..., 0] = 1.0
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    x = np.einsum('...lk,...k->...l', P, fwd)
    T = len(q)
    for li in range(4):
        s = list(STANCE[li])
        rel = (h[:, li] - h[:, s].mean(1)) * 1000
        vzg = vz[:, li] - vz[:, s].mean(1); vxg = vx[:, li] - vx[:, s].mean(1); xg = x[:, li] - x[:, s].mean(1)
        for j in touchdowns(rel, valid):
            if j < 12 or not valid[j - 6:j + 1].all(): continue
            # swing start: last time rel < 3 mm before j
            k = j - 1
            while k > 0 and rel[k] > 3: k -= 1
            apex = rel[k:j].max()
            acc[li]['ang'].append(np.degrees(np.arctan2(-vzg[j - 1], vxg[j - 1])))
            acc[li]['vx'].append(vxg[j - 1]); acc[li]['vz'].append(-vzg[j - 3:j].min())
            acc[li]['over'].append((xg[j - 6:j + 1] - xg[j]).max() * 1000)
            acc[li]['apex'].append(apex); acc[li]['swing'].append((j - k) * 0.02)

def new_acc(): return {li: {k: [] for k in ('ang', 'vx', 'vz', 'over', 'apex', 'swing')} for li in range(4)}

def summary(acc):
    return {li: {k: float(np.median(v)) for k, v in acc[li].items()} | {'n': len(acc[li]['ang'])} for li in range(4)}

def robot_ref():
    acc = new_acc()
    for base in ['rl_log_20261130_190147', 'rl_log_20261130_191318', 'rl_log_20261201_054816', 'rl_log_20261201_064631', 'rl_log_20261201_011449']:
        L, _ = load(base); q, qd, g, cmd, mode = L['q'], L['qd'], L['g'], L['cmd'], L['mode']
        st = np.ones(len(q), bool); run = 0
        for i in range(1, len(q)):
            run = run + 1 if abs(cmd[i, 0] - cmd[i - 1, 0]) < 0.02 else 0; st[i] = run >= 50
        valid = st & (mode == 0) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1) & (cmd[:, 0] >= BIN[0]) & (cmd[:, 0] < BIN[1])
        metrics_from(q, qd, g, valid, acc)
    return summary(acc)

def sim_metrics(path):
    d = np.load(path); T, N = d['q'].shape[:2]; acc = new_acc()
    for r in range(N):
        cmd = d['cmd'][:, r]
        m = (cmd[:, 0] >= BIN[0]) & (cmd[:, 0] < BIN[1]) & (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.1)
        held = np.zeros(T, bool); run = 0
        for i in range(T): run = run + 1 if m[i] else 0; held[i] = run >= 75
        metrics_from(d['q_enc'][:, r], d['qd'][:, r], d['g'][:, r], held, acc)
    return summary(acc)

# distance: front angle (deg/30), overshoot (mm/5), vz (m/s / 0.1), apex (mm/5), all legs
SCALE = {'ang': 30.0, 'over': 5.0, 'vz': 0.1, 'apex': 5.0}
def dist(s, ref):
    e = []
    for li in range(4):
        for k, sc in SCALE.items():
            e.append((s[li][k] - ref[li][k]) / sc)
    return float(np.sqrt(np.mean(np.square(e))))

if __name__ == '__main__':
    ref = robot_ref()
    def line(tag, s, dd=None):
        parts = [f'{LEGS[li]} ang {s[li]["ang"]:4.0f} over {s[li]["over"]:4.1f} vz {s[li]["vz"]:4.2f} apex {s[li]["apex"]:4.1f} sw {s[li]["swing"]:.2f}' for li in range(4)]
        print(f'{tag:12s} ' + (f'd={dd:4.2f} ' if dd is not None else '       ') + ' | '.join(parts))
    line('ROBOT', ref)
    rows = []
    for p in sorted(glob.glob(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b*29600*_r.npz')):
        tag = os.path.basename(p).replace('sim_log_', '').replace('_r.npz', '').replace('s2r9b29600_', '').replace('s2r9b2id2_29600', 'Id2(old)')
        s = sim_metrics(p); rows.append((dist(s, ref), tag, s))
    for dd, tag, s in sorted(rows): line(tag, s, dd)
