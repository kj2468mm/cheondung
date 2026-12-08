# Swing foot height on the robot from the joint log (rl_odo FK, gravity frame, height above the stance feet)
import numpy as np
from anlib import load
A = np.array([0.3097, 0.3087]); D = np.array([0.3455, 0.2047]); G = np.array([0.2557, 0.1738])
FC = G + np.array([0.0265, -0.0974]); DA = D - A; GD = G - D; FG = FC - G
HIP_X = np.array([0.15075, 0.15075, -0.15075, -0.15075]); PLANE_Y = np.array([0.1337, -0.1337, 0.1337, -0.1337])
ROLL_Y = np.array([0.0495, -0.0495, 0.0495, -0.0495])
def rot(v, a):
    c, s = np.cos(a), np.sin(a); return v[0]*c + v[1]*s, -v[0]*s + v[1]*c
def feet(q):
    P = np.zeros((len(q), 4, 3))
    for L in range(4):
        r, h, k = q[:, 3*L], q[:, 3*L+1], q[:, 3*L+2]
        a = rot(DA, h); b = rot(GD, h+k); c = rot(FG, h)
        px = a[0]+b[0]+c[0]; pz = a[1]+b[1]+c[1]
        y0 = PLANE_Y[L]-ROLL_Y[L]; cr, sr = np.cos(r), np.sin(r)
        P[:, L] = np.stack([HIP_X[L]+px, ROLL_Y[L]+y0*cr-pz*sr, y0*sr+pz*cr], -1)
    return P
LEGS = ['FL', 'FR', 'RL', 'RR']
def seg_steady(c, n_min):
    ok = np.zeros(len(c), bool); run = 0
    for i in range(1, len(c)):
        run = run + 1 if abs(c[i]-c[i-1]) < 0.02 else 0
        ok[i] = run >= n_min
    return ok
res = {}
for b in ['rl_log_20261130_190147', 'rl_log_20261130_191318']:
    L, _ = load(b)
    q, g, cmd, raw, mode = L['q'], L['g'], L['cmd'], L['cmd_raw'], L['mode']
    P = feet(q); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    h = np.einsum('tlk,tk->tl', P, up)                     # foot height along up [m]
    hs = np.sort(h, axis=1); ground = hs[:, :2].mean(1)     # stance level = two lowest feet
    rel = (h - ground[:, None]) * 1000                      # mm
    st = seg_steady(raw[:, 0], 50) & (mode == 0) & (np.abs(raw[:, 2]) < 0.05) & (np.abs(raw[:, 1]) < 0.03)
    for name, lo, hi in [('fwd 0.38 (policy 0.50)', 0.3, 0.45), ('fwd 0.51 (policy 0.66)', 0.45, 0.6), ('boost 0.80 (policy 1.00)', 0.75, 0.85), ('back -0.40 (policy -0.52)', -0.6, -0.15)]:
        m = st & (raw[:, 0] >= lo) & (raw[:, 0] < hi)
        if m.sum() < 100: continue
        for li in range(4):
            x = np.where(m, rel[:, li], np.nan)
            ap = []; dur = []; i = 0; n = len(x)
            while i < n:
                if x[i] > 5:
                    j = i
                    while j < n and x[j] > 2: j += 1
                    seg = x[i:j]
                    if j - i >= 3 and not np.isnan(seg).any(): ap.append(seg.max()); dur.append((j-i)*0.02)
                    i = j
                else: i += 1
            res.setdefault(name, {}).setdefault(LEGS[li], []).extend(zip(ap, dur))
for name, d in res.items():
    s = f'{name:26s}'
    for leg in LEGS:
        v = np.array(d.get(leg, []))
        if len(v): s += f' | {leg} apex {np.median(v[:,0]):4.1f} mm (p90 {np.percentile(v[:,0],90):4.1f}) swing {np.median(v[:,1]):.2f} s n{len(v)}'
    print(s)

# baseline: standing still (all four feet down) -> the two higher feet should read ~0
for b in ['rl_log_20261130_190147']:
    L, _ = load(b); q, g, raw, mode = L['q'], L['g'], L['cmd_raw'], L['mode']
    P = feet(q); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    h = np.einsum('tlk,tk->tl', P, up); hs = np.sort(h, axis=1)
    still = seg_steady(raw[:, 0], 100) & (np.abs(raw).sum(1) < 1e-3) & (mode == 0)
    d = (hs[still, 2:] - hs[still, :2].mean(1, keepdims=True)) * 1000
    print('standing: 3rd/4th lowest foot above the two lowest [mm] median', np.median(d, 0).round(1), 'p90', np.percentile(d, 90, 0).round(1), 'n', still.sum())
