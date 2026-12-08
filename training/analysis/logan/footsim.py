import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import numpy as np
from foot import feet, LEGS
d = np.load(f'{_cp.ISAAC_SCRIPTS}/sim_log_s2r9b2id2_29600_r.npz')
T, N = d['q'].shape[:2]
cmd = d['cmd']; qe = d['q_enc']; g = d['g']; fz = d['foot_z']; ct = d['contact']
print('sim cmd vx levels:', np.unique(np.round(cmd[:, 0, 0], 2)))
def apex_of(rel, m):
    out = {}
    for li in range(4):
        ap = []
        for r in range(rel.shape[1]):
            x = np.where(m[:, r], rel[:, r, li], np.nan); i = 0
            while i < T:
                if x[i] > 5:
                    j = i
                    while j < T and x[j] > 2: j += 1
                    seg = x[i:j]
                    if j - i >= 3 and not np.isnan(seg).any(): ap.append(seg.max())
                    i = j
                else: i += 1
        out[LEGS[li]] = np.array(ap)
    return out
P = feet(qe.reshape(T*N, 12)).reshape(T, N, 4, 3)
up = -g / np.linalg.norm(g, axis=2, keepdims=True)
h = np.einsum('tnlk,tnk->tnl', P, up); hs = np.sort(h, axis=2)
rel_fk = (h - hs[:, :, :2].mean(2, keepdims=True)) * 1000
fzs = np.sort(fz, axis=2); rel_true = (fz - fzs[:, :, :2].mean(2, keepdims=True)) * 1000
for v in np.unique(np.round(cmd[:, 0, 0], 2)):
    if abs(v) < 0.1: continue
    m = (np.abs(cmd[:, :, 0] - v) < 0.01) & (np.abs(cmd[:, :, 2]) < 0.05) & (np.abs(cmd[:, :, 1]) < 0.03)
    # skip the first 1.5 s of each segment roughly: require the command held 75 steps
    held = np.zeros_like(m)
    for r in range(N):
        run = 0
        for t in range(T):
            run = run + 1 if m[t, r] else 0
            held[t, r] = run >= 75
    a1 = apex_of(rel_fk, held); a2 = apex_of(rel_true, held)
    print(f'sim vx {v:+.2f}: ' + ' | '.join(f'{k} FK {np.median(a1[k]):4.1f} (true {np.median(a2[k]) if len(a2[k]) else float("nan"):4.1f})' for k in LEGS))
# standing baseline in sim
m0 = (np.abs(cmd).sum(2) < 1e-3)
d0 = (hs[m0][:, 2:] - hs[m0][:, :2].mean(1, keepdims=True)) * 1000
print('sim standing 3rd/4th foot above lowest two [mm] median', np.median(d0, 0).round(1))
