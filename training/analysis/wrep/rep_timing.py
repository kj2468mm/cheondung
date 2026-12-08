# Walking replay: when does the sim foot reach the robot's touchdown height (body frame)? per set
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, json, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.WREP}'); sys.path.insert(0, f'{_cp.LOGAN}')
from wrep_ana import motor_side, events
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
def hz(q, g):
    qd = np.gradient(q, 0.02, axis=0); P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    return h * 1000
arm = sys.argv[1]; names = sys.argv[2].split(',') if len(sys.argv) > 2 else None
sets = json.load(open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_r1.json'))
res = {}
for lg in ('190147', '191318', '011449'):
    d = np.load(f'{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz'); ev = events(d)
    hr = hz(d['q'], d['g']); ht = hz(d['tgt'], d['g'])
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_wrep_{lg}_a{arm}_r1.npz')
    tprev = np.vstack([d['tgt'][:1], d['tgt'][:-1]])
    for k, st in enumerate(sets):
        if names and st['name'] not in names: continue
        hs = hz(motor_side(r['q_sim'][:, k], tprev, st['backlash'][0] / 7.7), d['g'])
        for li in range(4):
            for j in ev[li]:
                lvl = hr[j, li]
                # first index in j-12..j+3 where the foot is at or below the robot TD level (descending)
                def tcross(h):
                    for i in range(j - 8, j + 6):
                        if h[i, li] <= lvl and h[i - 1, li] > lvl: return i - j
                    return np.nan
                res.setdefault(st['name'], []).append((tcross(hs) * 20, hs[j - 4, li] - hr[j - 4, li], ht[j - 4, li] - hr[j - 4, li]))
for k, v in res.items():
    v = np.array(v); print(f"{k:10s} sim reaches robot TD height at {np.nanmedian(v[:, 0]):+5.0f} ms  (n {np.isfinite(v[:, 0]).sum()}/{len(v)})  sim-robot z at -80 ms {np.median(v[:, 1]):+5.1f} mm  target-robot z {np.median(v[:, 2]):+5.1f} mm")
