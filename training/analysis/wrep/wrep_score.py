# Combined walking-replay score per (set, armature): touchdown metrics, descent timing, joint RMSE; plus chirp RMSE
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, os, json, io, contextlib, numpy as np
sys.path.insert(0, f'{_cp.WREP}'); sys.path.insert(0, f'{_cp.LOGAN}')
from wrep_ana import motor_side, events, leg_metrics, swing_rmse
from chirp_ana import run as chirp_run
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
LOGS = ('190147', '191318', '011449')
SETS_DIR = {'r1': 'q8', 'r2': 'q9', 'r3': 'q12', 'r4': 'q14', 'r5': 'q15'}

def hz(q, g):
    qd = np.gradient(q, 0.02, axis=0); P = V.feet(q); Vv = V.feet_vel(q, qd); h, _, _ = V.frames(g, P, Vv)
    return h * 1000

def timing(hs, hr, ev):
    tc, dz = [], []
    for li in range(4):
        for j in ev[li]:
            lvl = hr[j, li]; t = np.nan
            for i in range(j - 8, min(j + 6, len(hs))):
                if hs[i, li] <= lvl < hs[i - 1, li]: t = (i - j) * 20; break
            tc.append(t); dz.append(hs[j - 4, li] - hr[j - 4, li])
    return np.nanmedian(tc), np.median(dz)

def score(rounds_arms):
    rows = {}; robot = []
    cache = {lg: np.load(f'{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz') for lg in LOGS}
    evs = {lg: events(cache[lg]) for lg in LOGS}
    for lg in LOGS:
        robot.append(leg_metrics(cache[lg]['q'], cache[lg]['g'], evs[lg]))
    for rnd, arms in rounds_arms:
        sets = json.load(open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_{rnd}.json'))
        for arm in arms:
            for lg in LOGS:
                p = f'{_cp.ISAAC_SCRIPTS}/chirp_replay_wrep_{lg}_a{arm}_{rnd}.npz'
                if not os.path.exists(p): continue
                d = cache[lg]; ev = evs[lg]; qs = np.load(p)['q_sim']
                tprev = np.vstack([d['tgt'][:1], d['tgt'][:-1]]); hr = hz(d['q'], d['g'])
                for k, st in enumerate(sets):
                    qm = motor_side(qs[:, k], tprev, st.get('backlash', [0, 0, 0])[0] / 7.7)
                    m = leg_metrics(qm, d['g'], ev); tc, dz = timing(hz(qm, d['g']), hr, ev)
                    rows.setdefault(f"{st['name']}@a{arm}", []).append((m, swing_rmse(qm, d['q'], ev), tc, dz))
    ref = {li: {k: np.mean([r[li][k] for r in robot]) for k in ('ang', 'over', 'vz')} for li in range(4)}
    out = []
    for name, lst in rows.items():
        if len(lst) < len(LOGS): continue
        a = {li: {k: np.mean([x[0][li][k] for x in lst]) for k in ('ang', 'over', 'vz')} for li in range(4)}
        rm = np.mean([x[1] for x in lst], 0); tc = np.mean([x[2] for x in lst]); dz = np.mean([x[3] for x in lst])
        e = [(a[li]['ang'] - ref[li]['ang']) / 20 for li in range(4)] + [(a[li]['over'] - ref[li]['over']) / 5 for li in range(4)] \
            + [(a[li]['vz'] - ref[li]['vz']) / 0.05 for li in range(4)] + [tc / 20, dz / 5]
        d = float(np.sqrt(np.mean(np.square(e))))
        out.append(dict(name=name, d=d, a=a, rm=rm, tc=tc, dz=dz))
    return ref, sorted(out, key=lambda r: r['d'] + 0.15 * (r['rm'][1] + r['rm'][2]))

if __name__ == '__main__':
    spec = [(x.split(':')[0], x.split(':')[1].split(',')) for x in sys.argv[1:]]
    ref, out = score(spec)
    print('ROBOT                        ' + ' | '.join(f"{V.LEGS[li]} {ref[li]['ang']:4.0f}° {ref[li]['over']:4.1f} {ref[li]['vz']:4.2f}" for li in range(4)))
    for r in out[:int(os.environ.get("TOPN", 25))]:
        a = r['a']
        print(f"{r['name']:16s} d {r['d']:4.2f} rm h/k {r['rm'][1]:3.1f}/{r['rm'][2]:3.1f} tc {r['tc']:+4.0f} dz {r['dz']:+5.1f} | " + ' | '.join(
            f"{V.LEGS[li]} {a[li]['ang']:4.0f}° {a[li]['over']:4.1f} {a[li]['vz']:4.2f}" for li in range(4)))
