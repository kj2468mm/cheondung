# Walking-replay analysis: robot vs sim (fixed base, same joint targets) foot path at robot touchdowns, per set
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, glob, os, io, contextlib, json, numpy as np
sys.path.insert(0, f'{_cp.LOGAN}')
with contextlib.redirect_stdout(io.StringIO()):
    import varcmp as V
HB = np.radians([7.7, 0.7, 5.0]) / 2  # half backlash roll, hip, knee(motor)

def motor_side(q, tgt_prev, scale=1.0):
    """Approximate encoder (motor-side) reading from the link angle: motor = link + clip(target - link, +-gap/2)."""
    q = q.copy(); t = np.broadcast_to(tgt_prev, q.shape).copy()
    m = q.copy(); md = t.copy()
    m[..., 2::3] = q[..., 2::3] + q[..., 1::3]; md[..., 2::3] = t[..., 2::3] + t[..., 1::3]
    hb = np.tile(HB * scale, 4)
    mo = m + np.clip(md - m, -hb, hb)
    out = mo.copy(); out[..., 2::3] = mo[..., 2::3] - mo[..., 1::3]
    return out

def events(d):
    """Robot touchdown indices per leg (stance-diagonal method on the robot log)."""
    q, qd, g, cmd, mode = d['q'], d['qd'], d['g'], d['cmd'], d['mode']
    valid = (mode == 0) & (cmd[:, 0] >= 0.40) & (cmd[:, 0] < 0.75) & (np.abs(cmd[:, 2]) < 0.15)
    valid[:150] = False
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    ev = {}
    for li in range(4):
        s = list(V.STANCE[li]); rel = (h[:, li] - h[:, s].mean(1)) * 1000
        ev[li] = [j for j in V.touchdowns(rel, valid) if j >= 160 and valid[j - 8:j + 1].all()]
    return ev

def leg_metrics(q, g, ev, tgt=None):
    """Body-frame (gravity aligned) foot metrics at the given touchdowns: angle, overshoot, descent speed, knee/hip."""
    qd = np.gradient(q, 0.02, axis=0)
    P = V.feet(q); Vv = V.feet_vel(q, qd); h, vz, vx = V.frames(g, P, Vv)
    up = -g / np.linalg.norm(g, axis=-1, keepdims=True); fx = np.zeros_like(up); fx[..., 0] = 1
    fwd = fx - (fx * up).sum(-1, keepdims=True) * up; fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    x = np.einsum('...lk,...k->...l', P, fwd)
    out = {}
    for li in range(4):
        a, o, z = [], [], []
        for j in ev[li]:
            a.append(np.degrees(np.arctan2(-vz[j - 1, li], vx[j - 1, li])))
            o.append((x[j - 6:j + 1, li] - x[j, li]).max() * 1000)
            z.append(-vz[j - 3:j, li].min())
        out[li] = dict(ang=np.median(a), over=np.median(o), vz=np.median(z), n=len(a))
    return out

def swing_rmse(qs, qr, ev):
    """Joint RMSE sim vs robot over the last 200 ms before each touchdown [deg] per joint type."""
    e = []
    for li in range(4):
        for j in ev[li]:
            e.append(qs[j - 10:j + 1, li * 3:li * 3 + 3] - qr[j - 10:j + 1, li * 3:li * 3 + 3])
    e = np.concatenate(e)
    return np.degrees(np.sqrt((e ** 2).mean(0)))

def run(round_tag, arms, logs=('190147', '191318', '011449')):
    res = {}
    for lg in logs:
        d = np.load(f'{_cp.ISAAC_SCRIPTS}/walkrep_{lg}.npz')
        ev = events(d)
        rob = leg_metrics(d['q'], d['g'], ev)
        res.setdefault('ROBOT', []).append((rob, np.zeros(3)))
        for arm in arms:
            p = f'{_cp.ISAAC_SCRIPTS}/chirp_replay_wrep_{lg}_a{arm}_{round_tag}.npz'
            if not os.path.exists(p): continue
            r = np.load(p); qs = r['q_sim']
            sets = json.load(open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_{round_tag}.json')) if os.path.exists(
                f'{_cp.ISAAC_SCRIPTS}/wrep_sets_{round_tag}.json') else json.load(open(f'{_cp.ISAAC_SCRIPTS}/wrep_sets_{round_tag}.json'))
            tprev = np.vstack([d['tgt'][:1], d['tgt'][:-1]])
            for k, st in enumerate(sets):
                bl = st.get('backlash', [0, 0, 0])[0] / 7.7
                qm = motor_side(qs[:, k], tprev, bl)
                m = leg_metrics(qm, d['g'], ev)
                res.setdefault(f"{st['name']}@a{arm}", []).append((m, swing_rmse(qm, d['q'], ev)))
    rows = []
    for name, lst in res.items():
        agg = {li: {k: np.mean([x[0][li][k] for x in lst]) for k in ('ang', 'over', 'vz')} for li in range(4)}
        rm = np.mean([x[1] for x in lst], 0)
        rows.append((name, agg, rm))
    ref = rows[0][1]
    def dist(a):
        e = [(a[li]['ang'] - ref[li]['ang']) / 30 for li in range(4)] + [(a[li]['over'] - ref[li]['over']) / 5 for li in range(4)] \
            + [(a[li]['vz'] - ref[li]['vz']) / 0.1 for li in range(4)]
        return float(np.sqrt(np.mean(np.square(e))))
    rows = [rows[0]] + sorted(rows[1:], key=lambda r: dist(r[1]) + 0.1 * r[2][1:].sum())
    for name, a, rm in rows:
        print(f'{name:16s} d {dist(a):4.2f} rmse r/h/k {rm[0]:4.1f} {rm[1]:4.1f} {rm[2]:4.1f} | ' + ' | '.join(
            f"{V.LEGS[li]} {a[li]['ang']:4.0f}° {a[li]['over']:4.1f} {a[li]['vz']:4.2f}" for li in range(4)))
    return rows

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(',') if len(sys.argv) > 3 else ('190147', '191318', '011449'))
