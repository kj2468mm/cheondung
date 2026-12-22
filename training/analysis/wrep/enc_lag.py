"""Servo lag in the encoder model, checked offline on replay files (no sim run needed).
The replay stores the sim link angles; the encoder (motor side) reading is modelled as
motor = link + clip(target_lagged - link, +-gap/2). This script scans the age of that target [ms] per joint type
and prints the RMSE to the robot's encoder reading, plus the robot's own leg-to-leg spread as a floor.
Usage: python enc_lag.py <replay npz tag (chirp_replay_<tag>.npz or a full file name)> [set name]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, json, numpy as np

DT = 20.0


def lagged(tg, ms):
    k = ms / DT; i = int(np.floor(k)); f = k - i; n = len(tg); idx = np.arange(n)
    return (1 - f) * tg[np.clip(idx - i, 0, n - 1)] + f * tg[np.clip(idx - i - 1, 0, n - 1)]


def conv(ql, tg, gap, ms):
    """ms: per joint type (roll, hip, knee); coupled knee motor = hip + knee handled in motor coordinates."""
    out = np.empty_like(ql)
    t = np.stack([lagged(tg[:, j], ms[j % 3]) for j in range(12)], 1)
    m = ql.copy(); md = t.copy()
    m[:, 2::3] += ql[:, 1::3]; md[:, 2::3] += t[:, 1::3]
    mo = m + np.clip(md - m, -gap / 2, gap / 2)
    out[:] = mo; out[:, 2::3] = mo[:, 2::3] - mo[:, 1::3]
    return out


def main(tag, setn):
    fn = tag if tag.endswith('.npz') else f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz'
    r = np.load(fn, allow_pickle=True)
    names = [str(x) for x in r['set_names']]; si = names.index(setn) if setn else 0
    st = json.loads(str(r['sets']))[si]; gap = np.radians(np.tile(st['backlash'], 4))
    ql = r['q_sim'][:, si]; qr = r['q_real']; tg = r['tgt']
    seg = r['seg'] if 'seg' in r.files else np.zeros(len(qr), int)
    groups = [('all', np.ones(len(qr), bool))]
    if seg.max() > 0:
        groups = [('slow (sweeps 1-2)', seg < 2), ('fast (sweeps 3+)', seg >= 2)]
    print(f'{fn.split("/")[-1]}  set {names[si]}  gap deg {st["backlash"]}')
    for gn, m in groups:
        print(f' {gn}: RMSE deg by target age [ms]')
        print('   age   ' + ' '.join(f'{x:5d}' for x in range(0, 121, 10)))
        for k, nm in enumerate(('roll', 'hip', 'knee')):
            row = []
            for ms in range(0, 121, 10):
                q = conv(ql, tg, gap, [ms] * 3)
                e = np.degrees(q - qr)[m][:, k::3]; row.append(np.sqrt((e ** 2).mean()))
            sp = np.degrees(qr[m][:, k::3]); sgn = np.array([1, -1, 1, -1]) if k == 0 else np.ones(4)
            d = sp * sgn; d = d - d.mean(0); spread = np.sqrt(((d - d.mean(1, keepdims=True)) ** 2).mean())
            print(f'   {nm:5s} ' + ' '.join(f'{x:5.2f}' for x in row) + f'   best {10 * int(np.argmin(row))} ms   robot leg spread {spread:.2f}')


main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
