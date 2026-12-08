# Chirp consistency: joint RMSE sim vs robot over the sweeps per set (motor-side approx), relative to set id2
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, os, json, numpy as np
sys.path.insert(0, f'{_cp.WREP}')
from wrep_ana import motor_side
def run(round_tag, arms, sets_path):
    sets = json.load(open(sets_path))
    tab = {}
    for arm in arms:
        for lg in ('181326', '175736', '175932'):
            p = f'{_cp.ISAAC_SCRIPTS}/chirp_replay_chirp_{lg}_a{arm}_{round_tag}.npz'
            if not os.path.exists(p): continue
            r = np.load(p); qs, qr, tgt, seg = r['q_sim'], r['q_real'], r['tgt'], r['seg']
            m = seg >= 0
            tprev = np.vstack([tgt[:1], tgt[:-1]])
            for k, st in enumerate(sets):
                qm = motor_side(qs[:, k], tprev, st.get('backlash', [0, 0, 0])[0] / 7.7)
                e = np.degrees(np.sqrt(((qm[m] - qr[m]) ** 2).mean(0)))  # [12]
                tab.setdefault(f"{st['name']}@a{arm}", []).append(np.array([e[0::3].mean(), e[1::3].mean(), e[2::3].mean()]))
    ref = np.mean(tab.get(f"{sets[0]['name']}@a{arms[0]}", [np.ones(3)]), 0)
    out = {}
    for k, v in tab.items():
        v = np.mean(v, 0); out[k] = v
    for k, v in sorted(out.items(), key=lambda kv: kv[1].sum()):
        print(f'{k:16s} chirp RMSE r/h/k {v[0]:4.2f} {v[1]:4.2f} {v[2]:4.2f}  total {v.sum():4.2f}  vs base {100 * (v.sum() / ref.sum() - 1):+5.0f} %  (n {len(tab[k])})')
    return out
if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2].split(','), sys.argv[3])
