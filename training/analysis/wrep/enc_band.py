"""Amplitude [deg] and lag [ms] per band of one joint type in the chirp sweeps where it is driven: robot encoder vs
the sim encoder model (enc_lib) for several (dead, tau) pairs [ms] after the command delay.
Usage: python enc_band.py <tag> <roll|hip|knee> <dead:tau>[,<dead:tau>...] [set] [--delay 25]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, json, numpy as np
from enc_lib import motor_model, encoder


def cfit(x, ph, w):
    B = np.stack([np.sin(ph[w]), np.cos(ph[w]), np.ones(w.sum())], 1)
    c = np.linalg.lstsq(B, x[w], rcond=None)[0]
    return c[0] + 1j * c[1]


def main(tag, jt, pairs, setn, delay):
    r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
    log = np.load(str(r['log']), allow_pickle=True)
    names = [str(x) for x in r['set_names']]; si = names.index(setn)
    st = json.loads(str(r['sets']))[si]; gap = np.radians(np.tile(st['backlash'], 4))
    k = ('roll', 'hip', 'knee').index(jt); J = [k + 3 * i for i in range(4)]
    ql = r['q_sim'][:, si]; qr = r['q_real']; tg = r['tgt']
    enc = {f'{d:g}:{t:g}': encoder(ql, motor_model(tg, delay, d, t), gap) for d, t in pairs}
    nsw = len(log['chirp_plan']); mask = log['chirp_mask'] if 'chirp_mask' in log.files else np.ones((nsw, 3))
    for s in range(nsw):
        if mask[s][k] == 0:
            continue
        a, f0, f1, dur = log['chirp_plan'][s]; m = r['seg'] == s; tt = np.arange(m.sum()) * 0.02
        f = f0 + (f1 - f0) * tt / dur; ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / dur)
        ed = np.linspace(f0, f1, 5); W = [(f >= ed[i]) & (f < ed[i + 1]) & (tt > 1) & (tt < dur - 1) for i in range(4)]
        fc = (ed[:-1] + ed[1:]) / 2
        print(f'sweep {s + 1} x{a:g}  bands ' + ' / '.join(f'{ed[i]:.1f}-{ed[i + 1]:.1f}' for i in range(4)) + ' Hz')
        def line(nm, q):
            A = np.array([[cfit(q[m][:, j], ph, w) for j in J] for w in W]); T = np.array([[cfit(tg[m][:, j], ph, w) for j in J] for w in W])
            lag = np.angle(T / A) / (2 * np.pi * fc[:, None]) * 1000; amp = np.degrees(np.abs(A))
            print(f'  {nm:10s} amp ' + ' '.join(f'{x:4.1f}' for x in amp.mean(1)) + '   L/R ' + ' '.join(f'{amp[i, [0, 2]].mean():3.1f}/{amp[i, [1, 3]].mean():3.1f}' for i in range(4)) + '   lag ms ' + ' '.join(f'{x:4.0f}' for x in lag.mean(1)))
        line('ROBOT', qr)
        for nm, q in enc.items():
            line('sim ' + nm, q)
        line('sim link', ql)


a = sys.argv[1:]; dl = 25.0
if '--delay' in a:
    i = a.index('--delay'); dl = float(a[i + 1]); a = a[:i] + a[i + 2:]
main(a[0], a[1], [tuple(float(v) for v in p.split(':')) for p in a[2].split(',')], a[3] if len(a) > 3 else 'm', dl)
