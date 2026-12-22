"""This pack's own values from walking logs of RL64+ (log key 'bat' = [V, A, used mAh, %]) -> bat_fit.json for the Pi.

  python bat_fit.py log1.npz [log2.npz ...] [--out bat_fit.json]      logs of ONE discharge, in time order
  python bat_fit.py --selftest

R_pack (pack + leads up to the sensor): slope of voltage against current over 0.1-1 s load changes; needs walking.
Resting-voltage table and capacity: V + I * R_pack against the used charge; only written when the logs run from a full
pack (first value >= 4.12 V per cell) down to <= 3.60 V per cell. Charge used between two program starts is not in the logs
(the robot standing with the program off): it is estimated with IDLE_A and the pause given by --pause_min (default 0).
Copy bat_fit.json to /home/pi/rl next to rl_bat_ina228.py; it is read at the next program start."""
import argparse
import json
import sys
import numpy as np

CELLS, V_EMPTY, IDLE_A = 6, 20.5, 1.1


def r_pack(runs):
    num = den = 0.0
    for t, b in runs:
        dt = np.median(np.diff(t))
        for lag in (0.1, 0.2, 0.5, 1.0):
            k = max(1, int(round(lag / dt)))
            dv, di = b[k:, 0] - b[:-k, 0], b[k:, 1] - b[:-k, 1]
            m = np.isfinite(dv) & np.isfinite(di) & (np.abs(di) > 1.0)
            num -= float((dv[m] * di[m]).sum())
            den += float((di[m] ** 2).sum())
    return (num / den, den) if den > 0 else (None, 0.0)


def fit(runs, pause_min=0.0):
    out = {}
    r, w = r_pack(runs)
    if r is None or w < 2000.0 or not 0.0 < r < 0.2:
        print('R_pack: not enough load changes in these logs' + ('' if r is None else f' (slope {r:.4f}, weight {w:.0f})'))
        return out
    out['r_pack'] = round(r, 5)
    print(f'R_pack {r * 1000:.1f} mOhm (10 A lower the voltage by {10 * r:.2f} V)')
    x0, last, X, V = 0.0, None, [], []
    for t, b in runs:
        b = b[np.isfinite(b[:, :3]).all(1)]
        if last is not None and b[0, 2] < last - 1.0:            # new program start: the count began again
            x0 += last + IDLE_A * 1000.0 * pause_min / 60.0
        last = b[-1, 2]
        X.append(x0 + b[:, 2])
        V.append((b[:, 0] + b[:, 1] * r) / CELLS)
    X, V = np.concatenate(X), np.concatenate(V)
    print(f'used {X[-1] - X[0]:.0f} mAh, resting voltage per cell {V[:500].mean():.3f} -> {V[-500:].mean():.3f} V')
    if V[:500].mean() < 4.12 or V[-500:].mean() > 3.60:
        print('no table: the logs do not cover a whole discharge (needs >= 4.12 V to <= 3.60 V per cell)')
        return out
    first = max(0.0, (4.20 - V[:500].mean()) / 0.012) / 100.0      # part already missing at the start (about 0.012 V per %)
    cap = (X[-1] - X[0]) / (1.0 - first)
    s = 100.0 * (1.0 - first) * (1.0 - (X - X[0]) / (X[-1] - X[0]))
    tab = []
    for p in list(range(0, 100, 5)):
        m = np.abs(s - p) < (0.5 if p in (0,) else 1.0)
        if m.sum() > 50:
            tab.append([float(np.median(V[m])), float(p)])
    tab.append([max(4.20, tab[-1][0] + 0.01), 100.0])
    for a, b in zip(tab, tab[1:]):                                 # strictly rising
        b[0] = max(b[0], a[0] + 0.001)
    out['cap_mah'] = round(cap)
    out['ocv'] = [[round(a, 4), b] for a, b in tab]
    print(f'capacity down to the last voltage {cap:.0f} mAh; table: ' + '  '.join(f'{b:.0f}% {a:.3f}' for a, b in tab))
    return out


def load(p):
    with np.load(p) as d:
        if 'bat' not in d.files:
            sys.exit(f'{p}: no key "bat" (log older than RL64)')
        if not np.isfinite(d['bat'][:, 0]).any():
            sys.exit(f'{p}: no sensor values')
        return np.asarray(d['t'], float), np.asarray(d['bat'], float)


def selftest():
    rng = np.random.default_rng(1)
    ocv = np.array([[3.40, 0], [3.62, 5], [3.70, 10], [3.75, 20], [3.80, 40], [3.86, 60], [4.00, 80], [4.20, 100]])
    r, cap, x, runs = 0.034, 4700.0, 0.0, []
    for _ in range(3):
        n = 60 * 50 * 14
        t = np.arange(n) * 0.02
        i = np.clip(7.0 + 5.0 * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 1.5, n), 0.5, None)
        used = np.cumsum(i) * 0.02 / 3.6
        k = x + used < cap
        v = np.interp(100 * (1 - (x + used) / cap), ocv[:, 1], ocv[:, 0]) * CELLS - i * r + rng.normal(0, 0.004, n)
        runs.append((t[k], np.stack([v, i, used, 0 * v], 1)[k]))
        x += used[k][-1]
        if not k.all():
            break
    o = fit(runs)
    ok = abs(o['r_pack'] - r) < 0.002 and abs(o['cap_mah'] - cap) < 0.04 * cap
    e = [a - np.interp(b, ocv[:, 1], ocv[:, 0]) for a, b in o['ocv']]
    ok = ok and max(abs(x) for x in e) < 0.03
    part = fit([runs[0]])
    ok = ok and 'r_pack' in part and 'ocv' not in part
    print('largest table error %.3f V; self-test %s' % (max(abs(x) for x in e), 'PASSED' if ok else 'FAILED'))
    json.dump(o, open('bat_fit_selftest.json', 'w'))
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='*')
    ap.add_argument('--out', default='bat_fit.json')
    ap.add_argument('--pause_min', type=float, default=0.0)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    res = fit([load(p) for p in a.logs], a.pause_min)
    if res:
        with open(a.out, 'w') as f:
            json.dump(res, f)
        print('written:', a.out, list(res))
