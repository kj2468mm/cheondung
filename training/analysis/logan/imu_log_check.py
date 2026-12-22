"""IMU check from robot logs (schedule items 2-9 .. 2-11): does the sensor stay usable with the motors on?

    python imu_log_check.py rl_log_20261211_152806 [more log names ...]

Per log: stream rate and gaps; largest 20 ms step; standing = gyro noise, attitude against the accelerometer, yaw
drift; walking = peak acceleration against the +-16 g range, gyro noise above the gait band; attitude right after
the walk stops; delay of the gyro against the body rate computed from the legs (feet on the ground do not move).
The delay is gyro minus ENCODER path: a delay that both share does not show. It is only printed when the two rates
agree well enough. Works for old MW-AHRS logs (= the reference) and for H30 logs (same body-frame arrays).
"""
import os
import sys

import numpy as np

from anlib import load

A = np.array([0.3097, 0.3087]); D = np.array([0.3455, 0.2047]); G = np.array([0.2557, 0.1738])     # FK of foot.py
FC = G + np.array([0.0265, -0.0974]); DA = D - A; GD = G - D; FG = FC - G
HIP_X = np.array([0.15075, 0.15075, -0.15075, -0.15075]); PLANE_Y = np.array([0.1337, -0.1337, 0.1337, -0.1337])
ROLL_Y = np.array([0.0495, -0.0495, 0.0495, -0.0495])
R2D = 180.0 / np.pi
LAGS = np.arange(-0.10, 0.1501, 0.002)


def rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def feet(q):
    """Foot positions (n, 4, 3) in the body frame."""
    p = np.zeros((len(q), 4, 3))
    for i in range(4):
        r, h, k = q[:, 3 * i], q[:, 3 * i + 1], q[:, 3 * i + 2]
        a, b, c = rot(DA, h), rot(GD, h + k), rot(FG, h)
        px, pz = a[0] + b[0] + c[0], a[1] + b[1] + c[1]
        y0 = PLANE_Y[i] - ROLL_Y[i]
        cr, sr = np.cos(r), np.sin(r)
        p[:, i] = np.stack([HIP_X[i] + px, ROLL_Y[i] + y0 * cr - pz * sr, y0 * sr + pz * cr], -1)
    return p


def leg_rate(q, qd, g, eps=1e-3):
    """Body angular rate (n, 3) [rad/s] from the feet on the ground, and the mask of usable samples.

    A foot that stands still in the world moves with -(v + w x p) in the body frame; 3 or 4 such feet give v and w."""
    p = feet(q)
    pv = (feet(q + eps * qd) - feet(q - eps * qd)) / (2 * eps)
    up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    h = np.einsum('tlk,tk->tl', p, up)
    on = (h - h.min(1, keepdims=True)) < 0.006
    w, ok = np.zeros((len(q), 3)), on.sum(1) >= 3
    for pat in {tuple(x) for x in on[ok]}:
        m = ok & (on == np.array(pat)).all(1)
        j = np.flatnonzero(pat)
        a = np.zeros((m.sum(), 3 * len(j), 6))
        for n, k in enumerate(j):
            x, y, z = p[m, k].T
            o = np.zeros_like(x)
            a[:, 3 * n:3 * n + 3, :3] = -np.eye(3)                  # -(v + w x p)
            a[:, 3 * n:3 * n + 3, 3:] = -np.stack([np.stack([o, z, -y], -1), np.stack([-z, o, x], -1),
                                                   np.stack([y, -x, o], -1)], 1)
        b = pv[m][:, j].reshape(m.sum(), -1, 1)
        sol = np.linalg.pinv(a) @ b
        res = np.abs(a @ sol - b).max((1, 2))
        w[m] = sol[:, 3:, 0]
        ok[np.flatnonzero(m)[res > 0.08]] = False                   # a foot slides or is in the air after all
    return w, ok


def delay(t, w_leg, use, tg, gyr):
    """Lag [ms] of the gyro behind the leg rate with the best correlation, and that correlation (roll + pitch rate)."""
    tt, best = t[use], []
    for lag in LAGS:
        c = 0.0
        for i in (0, 1):
            x, y = w_leg[use, i], np.interp(tt + lag, tg, gyr[:, i])
            c += np.corrcoef(x, y)[0, 1] / 2
        best.append(c)
    k = int(np.argmax(best))
    if 0 < k < len(LAGS) - 1:
        a, b, c = best[k - 1:k + 2]
        off = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0
    else:
        off = 0.0
    return (LAGS[k] + off * 0.002) * 1000.0, best[k]


def runs(mask, n_min):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n_min]


def tilt_gap(g, acc):
    """Angle [deg] between gravity of the attitude and of the averaged accelerometer (both body frame)."""
    a, b = g.mean(0), -acc.mean(0)
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def check(base):
    log, kind = load(os.path.splitext(os.path.basename(base))[0])
    print(f'\n== {base} ({kind})')
    if 't' not in log or 'imu_gyr' not in log:
        print('  no such log, or no full-rate IMU data in it')
        return None
    t, q, qd, g = log['t'].astype(float), log['q'], log['qd'], log['g']
    cmd = np.abs(log['cmd_raw' if 'cmd_raw' in log else 'cmd']).max(1)
    ta, acc, tg, gyr = log['imu_acc_t'].astype(float), log['imu_acc'], log['imu_gyr_t'].astype(float), log['imu_gyr']
    out = {}
    dt = np.diff(tg)
    ts = np.diff(t)
    out['rate'] = len(tg) / (tg[-1] - tg[0])
    print(f'  IMU {out["rate"]:.1f} Hz, gap p99 {np.percentile(dt, 99) * 1e3:.1f} / max {dt.max() * 1e3:.1f} ms;  control step max '
          f'{ts.max() * 1e3:.1f} ms, steps above 25 ms: {(ts > 0.025).sum()} of {len(ts)}')
    spd = np.abs(qd).max(1)
    still = runs((cmd < 1e-3) & (spd < 1.0), 250)                    # 5 s and more without motion
    noise, gaps, drift = [], [], []
    for a, b in still:
        a += 100                                                    # skip the first 2 s after a motion
        m, n = (tg >= t[a]) & (tg <= t[b - 1]), (ta >= t[a]) & (ta <= t[b - 1])
        if m.sum() > 100 and n.sum() > 100:
            noise.append(gyr[m].std(0) * R2D)
            gaps.append(tilt_gap(g[a:b], acc[n]))
            if 'yaw' in log and t[b - 1] - t[a] > 20 and log['yaw'].ndim == 1:
                y = np.unwrap(log['yaw'][a:b].astype(float))
                drift.append((y[-1] - y[0]) * R2D / (t[b - 1] - t[a]) * 60)
    if noise:
        s = np.median(noise, 0)
        out['still'] = s
        print(f'  standing ({len(noise)} pieces): gyro std {s[0]:.2f} {s[1]:.2f} {s[2]:.2f} deg/s, attitude - accelerometer '
              f'median {np.median(gaps):.2f} / max {max(gaps):.2f} deg'
              + (f', yaw drift median {np.median(drift):+.2f} deg/min' if drift else ''))
    walk = runs(cmd > 0.1, 100)
    wm = np.zeros(len(tg), bool)
    am = np.zeros(len(ta), bool)
    for a, b in walk:
        wm |= (tg >= t[a]) & (tg <= t[b - 1])
        am |= (ta >= t[a]) & (ta <= t[b - 1])
    if am.sum() > 200:
        x = np.abs(acc[am]) / 9.80665
        hi = [np.std(np.diff(gyr[wm][:, i])) / np.sqrt(2) * R2D for i in range(3)]   # sample-to-sample part only
        out['peak'] = x.max(0)
        print(f'  walking ({am.sum() / out["rate"]:.0f} s): |acc| p99.9 {np.percentile(x, 99.9, 0).round(1)} g, max {x.max(0).round(1)} g, '
              f'samples at 15.5 g or more: {(x >= 15.5).any(1).sum()};  gyro std {(gyr[wm].std(0) * R2D).round(0)} deg/s, '
              f'step to step {np.round(hi, 1)} deg/s')
        after = []
        for a, b in walk:
            if b + 150 < len(t) and cmd[b:b + 150].max() < 1e-3 and spd[b + 75:b + 150].max() < 1.0:
                n = (ta >= t[b + 75]) & (ta <= t[b + 149])
                after.append(tilt_gap(g[b + 75:b + 150], acc[n]))
        if after:
            print(f'  1.5 - 3 s after a walk: attitude - accelerometer median {np.median(after):.2f} / max {max(after):.2f} deg '
                  f'({len(after)} stops)')
    wl, use = leg_rate(q, qd, g)
    use &= np.linalg.norm(wl[:, :2], axis=1) < 6.0
    use &= np.linalg.norm(wl[:, :2], axis=1) > 0.05
    if use.sum() > 500:
        ms, c = delay(t, wl, use, tg, gyr)
        half = [delay(t, wl, use & s, tg, gyr)[0] for s in (t < np.median(t[use]), t >= np.median(t[use]))]
        out['delay'] = (ms, c)
        print(f'  gyro behind the leg rate: {ms:+.1f} ms (halves {half[0]:+.1f} / {half[1]:+.1f}), correlation {c:.2f}, '
              f'{use.sum()} samples' + ('' if c > 0.6 else '  !! correlation too low, do not use this number'))
    else:
        print(f'  delay: only {use.sum()} usable samples - needs a log with the body tilting / swaying on 3 or 4 standing feet')
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for b in sys.argv[1:]:
        check(b)
