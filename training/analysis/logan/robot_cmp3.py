"""Robot log comparison: standing jitter at zero command, roll spread by speed, speed tracking.
Usage: python robot_cmp3.py NAME=log_base [NAME=log_base ...]   (logs in cheondung_pi_rl/logs, no extension)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys
import numpy as np
sys.path.insert(0, _cp.HERE + '/../../robot/pi')
import rl_odo

D = _cp.ROBOT_LOGS + '/'
LEGS = ('FL', 'FR', 'RL', 'RR')
DEG = 180.0 / np.pi


def segs(mask, n_min):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= n_min:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def one(name, base):
    import glob
    ps = sorted(glob.glob(D + base + '_part[0-9][0-9][0-9].npz')) or [D + base + '.npz']
    keys = ('t', 'q', 'qd', 'w', 'cmd', 'cmd_raw', 'a', 'tgt', 'odo', 'mode')
    d = {k: np.concatenate([np.load(f)[k] for f in ps]) for k in keys}
    t, q, qd, w, cmd, a, tgt, odo, mode = (d[k] for k in ('t', 'q', 'qd', 'w', 'cmd', 'a', 'tgt', 'odo', 'mode'))
    dt = float(np.median(np.diff(t)))
    print(f'\n===== {name}  {base}  {t[-1] - t[0]:.0f} s, dt {dt * 1000:.1f} ms, modes {np.unique(mode)}')
    walk = mode == np.bincount(mode.astype(int)).argmax()
    cn = np.abs(cmd).max(axis=1)
    raw = np.abs(d['cmd_raw']).max(axis=1)
    print("  cmd_raw max", np.abs(d["cmd_raw"]).max(axis=0), "cmd max", np.abs(cmd).max(axis=0))
    # --- 1) standing: zero command for >= 2 s, first 1 s dropped
    n1 = int(1.0 / dt)
    rows = []
    for i, j in segs(walk & (cn < 0.02), int(2.0 / dt)):
        i += n1
        if j - i < n1:
            continue
        s = slice(i, j)
        da = np.diff(a[s], axis=0)
        rows.append((j - i, np.sqrt((qd[s] ** 2).mean()), np.sqrt((w[s] ** 2).mean()),
                     np.sqrt((da ** 2).mean()), np.ptp(q[s], axis=0).max() * DEG,
                     np.sqrt((odo[s] ** 2).sum(axis=1)).mean(),
                     np.ptp(q[s][:, [2, 5, 8, 11]], axis=0).mean() * DEG, a[s].std(axis=0).mean()))
    if rows:
        r = np.array(rows)
        wgt = r[:, 0] / r[:, 0].sum()
        m = (r[:, 1:] * wgt[:, None]).sum(axis=0)
        print(f'  STAND zero cmd: {len(rows)} segments, {r[:, 0].sum() * dt:.0f} s')
        print(f'    joint vel rms {m[0]:.3f} rad/s | gyro rms {m[1]:.3f} rad/s | action step rms {m[2]:.3f} | '
              f'action std {m[6]:.3f}')
        print(f'    largest joint swing {m[3]:.1f} deg | mean knee swing {m[5]:.1f} deg | odo speed {m[4]:.3f} m/s')
        # stepping frequency of the knees while standing
        i, j = max(segs(walk & (cn < 0.02), int(2.0 / dt)), key=lambda x: x[1] - x[0])
        x = q[i + n1:j, 2] - q[i + n1:j, 2].mean()
        if len(x) > 64:
            f = np.fft.rfftfreq(len(x), dt)
            p = np.abs(np.fft.rfft(x * np.hanning(len(x))))
            print(f'    FL knee main frequency {f[1:][p[1:].argmax()]:.2f} Hz (longest segment {len(x) * dt:.1f} s)')
    else:
        print('  STAND: no zero-command segment')
    # --- 2) + 3) by forward command band
    foot = np.array([[rl_odo.foot_pos(q[k], L) for L in range(4)] for k in range(len(q))])
    print('  cmd vx band | time s | odo vx | v/cmd | roll joint mean deg FL FR RL RR | roll swing(p5-p95) deg | '
          'track width front/rear cm (mean, p95)')
    for lo, hi in ((0.25, 0.45), (0.45, 0.70), (0.70, 0.90), (0.90, 1.05), (1.05, 1.5), (-1.5, -0.25)):
        mk = walk & (cmd[:, 0] >= lo) & (cmd[:, 0] < hi) & (np.abs(cmd[:, 1]) < 0.1) & (np.abs(cmd[:, 2]) < 0.2)
        idx = np.concatenate([np.arange(i + n1 // 2, j) for i, j in segs(mk, int(1.0 / dt))] or [np.array([], int)])
        if len(idx) < n1 // 2:
            continue
        rq = q[idx][:, [0, 3, 6, 9]] * DEG
        sw = np.percentile(rq, 95, axis=0) - np.percentile(rq, 5, axis=0)
        wf = (foot[idx, 0, 1] - foot[idx, 1, 1]) * 100
        wr = (foot[idx, 2, 1] - foot[idx, 3, 1]) * 100
        vc = cmd[idx, 0].mean()
        print(f'  {lo:5.2f}..{hi:4.2f} | {len(idx) * dt:5.1f} | {odo[idx, 0].mean():6.2f} | {odo[idx, 0].mean() / vc:4.2f} | '
              + ' '.join(f'{v:6.1f}' for v in rq.mean(axis=0)) + ' | ' + ' '.join(f'{v:5.1f}' for v in sw) + ' | absp99 ' + ' '.join(f'{v:4.1f}' for v in np.percentile(np.abs(rq), 99, axis=0))
              + f' | F {wf.mean():.1f} {np.percentile(wf, 95):.1f}  R {wr.mean():.1f} {np.percentile(wr, 95):.1f}')
    st = walk & (cn < 0.02)
    if st.sum() > n1:
        wf = (foot[st, 0, 1] - foot[st, 1, 1]) * 100
        wr = (foot[st, 2, 1] - foot[st, 3, 1]) * 100
        print(f'  standing track width F {wf.mean():.1f} R {wr.mean():.1f} cm, roll joints '
              + ' '.join(f'{v:.1f}' for v in q[st][:, [0, 3, 6, 9]].mean(axis=0) * DEG))


for arg in sys.argv[1:]:
    one(*arg.split('='))
