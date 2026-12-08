# Robot walking report for the two 11-30 walking logs: speed tracking per command bin, top speed, heading hold, body sway p2p, turning, gait frequency.
import numpy as np
from anlib import load, NAMES
def seg_steady(c, n_min):
    # mask of samples where the command has been constant (within 0.02) for the previous n_min samples
    ok = np.zeros(len(c), bool); run = 0
    for i in range(1, len(c)):
        run = run + 1 if abs(c[i] - c[i-1]) < 0.02 else 0
        ok[i] = run >= n_min
    return ok
for b in ['rl_log_20261130_190147', 'rl_log_20261130_191318']:
    L, _ = load(b); t = L['t']; dt = 0.02
    raw, cmd, odo, w, g, mode, yaw = L['cmd_raw'], L['cmd'], L['odo'], L['w'], L['g'], L['mode'], L['yaw']
    wk = mode == 0
    print(f'\n##### {b}  {t[-1]:.0f} s')
    # speed tracking per command bin (steady >= 1.5 s, skip first 1.0 s for odo 0.5 s average)
    st = seg_steady(raw[:, 0], 75) & wk & (np.abs(raw[:, 2]) < 0.05)
    print(' vx tracking (steady >=1.5 s, no turn): raw cmd -> policy cmd -> odo vx [m/s], ratio odo/raw, samples')
    for lo, hi in [(-0.6, -0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        m = st & (raw[:, 0] >= lo) & (raw[:, 0] < hi)
        if m.sum() > 25:
            print(f'   {lo:5.2f}..{hi:4.2f}: {raw[m,0].mean():5.2f} -> {cmd[m,0].mean():5.2f} -> {odo[m,0].mean():5.2f}  ratio {odo[m,0].mean()/raw[m,0].mean():.2f}  (policy {odo[m,0].mean()/cmd[m,0].mean():.2f})  n {m.sum()}  odo std {odo[m,0].std():.2f}')
    print(f' max raw vx {raw[:,0].max():.2f}, max policy vx {cmd[:,0].max():.2f}, max odo vx {odo[:,0].max():.2f} (0.5 s avg), min odo vx {odo[:,0].min():.2f}')
    # top speed sustained 2 s
    k = 100; mv = np.convolve(odo[:, 0], np.ones(k)/k, 'valid'); print(f' best 2 s mean odo vx {mv.max():.2f} m/s')
    # odo lateral drift while straight
    mstr = st & (raw[:, 0] > 0.15) & (np.abs(raw[:, 1]) < 0.03)
    print(f' lateral odo vy while straight fwd: mean {odo[mstr,1].mean():+.3f} m/s, std {odo[mstr,1].std():.3f}')
    # yaw: heading hold while straight
    e = np.degrees(yaw[:, 0]); corr = yaw[:, 1]
    print(f' heading error while straight fwd: mean {e[mstr].mean():+.1f} deg, |e| p50/p95 {np.percentile(np.abs(e[mstr]),50):.1f}/{np.percentile(np.abs(e[mstr]),95):.1f} deg, '
          f'correction mean {corr[mstr].mean():+.3f} rad/s, |corr| p95 {np.percentile(np.abs(corr[mstr]),95):.2f}, at limit {np.mean(np.abs(corr[mstr])>=0.49)*100:.0f}%')
    # wobble: yaw/roll/pitch rate rms and angle p2p per 1 s window while walking straight
    ang = {'yaw': np.cumsum(w[:, 2]) * dt}
    roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2])); pitch = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1)))
    def p2p(sig, m, win=50):
        out = []
        idx = np.nonzero(m)[0]
        for s in range(0, len(idx) - win, win):
            j = idx[s:s+win]
            if j[-1] - j[0] != win - 1: continue
            x = sig[j]; x = x - np.polyval(np.polyfit(np.arange(win), x, 1), np.arange(win))
            out.append(x.max() - x.min())
        return np.array(out)
    for spd_lo, spd_hi in [(0.15, 0.45), (0.45, 0.7), (0.7, 1.01)]:
        m = mstr & (raw[:, 0] >= spd_lo) & (raw[:, 0] < spd_hi)
        if m.sum() < 100: continue
        py = p2p(np.degrees(ang['yaw']), m); pr = p2p(roll, m); pp = p2p(pitch, m)
        print(f'  straight {spd_lo}-{spd_hi} m/s: wobble p2p per 1 s (median/p90) yaw {np.median(py):.1f}/{np.percentile(py,90):.1f}, '
              f'roll {np.median(pr):.1f}/{np.percentile(pr,90):.1f}, pitch {np.median(pp):.1f}/{np.percentile(pp,90):.1f} deg; '
              f'rate rms wx/wy/wz {np.degrees(np.sqrt((w[m]**2).mean(0))).round(0)} deg/s; mean roll {roll[m].mean():+.1f} pitch {pitch[m].mean():+.1f}')
        # dominant frequency of wz
        x = w[m, 2] - w[m, 2].mean(); f = np.fft.rfftfreq(len(x), dt); P = np.abs(np.fft.rfft(x))
        sel = (f > 0.5) & (f < 8); print(f'     wz dominant {f[sel][np.argmax(P[sel])]:.2f} Hz')
    # turning tracking
    stt = seg_steady(raw[:, 2], 50) & wk & (np.abs(raw[:, 2]) > 0.2)
    for lo, hi in [(0.2, 0.6), (0.6, 1.0), (1.0, 1.7)]:
        for sg in (1, -1):
            m = stt & (sg*raw[:, 2] >= lo) & (sg*raw[:, 2] < hi)
            if m.sum() > 25:
                print(f'  turn cmd {sg*raw[m,2].mean():+.2f} rad/s (vx {raw[m,0].mean():.2f}): gyro wz {w[m,2].mean():+.2f}  ratio {w[m,2].mean()/raw[m,2].mean():.2f}  n {m.sum()}')
    # step frequency from knee q
    m = mstr & (raw[:, 0] > 0.3)
    if m.sum() > 200:
        x = L['q'][m, 2] - L['q'][m, 2].mean(); f = np.fft.rfftfreq(len(x), dt); P = np.abs(np.fft.rfft(x)); sel = (f > 0.5) & (f < 6)
        print(f'  gait frequency (FL knee) {f[sel][np.argmax(P[sel])]:.2f} Hz')
