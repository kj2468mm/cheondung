# Summarize today's walking logs and look for the stale sensor at the end (E3)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import glob, re, numpy as np
D = f'{_cp.ROBOT_LOGS}/'
NAMES = [f'{g}_{j}' for g in ('FL', 'FR', 'RL', 'RR') for j in ('roll', 'hip', 'knee')]
NODE = [0x019, 0x014, 0x015, 0x018, 0x016, 0x017, 0x021, 0x010, 0x011, 0x020, 0x012, 0x013]
ONCE = {'iq_nodes_policy'}

def load(base):
    f = D + base + '.npz'
    import os
    if os.path.exists(f):
        return dict(np.load(f)), 'full'
    out = {}
    for p in sorted(glob.glob(D + base + '_part[0-9][0-9][0-9].npz')):
        with np.load(p) as d:
            for k in d.files:
                if k in ONCE: out.setdefault(k, d[k])
                else: out.setdefault(k, []).append(d[k])
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}, 'parts'

bases = sorted({re.sub(r'(_part\d{3})?\.npz$', '', p.split('/')[-1]) for p in glob.glob(D + 'rl_log_20261130_*.npz')})
for b in bases:
    L, kind = load(b)
    t = L['t']; n = len(t); dur = t[-1] - t[0]
    mode = L['mode']; cmd = L['cmd_raw'] if 'cmd_raw' in L else L['cmd']
    walk = mode == 0
    mv = np.linalg.norm(cmd[:, :2], axis=1) > 0.05
    odo = L['odo']
    print(f'\n=== {b} ({kind}) {n} steps, {dur:.0f} s, dt median {np.median(np.diff(t))*1000:.1f} ms')
    um, cnt = np.unique(mode, return_counts=True)
    print('  mode share:', {int(u): f'{c/n*100:.0f}%' for u, c in zip(um, cnt)})
    print(f'  moving {mv.mean()*100:.0f}% of time; cmd vx p5/p95 {np.percentile(cmd[:,0],5):.2f}/{np.percentile(cmd[:,0],95):.2f}, '
          f'|vx|>0.6 {np.mean(np.abs(cmd[:,0])>0.6)*100:.0f}%, vz p95 {np.percentile(np.abs(cmd[:,1]),95):.2f}, yaw p95 {np.percentile(np.abs(cmd[:,2]),95):.2f}')
    if mv.any():
        print(f'  odo vx mean while moving fwd: {odo[(cmd[:,0]>0.2),0].mean() if (cmd[:,0]>0.2).any() else float("nan"):.2f} m/s; '
              f'max |odo vx| {np.abs(odo[:,0]).max():.2f}')
    gz = L['g'][:, 2]
    print(f'  gravity z min (tilt) {gz.max():.2f}; body tilt p95 {np.degrees(np.arccos(np.clip(-gz,-1,1)))[walk].max() if walk.any() else 0:.1f} deg max')
    # hip / knee currents
    if 'iq_t' in L and len(L['iq_t']):
        pol = L['iq_nodes_policy']
        s = '  Iq (|meas| rms / p99 / max A): '
        for i in pol:
            nd = NODE[i]; m = L['iq_node'] == nd
            v = L['iq_meas'][m]
            if len(v): s += f'{NAMES[i]} {np.sqrt(np.mean(v**2)):.1f}/{np.percentile(np.abs(v),99):.1f}/{np.abs(v).max():.1f}  '
        print(s)
        # 60 s moving rms peak
        for i in pol:
            nd = NODE[i]; m = L['iq_node'] == nd
            tt, v = L['iq_t'][m], L['iq_meas'][m]
            if len(v) > 10:
                h = 0.0; hm = 0.0; tp = tt[0]
                for ti, vi in zip(tt, v):
                    dtt = max(ti - tp, 0); tp = ti
                    h += (vi*vi - h) * min(dtt / 60.0, 1.0); hm = max(hm, h)
                print(f'    {NAMES[i]} 60 s I2-filter peak {np.sqrt(hm):.1f} A rms')
    # end: frozen joints in the last ticks
    q, qd = L['q'], L['qd']
    k = 6
    tail = q[-k:]
    frozen = [i for i in range(12) if np.all(tail[:, i] == tail[0, i]) and np.all(qd[-k:, i] == qd[-k, i])]
    # last change index per joint
    lastchg = []
    for i in range(12):
        dq = np.nonzero(np.diff(q[:, i]) != 0)[0]
        lastchg.append(n - 1 - (dq[-1] + 1) if len(dq) else n)
    print('  steps since last change at end (per joint):', {NAMES[i]: lastchg[i] for i in range(12) if lastchg[i] > 1})
    for key in ('imu_acc_t', 'imu_gyr_t', 'imu_ang_t'):
        if key in L and len(L[key]):
            print(f'  {key} last {L[key][-1]:.2f} vs t end {t[-1]:.2f} (gap {t[-1]-L[key][-1]:.2f} s)')
