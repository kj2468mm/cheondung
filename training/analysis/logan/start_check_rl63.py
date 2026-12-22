import glob, sys, numpy as np
sys.path.insert(0, '..'); sys.dont_write_bytecode = True
fs = sorted(glob.glob('rl_log_20261222_081036_parts/rl_log*_part*.npz')); D = [np.load(f, allow_pickle=True) for f in fs]
N = [len(d['t']) for d in D]; K = [k for k in D[0].files if D[0][k].shape and len(D[0][k]) == N[0] and k not in ('iq_t',)]
new = {k: np.concatenate([d[k] for d in D]) for k in K if all(k in d.files and len(d[k]) == n for d, n in zip(D, N))}
for k in ('iq_t', 'iq_node', 'iq_meas', 'iq_set'): new[k] = np.concatenate([d[k] for d in D])
R2D = 57.2958; pit = lambda g: np.degrees(np.arctan2(g[:, 0], -g[:, 2])); rol = lambda g: np.degrees(np.arctan2(-g[:, 1], -g[:, 2]))
print('== START, first 1 s (still robot, zero command)')
for n, d in (('051913', None), ('064519', None), ('074644', None), ('075356 jump', 'rl_log_20261222_075356.npz'), ('081036 RL63', new)):
    d = np.load(f'rl_log_20261222_{n}.npz' if d is None else d, allow_pickle=True) if not isinstance(d, dict) else d
    i = d['t'] < 1.0; g, w, a = d['g'][i], np.linalg.norm(d['w'][i], axis=1), np.linalg.norm(d['acc'][i], axis=1); T = np.r_[np.zeros((1, 12)), d['tgt'][i]]
    print(f'{n:12s} pitch0 {pit(g)[0]:+5.1f} pitch range {np.ptp(pit(g)):4.1f} roll range {np.ptp(rol(g)):4.1f} |w|max {w.max():.2f} |qd|max {np.abs(d["qd"][i]).max():4.1f} acc max {a.max():.1f} biggest target step {np.degrees(np.abs(np.diff(T, axis=0)).max()):.0f} cmd {np.abs(d["cmd"][i]).max():.2f}')
d = new; t = d['t']; print('== RUN %.0f s, longest step %.1f ms, comp max %.1f ms, gap in t? %s' % (t[-1], 1e3 * np.diff(t).max(), 1e3 * d['comp'].max(), len(t)))
g = d['g']; tilt = np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))); w = np.linalg.norm(d['w'], axis=1); cm = np.abs(d['cmd'])
for lo in range(0, int(t[-1]), 20):
    i = (t >= lo) & (t < lo + 20); print('%4d s mode %s tilt max %4.1f |w| max %.1f vx max %.2f vy %.2f wz %.2f heat %d stall %d gap %.0f btn %.2f' % (lo, sorted(set(d['mode'][i])), tilt[i].max(), w[i].max(), cm[i, 0].max(), cm[i, 1].max(), cm[i, 2].max(), d['heat'][i].max(), d['stall'][i].max(), d['gap'][i].max(), d['btn'][i].max()))
import rl_odo as o
def H(q, gg): gg = gg / np.linalg.norm(gg); return np.array([1e3 * np.dot(o.foot_pos(list(q), k), gg) for k in range(4)])
print('== standing foot depths FL FR RL RR'); still = (cm.max(1) < 1e-3) & (d['mode'] == 0) & (w < .05)
for lo in range(0, int(t[-1]), 40):
    i = still & (t >= lo) & (t < lo + 40)
    if i.sum() > 100: print(lo, H(np.median(d['q'][i], 0), np.median(g[i], 0)).round(0), 'tgt-q roll [deg]', np.degrees(np.median((d['tgt'] - d['q'])[i][:, [0, 3, 6, 9]], 0)).round(1))
np.savez('081036_joined.npz', **new)
