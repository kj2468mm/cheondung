"""Stairs-down fall analysis on a per-step dump (cheondung_stairs_check.py --dump fwd).
Usage: python fall_scan.py <dump tag> [...]      (<Isaac Lab>/scripts/terrain_dump_<tag>.npz)
Per robot that fell: time of the fall, what ended it (tip over = gravity z > -0.5, or base hit), the direction of
the tip (pitch nose down / nose up, roll), and the state 1.0 / 0.5 / 0.2 s before: pitch, pitch rate, forward and
vertical speed, feet in contact, which feet are below the base's step."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import cheondung_paths as cp
D = np.degrees
LEG = ['FL', 'FR', 'RL', 'RR']


def load(tag):
    d = np.load(f'{cp.ISAACLAB}/scripts/terrain_dump_{tag}.npz')
    return {k: d[k] for k in d.files}


def angles(g):
    """body roll (+ = left side up), pitch (+ = nose up) [deg] from the projected gravity."""
    return D(np.arctan2(g[..., 1], -g[..., 2])), D(np.arctan2(-g[..., 0], -g[..., 2]))


def fall_step(d):
    """first step with gravity z > -0.5 or a base hit, -1 if none."""
    bad = (d['g'][..., 2] > -0.5) | (d['base_hit'] > 0.5)
    first = np.where(bad.any(0), bad.argmax(0), -1)
    return first, bad


if __name__ == '__main__':
    for tag in sys.argv[1:]:
        d = load(tag); dt = float(d['dt']); T, N = d['g'].shape[:2]
        lo, hi, width, plat = d['geom'][0]
        lvl = d['level']; h = lo + (lvl + 0.5) / 10 * (hi - lo)
        first, bad = fall_step(d)
        roll, pitch = angles(d['g'])
        print(f'=== {tag}: {N} robots, {T * dt:.0f} s, steps {lo * 100:.0f}-{hi * 100:.0f} cm, tread {width * 100:.0f} cm, platform {plat:.1f} m')
        print('level  step cm  n  fell  | tip nose-down / nose-up / sideways / base hit first | fall time s (median) | distance from centre at the fall m')
        for L in range(10):
            m = lvl == L; f = m & (first >= 0)
            kinds = {'down': 0, 'up': 0, 'side': 0, 'hit': 0}; tt = []; rr = []
            for i in np.flatnonzero(f):
                k = first[i]
                if d['base_hit'][k, i] > 0.5 and d['g'][k, i, 2] <= -0.5:
                    kinds['hit'] += 1
                elif abs(roll[k, i]) > abs(pitch[k, i]):
                    kinds['side'] += 1
                elif pitch[k, i] < 0:
                    kinds['down'] += 1
                else:
                    kinds['up'] += 1
                tt.append(k * dt); rr.append(np.abs(d['pos'][k, i, :2]).max())
            print(f'{L:5d} {h[m][0] * 100:7.1f} {m.sum():3d} {f.sum():4d}  | {kinds["down"]:3d} {kinds["up"]:3d} {kinds["side"]:3d} {kinds["hit"]:3d} | '
                  + (f'{np.median(tt):4.1f} | {np.median(rr):.2f}' if tt else '  -  |  -'))
