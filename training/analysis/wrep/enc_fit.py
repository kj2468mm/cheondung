"""Encoder servo model fit, offline on chirp replay files, built the way the sim does it:
the command issued at policy step k is in effect from 20k + delay [ms] (zero-order hold, 5 ms physics steps); the
modelled motor follows it after `dead` more ms through a first-order filter with time constant tau; the encoder
reading at step i is motor-side link + clip(motor_model - link, +-gap/2).
Prints RMSE [deg] to the robot's encoder per joint type for a grid of (dead, tau).
Usage: python enc_fit.py <tag>[,<tag>...] [set] [--delay 25]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys, json, numpy as np

from enc_lib import motor_model, encoder


def main(tags, setn, delay):
    data = []
    for tag in tags:
        r = np.load(f'{_cp.ISAAC_SCRIPTS}/chirp_replay_{tag}.npz', allow_pickle=True)
        names = [str(x) for x in r['set_names']]; si = names.index(setn)
        st = json.loads(str(r['sets']))[si]
        data.append((tag, r['q_sim'][:, si], r['q_real'], r['tgt'], np.radians(np.tile(st['backlash'], 4))))
    grid = [(d, t) for d in (0, 10, 20, 30, 40, 50) for t in (0, 10, 20, 30, 40, 60)]
    res = {}
    for d, t in grid:
        row = []
        for tag, ql, qr, tg, gap in data:
            e = np.degrees(encoder(ql, motor_model(tg, delay, d, t), gap) - qr)
            row.append([np.sqrt((e[:, k::3] ** 2).mean()) for k in range(3)])
        res[(d, t)] = np.array(row)                               # [file, type]
    for k, nm in enumerate(('roll', 'hip', 'knee')):
        print(f'\n{nm}: RMSE deg, mean of {len(data)} files (rows dead ms after the command delay {delay:g} ms, columns tau ms)')
        print('  dead\\tau ' + ' '.join(f'{t:5d}' for t in (0, 10, 20, 30, 40, 60)))
        for d in (0, 10, 20, 30, 40, 50):
            print(f'  {d:7d}  ' + ' '.join(f'{res[(d, t)][:, k].mean():5.2f}' for t in (0, 10, 20, 30, 40, 60)))
        b = min(grid, key=lambda g: res[g][:, k].mean())
        print(f'  best dead {b[0]} tau {b[1]}: ' + ' / '.join(f'{x:.2f}' for x in res[b][:, k]) + '   now (0, 0): ' + ' / '.join(f'{x:.2f}' for x in res[(0, 0)][:, k]))


a = [x for x in sys.argv[1:] if not x.startswith('--')]
dl = float(sys.argv[sys.argv.index('--delay') + 1]) if '--delay' in sys.argv else 25.0
a = [x for x in a if x != str(dl) and x != sys.argv[sys.argv.index('--delay') + 1]] if '--delay' in sys.argv else a
main(a[0].split(','), a[1] if len(a) > 1 else 'm', dl)
