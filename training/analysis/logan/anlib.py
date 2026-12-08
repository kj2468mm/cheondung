# Summarize today's walking logs and look for the stale sensor at the end (E3)
import glob, re, numpy as np
D = 'C:/Users/user/Downloads/cheondung_pi_rl/logs/'
NAMES = [f'{g}_{j}' for g in ('FL', 'FR', 'RL', 'RR') for j in ('roll', 'hip', 'knee')]
NODE = [0x019, 0x014, 0x015, 0x018, 0x016, 0x017, 0x021, 0x010, 0x011, 0x020, 0x012, 0x013]
ONCE = {'iq_nodes_policy'}

def load(base):
    f = D + base + '.npz'
    import os
    if os.path.exists(f):
        return dict(np.load(f)), 'full'
    if os.path.exists(f + '.tmp'):
        return dict(np.load(f + '.tmp')), 'tmp'
    out = {}
    for p in sorted(glob.glob(D + base + '_part[0-9][0-9][0-9].npz')):
        with np.load(p) as d:
            for k in d.files:
                if k in ONCE: out.setdefault(k, d[k])
                else: out.setdefault(k, []).append(d[k])
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}, 'parts'

