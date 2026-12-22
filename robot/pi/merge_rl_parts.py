"""Join <base>_partNNNN.npz files (left on the Pi after a power cut; walking, chirp or hold logs) into <base>.npz.

Usage (PC or Pi, needs numpy):
    python merge_rl_parts.py rl_log_20261126_011500        # base name, or any one part file
Every per-step array and every IMU / current record is concatenated in part order; constants (node lists, chirp
settings) are kept once. Part numbers may have 3 digits (before RL48) or 4.
"""

import glob
import re
import sys

import numpy as np

ONCE = {'iq_nodes_policy', 'nodes_policy', 'chirp_amp', 'chirp_phase', 'chirp_plan', 'chirp_mask', 'chirp_phases',
        'chirp_taper', 'chirp_gap', 'tick'}


def main(arg):
    base = re.sub(r'(_part\d+)?(\.npz)?$', '', arg)
    files = sorted(glob.glob(base + '_part[0-9]*.npz'), key=lambda f: int(re.search(r'_part(\d+)\.npz$', f).group(1)))
    if not files:
        sys.exit(f'no part files for {base}')
    out = {}
    for f in files:
        with np.load(f) as d:
            for k in d.files:
                if k in ONCE:
                    out.setdefault(k, d[k])
                else:
                    out.setdefault(k, []).append(d[k])
    out = {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}
    name = base + '.npz'
    np.savez(name, **out)
    print(f'{name}: {len(files)} parts, {len(out["t"])} steps ({out["t"][-1]:.1f} s)')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
