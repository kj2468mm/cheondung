"""Encoder RMSE [deg] per joint type and sweep of chirp replays (any number of sweeps), one set per line.
Usage: python chirp_enc_rmse.py <set name> <replay tag> [<replay tag> ...]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import cheondung_paths as _cp
import sys

import numpy as np

S = _cp.ISAACLAB + "/scripts/chirp_replay_"
for tag in sys.argv[2:]:
    r = np.load(f"{S}{tag}.npz", allow_pickle=True)
    qe = np.load(f"{S}{tag}_enc.npz")["q_enc"]
    i = [str(x) for x in r["set_names"]].index(sys.argv[1])
    e, seg = np.degrees(qe[:, i] - r["q_real"]), r["seg"]
    rm = lambda k, m: float(np.sqrt((e[m][:, k::3] ** 2).mean()))
    print(f"{tag:34s}" + " | ".join(f"{n} all {rm(k, seg >= 0):.2f}, sweeps " + " ".join(f"{rm(k, seg == s):.2f}" for s in sorted(set(seg[seg >= 0].tolist())))
                                   for k, n in enumerate(("roll", "hip", "knee"))))
