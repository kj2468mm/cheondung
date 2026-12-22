"""Replay recorded logs through the RL50 position gap watch (GapWatch): when would warning 11 have come?"""
import sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np
import rl_ctrl, rl_io
NODE = [0x019, 0x014, 0x015, 0x018, 0x016, 0x017, 0x021, 0x010, 0x011, 0x020, 0x012, 0x013]
now = [0.0]; rl_ctrl.t.monotonic = lambda: now[0]
import builtins; _p = builtins.print; rl_ctrl.print = lambda *a, **k: None
for f, lab in zip(sys.argv[3::2], sys.argv[4::2]):
    d = np.load(f); t = d['t']; q = d['q']; tg = d['tgt']; qd = d['qd']
    gw = rl_ctrl.GapWatch(rl_io.JOINT_NAMES, NODE); sent = []
    spd = [0.0] * 12; k = min(1.0, 0.02 / rl_ctrl.STALL_V_TAU); held = 0.0
    for i in range(len(t)):
        now[0] = float(t[i])
        spd = [s0 + (abs(v) - s0) * k for s0, v in zip(spd, qd[i])]
        if i % 10 == 0:
            held = max(held, gw.check(q[i].tolist(), tg[i].tolist(), spd, 0.2, lambda line: sent.append((now[0], line.strip()))))
    ev = sent[::3]
    _p(f"\n{lab}: {t[-1]:.0f} s -> gap warnings {len(ev)}, longest held {held:.0f} s")
    seen = set()
    for tt, ln in ev:
        j = ln.split(' ')[2]
        if j not in seen or len(seen) > 99:
            seen.add(j); _p(f"   first for {j}: {tt:.0f} s  {ln}")
    if ev: _p(f"   last: {ev[-1][0]:.0f} s  {ev[-1][1]}")
