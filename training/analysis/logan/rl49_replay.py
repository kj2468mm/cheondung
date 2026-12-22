"""Replay recorded robot logs through the RL49 current watch (HeatWatch) offline.
Knee currents are the measured ones (iq log); roll and hip currents were not logged, so they are ESTIMATED from the
position error with the sim model values (20 Nm/rad, roll 0.83 / hip 1.28 Nm/A) - only to see how the watch reacts."""
import sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np
import rl_ctrl, rl_io
NODE = [0x019, 0x014, 0x015, 0x018, 0x016, 0x017, 0x021, 0x010, 0x011, 0x020, 0x012, 0x013]   # policy order
NAMES = {n: rl_io.JOINT_NAMES[i] for i, n in enumerate(NODE)}
KP = 20.0; NM_PER_A = {'roll': 16.6 / 20, 'hip': 25.6 / 20, 'knee': 20.5 / 20}
class Enc: pass
now = [0.0]; rl_ctrl.t.monotonic = lambda: now[0]
def run(f, label):
    d = np.load(f); t = d['t']; qd = d['qd']; e = d['tgt'] - d['q']; mode = d['mode']; cmd = d['cmd']
    it, inode, im = d['iq_t'], d['iq_node'].astype(int), d['iq_meas']
    order = np.argsort(it); it, inode, im = it[order], inode[order], im[order]; j = 0
    enc = Enc(); enc.iq = {n: None for n in NODE}
    hw = rl_ctrl.HeatWatch(NODE, NAMES); sent = []
    spd = [0.0] * 12; k = min(1.0, 0.02 / rl_ctrl.STALL_V_TAU)
    hp = []; sp = []; walk = (np.abs(cmd).sum(1) > 0.05) & (mode == 0)
    for i in range(len(t)):
        now[0] = float(t[i])
        while j < len(it) and it[j] <= t[i]:
            enc.iq[int(inode[j])] = (0.0, float(im[j]), float(it[j])); j += 1
        for c, n in enumerate(NODE):                       # estimated current for the joints without a record
            kind = NAMES[n].split('_')[1]
            if kind != 'knee':
                enc.iq[n] = (0.0, abs(float(e[i, c])) * KP / NM_PER_A[kind], now[0])
        spd = [s0 + (abs(v) - s0) * k for s0, v in zip(spd, qd[i])]
        if i % 10 == 0:
            a, b = hw.check(enc, {n: spd[c] for c, n in enumerate(NODE)}, lambda line: sent.append((now[0], line.strip())))
            hp.append(a); sp.append(b)
        else:
            hp.append(hp[-1] if hp else -1); sp.append(sp[-1] if sp else -1)
    hp = np.array(hp); sp = np.array(sp)
    ev = [(tt, ln) for k2, (tt, ln) in enumerate(sent) if k2 % 3 == 0]
    st = [x for x in ev if x[1].startswith(('<E,10', '<W,3'))]; he = [x for x in ev if x[1][:4] in ('<E,8', '<E,9', '<W,1', '<W,2')]
    print(f"\n{label}: {t[-1]:.0f} s, walking {walk.mean()*100:.0f} % of the time")
    print(f"  heat % max {hp.max():.0f} (walking {hp[walk].max() if walk.any() else -1:.0f}),  stall % max {sp.max():.0f} "
          f"(while walking {sp[walk].max() if walk.any() else -1:.0f}, not walking {sp[~walk].max():.0f})")
    print(f"  stall warnings: {len(st)}" + (f", first at {st[0][0]:.0f} s: {st[0][1]}" if st else ""))
    for x in st[1:4]: print(f"      {x[0]:.0f} s {x[1]}")
    print(f"  heat warnings: {len(he)}" + (f", first at {he[0][0]:.0f} s: {he[0][1]}" if he else ""))
    # measured knees only: stall estimate of the knees (real currents)
    return hw
for f, lab in zip(sys.argv[3::2], sys.argv[4::2]): run(f, lab)
print("\nstatus line:", rl_ctrl.status_line(0, 80, 0.3, 0.0, 23.1, 41.2, 130.4).strip(), "| old call:", rl_ctrl.status_line(2, None, 0, 0, 23.0).strip())
