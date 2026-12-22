"""Standing at a zero command: robot log against the sim log (profile "stand") of the same policy.
Usage: python standcmp.py <robot log base> <sim stand tag> [t0 t1 of the robot stretch, s from log start]
Prints per joint (FL FR RL RR x roll hip knee): target, measured angle, gap (target - measured) [deg], and the
spread over time / robots; body tilt from gravity; joint speed rms; time course of the roll gap in a stretch."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import cheondung_paths as cp
D = np.degrees; LEG = ['FL', 'FR', 'RL', 'RR']; JN = ['roll', 'hip', 'knee']
base, tag = sys.argv[1], sys.argv[2]
r = np.load(f'{cp.ROBOT_LOGS}/{base}.npz', allow_pickle=True)
t = r['t'] - r['t'][0]; zero = np.abs(r['cmd']).max(1) < 0.02
age = np.zeros(len(t)); 
for k in range(1, len(t)):
    age[k] = age[k - 1] + 0.02 if zero[k] else 0
moved = np.maximum.accumulate(~zero)
mk = (age >= 3.0) & moved & (r['mode'] == 0)
if len(sys.argv) > 4:
    mk &= (t >= float(sys.argv[3])) & (t < float(sys.argv[4]))
s = np.load(f'{cp.ISAACLAB}/scripts/sim_log_{tag}.npz'); ts = s['t']
ms = (ts >= 20.0)
qs = s['q_enc'] if 'q_enc' in s.files else s['q']
def tilt(g):
    return D(np.arcsin(np.clip(g[..., 1], -1, 1))), D(np.arcsin(np.clip(-g[..., 0], -1, 1)))
print(f'robot {base}: {mk.sum() * 0.02:.0f} s of standing (>= 3 s into a stop, after walking) | sim {tag}: {ms.sum() * 0.02:.0f} s x {qs.shape[1]} robots')
for j in range(3):
    c = [3 * l + j for l in range(4)]
    print(f'--- {JN[j]}  [deg]  FL FR RL RR')
    for lab, R, S in (('target', r['tgt'], s['tgt']), ('measured', r['q'], qs), ('gap', r['tgt'] - r['q'], s['tgt'] - qs), ('action', r['a'] / 57.3, s['a'] / 57.3)):
        a = D(R[mk][:, c]); b = D(S[ms][:, :, c])
        print(f'  {lab:9s} robot ' + ' '.join(f'{x:6.1f}' for x in a.mean(0)) + '  (sd ' + ' '.join(f'{x:4.1f}' for x in a.std(0)) + ')'
              + ' | sim ' + ' '.join(f'{x:6.1f}' for x in b.mean((0, 1))) + '  (sd robots ' + ' '.join(f'{x:4.1f}' for x in b.mean(0).std(0)) + ')')
ro, pi = tilt(r['g'][mk]); rs, ps = tilt(s['g'][ms])
print(f'body roll / pitch [deg]: robot {ro.mean():+.1f} / {pi.mean():+.1f} | sim {rs.mean():+.1f} / {ps.mean():+.1f}')
print(f'joint speed rms [rad/s]: robot {np.sqrt((r["qd"][mk] ** 2).mean()):.2f} | sim {np.sqrt((s["qd"][ms] ** 2).mean()):.2f};'
      f'  roll only: robot {np.sqrt((r["qd"][mk][:, [0, 3, 6, 9]] ** 2).mean()):.2f} | sim {np.sqrt((s["qd"][ms][:, :, [0, 3, 6, 9]] ** 2).mean()):.2f}')
print(f'gyro rms [rad/s]: robot {np.sqrt((r["w"][mk] ** 2).mean()):.2f} | sim {np.sqrt((s["w"][ms] ** 2).mean()):.2f}')
if 'contact' in s.files:
    print(f'sim: any foot in the air {(~(s["contact"][ms] > 0.5)).any(-1).mean() * 100:.1f} % of the time')
