#!/usr/bin/env python3
"""Winding resistance and temperature estimate of one motor at standstill (KJ's idea of 2026-12-12), with the current
sensor on the battery line (rl_bat_ina228.py). NOT tried on the robot yet. RUN IT ONLY ON KJ'S WORD: the motor twitches
and its joint goes limp for a few seconds -> robot lying down or hanging, legs free, quad.service stopped.

How: the drive's own motor calibration (axis state 4) puts a direct current of calibration_current (5 A in the stored
settings of this robot) through the standing motor for about 3 s; the rotor only snaps to the nearest pole (at most half
an electrical turn = 26 deg at the motor with 7 pole pairs, below 1 deg at a roll joint with 36:1), after that the
current makes no torque. The electrical power is
1.5 * R * I^2 = V * dI, dI = total battery current during the test minus before / after.
    R = V * dI / (1.5 * I^2)        T = T0 + (R / R0 - 1) / 0.00393
R includes the losses of the drive, so only the change against the cold value R0 of the SAME motor counts.
At 5 A and 0.21 ohm dI is about 0.32 A and 10 deg C change it by 12 mA: average several tests (--n).

Usage (on the Pi):
  python3 motor_r_check.py 0x018 --go --cold 21     cold motor at 21 deg C: stores its R0 in motor_r0.json
  python3 motor_r_check.py 0x018 --go               later: resistance and temperature
  python3 motor_r_check.py --noise 60               no motor: how quiet is the total current right now
  python3 motor_r_check.py --selftest               no hardware
Side effect: the drive uses the resistance it has just measured until its next power-off. Switch the robot off and on
before walking. Nothing is saved in the drive."""

import argparse
import json
import os
import statistics as st
import struct
import subprocess
import sys
import time

I_CAL = 5.0                     # A, axis0.motor.config.calibration_current (config/backups, all saved drives)
ALPHA_CU = 0.00393
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'motor_r0.json')
NODES = [*range(0x010, 0x018), 0x018, 0x019, 0x020, 0x021]
BASE_S = 3.0                    # quiet time measured before and after [s]
MAX_S = 8.0                     # a test still running after this is stopped


def plateau(rows, base):
    """(dI, V, seconds) of the current step: samples above half of the largest rise, without 0.3 s at both ends.
    rows: (t, V, A) during the test; base: mean current without it."""
    if len(rows) < 20:
        return None
    d = [r[2] - base for r in rows]
    top = sorted(d)[int(len(d) * 0.7)]
    if top < 0.08:
        return None
    best, k0 = (0, 0), None
    for k, x in enumerate(d + [0.0]):                       # longest stretch above half
        if x > 0.5 * top:
            k0 = k if k0 is None else k0
        elif k0 is not None:
            if k - k0 > best[1] - best[0]:
                best = (k0, k)
            k0 = None
    seg = [r for r in rows[best[0]:best[1]] if rows[best[0]][0] + 0.5 <= r[0] <= rows[best[1] - 1][0] - 0.3]
    if len(seg) < 20:
        return None
    return st.fmean(r[2] for r in seg) - base, st.fmean(r[1] for r in seg), seg[-1][0] - seg[0][0]


def resistance(di, v, i_cal=I_CAL):
    return v * di / (1.5 * i_cal ** 2)


def temperature(r, r0, t0):
    return t0 + (r / r0 - 1.0) / ALPHA_CU


def sample(dev, sec, stop=None):
    rows, t0 = [], time.monotonic()
    while time.monotonic() - t0 < sec:
        try:
            rows.append((time.monotonic(), dev.vbus(), dev.current()))
        except OSError:
            pass
        if stop is not None and stop():
            break
        time.sleep(0.02)
    return rows


class Drive:
    def __init__(self, node):
        import can
        self.can, self.node = can, node
        self.bus = can.interface.Bus(channel='can1', interface='socketcan')
        self.bus.set_filters([{'can_id': (node << 5) | 1, 'can_mask': 0x7FF, 'extended': False}])

    def send(self, cmd, data):
        self.bus.send(self.can.Message(arbitration_id=(self.node << 5) | cmd, data=list(data), is_extended_id=False))

    def state(self, wait=0.0):
        """Newest heartbeat (axis error, state) or None."""
        out, dl = None, time.monotonic() + wait
        while True:
            g = self.bus.recv(0.0 if out or wait == 0.0 else max(0.0, dl - time.monotonic()))
            if g is None:
                return out
            if len(g.data) >= 5:
                out = struct.unpack('<IB', bytes(g.data[:5]))

    def request(self, state):
        self.send(0x007, struct.pack('<I', state))

    def damp(self):
        """Closed loop again, velocity control at 0 (the damping mode the controller leaves behind)."""
        self.send(0x00D, struct.pack('<ff', 0.0, 0.0))
        self.send(0x00B, struct.pack('<II', 2, 1))
        self.request(8)


def one_test(drv, dev):
    before = sample(dev, BASE_S)
    seen = {'cal': False, 'end': None, 'last': None}

    def done():
        s = drv.state()
        if s is not None:
            seen['last'] = s
            seen['cal'] = seen['cal'] or s[1] == 4
            if seen['cal'] and s[1] != 4:
                seen['end'] = s
        return seen['end'] is not None
    drv.request(4)
    rows = sample(dev, MAX_S, done)
    if seen['end'] is None:
        drv.request(1)
        return None, f'the drive did not run the test (last state {seen["last"]})'
    if seen['end'][0]:
        return None, f'drive error 0x{seen["end"][0]:X} after the test'
    time.sleep(0.3)
    after = sample(dev, BASE_S)
    b0, b1 = st.fmean(r[2] for r in before), st.fmean(r[2] for r in after)
    p = plateau(rows, 0.5 * (b0 + b1))
    if p is None:
        return None, 'no clear current step seen'
    return (resistance(p[0], p[1]), p[0], p[1], p[2], b1 - b0), ''


def run(node, n, cold, i_cal):
    if subprocess.run(['systemctl', 'is-active', 'quad.service'], capture_output=True, text=True).stdout.strip() == 'active' \
            or subprocess.run(['pgrep', '-f', 'can_do_rl'], capture_output=True).returncode == 0:
        sys.exit('the walking program is running: stop it first')
    import rl_bat_ina228 as rb
    dev, _, _ = rb.find_device()
    if dev is None:
        sys.exit('no current sensor')
    dev.configure()
    time.sleep(0.1)
    drv = Drive(node)
    s = drv.state(0.5)
    if s is None or s[0]:
        sys.exit(f'node 0x{node:03X}: ' + ('no heartbeat' if s is None else f'axis error 0x{s[0]:X}') + ', nothing sent')
    drv.request(1)
    time.sleep(1.0)
    res = []
    try:
        for k in range(n):
            r, why = one_test(drv, dev)
            if r is None:
                print(f'  {k + 1}/{n}: {why}')
                break
            res.append(r[0] * (I_CAL / i_cal) ** 2)
            print(f'  {k + 1}/{n}: R {res[-1]:.4f} ohm   dI {r[1]:.3f} A at {r[2]:.2f} V over {r[3]:.1f} s, rest changed by {r[4] * 1000:+.0f} mA')
    finally:
        s = drv.state(0.5)
        if s is not None and not s[0]:
            drv.damp()
            time.sleep(0.3)
        print('  drive after the test:', drv.state(0.5), '(axis error, state; 8 = closed loop)')
    if not res:
        return
    r, sd = st.median(res), (st.stdev(res) / len(res) ** 0.5 if len(res) > 1 else float('nan'))
    print(f'0x{node:03X}: R {r:.4f} +- {sd:.4f} ohm')
    try:
        with open(FILE) as f:
            ref = json.load(f)
    except (OSError, ValueError):
        ref = {}
    key = f'0x{node:03X}'
    if cold is not None:
        ref[key] = {'r': r, 't': cold}
        with open(FILE, 'w') as f:
            json.dump(ref, f, indent=1)
        print(f'stored as the cold value at {cold:.0f} deg C')
    elif key in ref:
        print(f'winding about {temperature(r, ref[key]["r"], ref[key]["t"]):.0f} deg C (+- {sd / r / ALPHA_CU:.0f}, cold {ref[key]["r"]:.4f} ohm at {ref[key]["t"]:.0f})')
    else:
        print('no cold value of this motor yet: run once cold with --cold <deg C>')
    print('switch the robot off and on before walking')


def noise(sec):
    import rl_bat_ina228 as rb
    dev, _, _ = rb.find_device()
    if dev is None:
        sys.exit('no current sensor')
    if not dev.config_ok():
        dev.configure()
        time.sleep(0.1)
    rows = sample(dev, sec)
    t0, bins = rows[0][0], {}
    for r in rows:
        bins.setdefault(int((r[0] - t0) / BASE_S), []).append(r[2])
    m = [st.fmean(x) for k, x in sorted(bins.items()) if len(x) > 50]
    d = [m[k + 1] - 0.5 * (m[k] + m[k + 2]) for k in range(len(m) - 2)]        # what one test would see without a motor
    e = st.pstdev(d) if len(d) > 1 else float('nan')
    k = 0.0393 * resistance_step()                                   # A per 10 deg C
    print(f'mean {st.fmean(r[2] for r in rows):.3f} A at {rows[-1][1]:.2f} V')
    if len(d) > 1:
        print(f'error of one 3 s test {e * 1000:.1f} mA = {e / k * 10:.0f} deg C (10 deg C change dI by {k * 1000:.0f} mA at {I_CAL:.0f} A)')
    else:
        print('too short for the error of one test: use --noise 30 or more')


def resistance_step(r=0.21, v=24.0):
    return 1.5 * r * I_CAL ** 2 / v


def selftest():
    import random
    random.seed(2)
    ok = True
    for r_true in (0.21, 0.25):
        rows, t = [], 0.0
        while t < 4.2:
            on = 0.2 < t < 3.25
            di = 1.5 * r_true * I_CAL ** 2 / 24.0 if on else (0.5 if 3.3 < t < 3.36 else 0.0)
            rows.append((t, 24.0, round((1.1 + di + random.gauss(0, 0.03)) / 0.00625) * 0.00625))
            t += 0.022
        p = plateau(rows, 1.1)
        r = resistance(p[0], p[1])
        print(f'  R {r_true} -> {r:.4f} ohm over {p[2]:.1f} s')
        ok = ok and abs(r - r_true) < 0.006 and 1.8 < p[2] < 2.6
    ok = ok and plateau([(0.02 * k, 24.0, 1.1 + random.gauss(0, 0.03)) for k in range(200)], 1.1) is None
    ok = ok and abs(temperature(0.21 * 1.0786, 0.21, 20.0) - 40.0) < 1e-6
    print('self-test', 'PASSED' if ok else 'FAILED')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('node', nargs='?', type=lambda s: int(s, 0))
    ap.add_argument('--go', action='store_true', help='really energize the motor')
    ap.add_argument('--cold', type=float, default=None)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--ical', type=float, default=I_CAL)
    ap.add_argument('--noise', type=float, default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.noise is not None:
        noise(a.noise)
    elif a.node not in NODES:
        sys.exit('node missing or unknown, e.g. 0x018')
    elif not a.go:
        sys.exit('this energizes the motor and lets its joint go limp: add --go (only with KJ at the robot)')
    else:
        run(a.node, max(1, min(10, a.n)), a.cold, a.ical)
