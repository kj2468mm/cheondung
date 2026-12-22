"""Guided hand tests of the H30 IMU with PASS / FAIL (schedule items 2-2, 2-6 .. 2-9). No CAN, no motors; nothing is
written to the sensor. The reader is rl_imu_h30.H30Reader, the class the controller will use.

    python3 imu_h30_steps.py desk               # unit on the table, USB to the Pi: tilt turn faces shake replug
    python3 imu_h30_steps.py robot              # unit mounted, drives without torque, robot moved by hand: tilt watch
    python3 imu_h30_steps.py tilt turn          # any steps in any order
    python3 imu_h30_steps.py watch --secs 60 --name motors_off
    python3 imu_h30_steps.py watch --secs 60 --name motors_on --ref motors_off      # same place, drives powered
    python3 imu_h30_steps.py --selftest         # made-up sensor, no hardware

Every step tells what to do and goes on by itself when it sees the motion finished (no key needed); a step gives up
after its time limit. Directions are those of the robot body: nose = the robot's front; for the bare unit on the table
nose = the x arrow on the case, label up.
  tilt    still 2 s, nose down 30-45 deg, level, right side down 30-45 deg, level
          -> attitude, accelerometer and gyro signs agree; H30_QUAT_CONJ, H30_WORLD_Z_UP, H30_MOUNT_R are right
  turn    turn left by 90 deg on the flat against an edge, then back -> heading scale and sign
  faces   put the bare unit on its six faces in any order -> accelerometer offset and scale
  shake   shake hard by hand for a few seconds, put it back -> time until the attitude is right again
  replug  pull the USB plug, plug it in again -> data loss is seen, the reader comes back by itself
  watch   nothing moves -> link errors, age of the data at 50 Hz, noise, drift
Raw data and results go to logs/h30_<step>_<time>.npz, the watch results also to logs/h30_watch_<name>.json.
Limits (LIM) are first choices, not numbers from the data sheet.
"""

import argparse
import gc
import json
import math as m
import os
import subprocess
import sys
import time as t

import numpy as np

import rl_imu_h30 as h
from imu_h30_test import CAND, angle_deg, pct, suggest_mount

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, 'logs')
DESK, ROBOT = ('tilt', 'turn', 'faces', 'shake', 'replug'), ('tilt', 'watch')
LIM = dict(att_acc=2.0,         # attitude against the accelerometer while held still [deg]
           gyro_grav=3.0,       # gravity carried along by the gyro against the accelerometer [deg]
           cross=12.0,          # roll while pitching and the other way round [deg] (hand accuracy)
           turn=4.0,            # 90 deg turn [deg] (hand accuracy)
           turn_gyro=1.0,       # attitude against integrated gyro over the turn [deg]
           back=1.5,            # heading after turning back [deg]
           off=0.05, scale=0.02,    # accelerometer offset [g], scale error
           settle=2.0, settle_deg=1.0,      # after shaking: within settle_deg after this time [s]
           back_s=3.0,          # replug: data back after the port is there again [s]
           age=20.0,            # watch: age of the newest frame at the 50 Hz ticks [ms]
           yaw_ref=1.0)         # watch --ref: change of the heading drift [deg/min]
STILL_FLAT, STILL_HAND = 2.0, 8.0       # largest gyro reading of a still unit: lying / held in the hand [deg/s]


# ---------------------------------------------------------------- numbers from rows (time, acc, gyr, ang, raw acc, quat)
def mean(rows, i):
    return [sum(r[i][k] for r in rows) / len(rows) for k in range(len(rows[0][i]))]


def grav(ang):
    """Gravity in the body frame from roll, pitch [deg] (same formula as rl_io.gravity_from_euler)."""
    r, p = ang[0] / h.R2D, ang[1] / h.R2D
    return [m.sin(p), -m.sin(r) * m.cos(p), -m.cos(r) * m.cos(p)]


def grav_mean(rows):
    return np.mean([grav(r[3]) for r in rows], 0)


def acc_gap(rows):
    """Angle [deg] between gravity of the attitude and of the accelerometer, both averaged."""
    return angle_deg(grav_mean(rows), [-x for x in mean(rows, 1)])


def gyro_gravity(rows):
    """Carry gravity of the first rows along with the gyro; angle [deg] to the accelerometer at the end."""
    g = np.array([-x for x in mean(rows[:40], 1)])
    g /= np.linalg.norm(g)
    for a, b in zip(rows[20:], rows[21:]):
        w = (np.array(a[2]) + np.array(b[2])) / 2 / h.R2D * (b[0] - a[0])
        n = np.linalg.norm(w)
        if n > 1e-9:                    # rotate g by -w (the body turns, gravity stays)
            k = w / n
            g = g * m.cos(n) - np.cross(k, g) * m.sin(n) + k * (k @ g) * (1 - m.cos(n))
    return angle_deg(g, [-x for x in mean(rows[-40:], 1)])


def acc_fit(v):
    """Offset [g] and scale of the three axes from six poses (n, 3): |(v - offset) / scale| = 1 in every pose, so the
    faces need not be exactly level."""
    x = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    for _ in range(20):
        u = (v - x[:3]) / x[3:]
        j = np.hstack([-2 * u / x[3:], -2 * u * u / x[3:]])
        x = x - np.linalg.lstsq(j, (u * u).sum(1) - 1.0, rcond=None)[0]
    return [float(a) for a in x[:3]], [float(a) for a in x[3:]]


def yaw_att(rows):
    """Heading change [deg] over the rows, without the 360 deg jumps."""
    y = np.unwrap(np.radians([r[3][2] for r in rows]))
    return float(np.degrees(y[-1] - y[0]))


def yaw_gyro(rows, bias):
    z = np.array([r[2][2] for r in rows]) - bias[2]
    tt = np.array([r[0] for r in rows])
    return float(((z[1:] + z[:-1]) / 2 * np.diff(tt)).sum())


# ---------------------------------------------------------------- the steps
class Rec(h.H30Reader):
    """The real reader that also keeps every frame: (time, acc, gyr, ang, raw acc, quaternion)."""

    def __init__(self, **kw):
        self.rows = []
        super().__init__(**kw)

    def handle(self, f, now):
        super().handle(f, now)
        if h.ID_ACC in f and h.ID_GYR in f and h.ID_QUAT in f and self.cnt[h.K_ACC]:
            self.rows.append((now, tuple(self.acc), tuple(self.gyr), tuple(self.ang), f[h.ID_ACC], f[h.ID_QUAT]))


class Clock:
    now = staticmethod(t.monotonic)
    sleep = staticmethod(t.sleep)


class GaveUp(Exception):
    pass


class Bench:
    def __init__(self, rd, clock=Clock, find_port=h.find_port):
        self.rd, self.ck, self.find_port = rd, clock, find_port
        self.notes, self.fails = {}, []

    def say(self, txt):
        print(f'  >> {txt}', flush=True)

    def judge(self, name, good, txt):
        print(f'     {"ok  " if good else "FAIL"} {name}: {txt}', flush=True)
        if not good:
            self.fails.append(name)

    def since(self, t0, t1=None):
        rows, i = self.rd.rows, len(self.rd.rows)
        while i > 0 and rows[i - 1][0] >= t0:
            i -= 1
        out = rows[i:]
        return out if t1 is None else [r for r in out if r[0] <= t1]

    def wait(self, cond, limit, what):
        """Poll cond() every 20 ms. Returns its first true value; GaveUp after limit seconds."""
        end, told = self.ck.now() + limit, self.ck.now() + 5.0
        while True:
            got = cond()
            if got:
                return got
            now = self.ck.now()
            if now > end:
                raise GaveUp(f'no "{what}" within {limit:.0f} s')
            if now > told:
                told = now + 5.0
                _, _, ang, _ = self.rd.snapshot()
                print(f'     waiting for: {what}   (roll {ang[0]:.0f} pitch {ang[1]:.0f} yaw {ang[2]:.0f} deg, '
                      f'{end - now:.0f} s left)', flush=True)
            self.ck.sleep(0.02)

    def still(self, secs, lim):
        """The rows of the last secs when nothing moved in them, else None."""
        now = self.ck.now()
        rows = self.since(now - secs)
        if len(rows) < 100 * secs or now - rows[-1][0] > 0.1:
            return None
        return rows if max(abs(x) for r in rows for x in r[2]) < lim else None

    def hold(self, what, test=lambda rows: True, secs=1.5, lim=STILL_HAND, limit=60.0):
        def cond():
            rows = self.still(secs, lim)
            return rows if rows and test(rows) else None
        return self.wait(cond, limit, what)

    def tilt(self):
        self.say('stand it LEVEL (robot: on its feet or a flat block) and leave it still')
        a = self.hold('level and still', secs=2.0, limit=90.0)
        up0 = mean(a, 4)

        def leave(rows):
            return angle_deg(mean(rows, 4), up0) > 25.0

        def level(rows):
            return angle_deg(mean(rows, 4), up0) < 8.0
        self.say('tilt it NOSE DOWN by 30-45 deg and hold')
        b = self.hold('nose down, held', leave)
        self.say('good. Back to level')
        c = self.hold('level', level)
        self.say('tilt it RIGHT SIDE DOWN by 30-45 deg and hold')
        d = self.hold('right side down, held', leave)
        self.say('good. Back to level')
        self.hold('level', level)
        if angle_deg(mean(b, 4), mean(d, 4)) < 20.0:
            raise GaveUp('both tilts went the same way')

        sgn = self.rd.acc_sign
        off0 = angle_deg(mean(a, 1), (0, 0, 1))
        self.judge('level', off0 < 5.0, f'up axis {off0:.1f} deg away from body z')
        rp = [[float(np.mean([r[3][i] for r in x])) for i in (0, 1)] for x in (b, d)]
        self.judge('nose down', rp[0][1] > 15.0 and abs(rp[0][0]) < LIM['cross'],
                   f'pitch {rp[0][1]:+.1f} (must be +), roll {rp[0][0]:+.1f} deg')
        self.judge('right side down', rp[1][0] > 15.0 and abs(rp[1][1]) < LIM['cross'],
                   f'roll {rp[1][0]:+.1f} (must be +), pitch {rp[1][1]:+.1f} deg')
        err = [max(angle_deg([-sgn * v for v in mean(x, 4)], h.gravity_sensor(mean(x, 5), *cd)) for x in (b, d))
               for cd in CAND]
        k, cur = int(np.argmin(err)), CAND.index((h.H30_QUAT_CONJ, h.H30_WORLD_Z_UP))
        self.judge('attitude = accelerometer', k == cur and err[cur] < LIM['att_acc'],
                   f'{err[cur]:.1f} deg with the present settings; best is H30_QUAT_CONJ = {CAND[k][0]}, '
                   f'H30_WORLD_Z_UP = {CAND[k][1]} ({err[k]:.1f} deg)')
        worst = max(gyro_gravity(self.since(p[-40][0], q[-1][0])) for p, q in ((a, b), (c, d)))
        self.judge('gyro = accelerometer', worst < LIM['gyro_grav'],
                   f'gravity carried along by the gyro is {worst:.1f} deg off after a tilt')
        got = suggest_mount([r[4] for r in a[-200:]] + [r[4] for r in b], sgn)
        if got is None or got[2] > 0.35:
            self.judge('mounting', False, 'the nose-down tilt was not straight, repeat the step')
        else:
            right = h.mat_vec(got[1], [-sgn * v for v in mean(d, 4)])[1] < 0      # gravity must lean to body -y
            same = got[1] == tuple(tuple(float(v) for v in row) for row in self.rd.mount_r)
            self.judge('mounting', same and right, 'H30_MOUNT_R is right' if same and right else
                       f'set H30_MOUNT_R = {got[1]} in rl_imu_h30.py and repeat' if right else
                       'the two tilts contradict each other: was it really NOSE down, then RIGHT side down?')
            self.notes['mount_r'] = got[1]
        self.notes.update(rp_nose=rp[0], rp_right=rp[1], att_acc=err[cur], gyro_grav=worst)

    def turn(self):
        self.say('put it flat against a straight edge and leave it still')
        a = self.hold('flat and still', secs=2.0, lim=STILL_FLAT, limit=90.0)
        t0, bias = a[-1][0], np.mean([r[2] for r in a], 0)

        def turned():
            return abs(yaw_gyro(self.since(t0), bias))
        self.say('turn it LEFT by 90 deg (seen from above), flat on the table, against the edge, and let go')
        b = self.hold('turned and still', lambda rows: turned() > 60.0, lim=STILL_FLAT)
        ya = yaw_att(self.since(t0, b[-1][0]))
        yg = yaw_gyro(self.since(t0, b[-1][0]), bias)
        self.say('good. Turn it back to where it was')
        c = self.hold('turned back and still', lambda rows: turned() < 30.0, lim=STILL_FLAT)
        yb = yaw_att(self.since(t0, c[-1][0]))
        self.judge('heading change', abs(ya - 90.0) < LIM['turn'], f'{ya:+.1f} deg (must be +90, left = +)')
        self.judge('heading = gyro', abs(ya - yg) < LIM['turn_gyro'], f'gyro alone gives {yg:+.1f} deg')
        self.judge('back at the start', abs(yb) < LIM['back'], f'{yb:+.2f} deg left')
        self.notes.update(yaw=ya, yaw_gyro=yg, yaw_back=yb)

    def faces(self):
        self.say('put the bare unit on each of its six faces, about 2 s each, in any order (against a block if it tips)')
        got, end = {}, self.ck.now() + 240.0

        def new(rows):
            v = mean(rows, 4)
            k = int(np.argmax(np.abs(v)))
            return (angle_deg([abs(x) for x in v], [float(i == k) for i in range(3)]) < 20.0
                    and (k, v[k] > 0) not in got)
        while len(got) < 6:
            rows = self.hold('the next face', new, limit=max(1.0, end - self.ck.now()))
            v = np.array(mean(rows, 4)) / self.rd.acc_div
            k = int(np.argmax(np.abs(v)))
            got[(k, bool(v[k] > 0))] = v
            left = ' '.join('+-'[not p] + 'xyz'[i] for i in range(3) for p in (True, False) if (i, p) not in got)
            print(f'     {"+-"[int(v[k] < 0)]}{"xyz"[k]} up: {v[k]:+.3f} g, |acc| {np.linalg.norm(v):.3f} g, attitude - '
                  f'accelerometer {acc_gap(rows):.1f} deg; still missing: {left or "none"}', flush=True)
        offs, scales = acc_fit(np.array(list(got.values())))
        for k, (off, sc) in enumerate(zip(offs, scales)):
            self.judge('xyz'[k] + ' axis', abs(off) < LIM['off'] and abs(sc - 1.0) < LIM['scale'],
                       f'offset {off * 1000:+.0f} mg, scale {sc:.4f}')
            self.notes['acc_' + 'xyz'[k]] = (off, sc)

    def shake(self):
        self.say('put it down flat and leave it still')
        a = self.hold('still', secs=2.0, lim=STILL_FLAT, limit=90.0)
        self.say('SHAKE it hard by hand for 3-5 s, then put it back on the same spot and let go')
        self.wait(lambda: any(max(abs(x) for x in r[2]) > 150.0 for r in self.since(self.ck.now() - 0.5)), 60.0, 'shaking')
        rest = self.hold('lying still', secs=5.0, lim=STILL_FLAT)
        t1 = rest[0][0]                         # start of the rest = put down
        self.say('good. Leave it alone for 5 more seconds')
        self.ck.sleep(5.0)
        tail = self.since(t1)
        fin = [-x for x in mean(tail[-200:], 1)]
        gap = [(r[0] - t1, angle_deg(grav(r[3]), fin)) for r in tail]
        late = [x for x, e in gap if e > LIM['settle_deg']]
        hit = self.since(a[-1][0], t1)
        gmax, amax = (max(abs(x) for r in hit for x in r[i]) for i in (2, 1))
        need = late[-1] if late else 0.0
        self.judge('attitude back', need < LIM['settle'],
                   f'{gap[0][1]:.2f} deg off when put down, within {LIM["settle_deg"]:.0f} deg after {need:.1f} s, '
                   f'{gap[-1][1]:.2f} deg after {gap[-1][0]:.0f} s')
        print(f'     largest values while shaking: {gmax:.0f} deg/s, {amax:.1f} g (ranges of the unit: 2000 deg/s, 16 g)')
        self.notes.update(put_down=gap[0][1], settle_s=need, gyro_max=gmax, acc_max=amax)

    def replug(self):
        self.hold('data', secs=1.0, lim=1e9)
        self.say('PULL the USB plug of the IMU')
        self.wait(lambda: not self.rd.ok(0.1), 60.0, 'data lost')
        self.judge('loss seen', True, f'data counted as lost {(self.ck.now() - self.rd.t) * 1000:.0f} ms after the last frame')
        self.wait(lambda: self.find_port() is None, 10.0, 'port gone')
        self.say('good. Wait 3 s, then plug it in again (same or other port) and keep it still')
        port = self.wait(self.find_port, 60.0, 'port back')
        t1 = self.ck.now()
        self.wait(self.rd.ok, 15.0, 'data back')
        dt = self.ck.now() - t1
        self.ck.sleep(3.0)
        rows = self.since(self.ck.now() - 1.0)
        self.judge('data back by itself', dt < LIM['back_s'] and self.rd.ok(0.1) and len(rows) > 150,
                   f'{dt:.1f} s after the port was there ({port}), {len(rows)} frames in the last second')
        e = acc_gap(rows) if rows else float('nan')
        self.judge('attitude after the restart', e < LIM['att_acc'], f'{e:.1f} deg from the accelerometer')
        print('     the heading starts again at 0 after a power loss (no magnetometer): normal')
        self.notes.update(back_s=dt, port=port)

    def watch(self, secs=60.0, name='still', ref=None):
        self.say(f'do not touch it for {secs:.0f} s')
        self.hold('still', secs=1.0)
        p, rd = self.rd.parser, self.rd
        bad0, lost0, n0, t0 = p.n_bad, rd.n_lost, rd.n_open, self.ck.now()
        ages = []
        while self.ck.now() - t0 < secs:
            self.ck.sleep(0.02)
            ages.append((self.ck.now() - rd.t) * 1000.0)
        rows = self.since(t0)
        if len(rows) < 100:
            raise GaveUp('the data stopped')
        span = rows[-1][0] - rows[0][0]
        gyr, acc = np.array([r[2] for r in rows]), np.array([r[1] for r in rows])
        n = min(400, len(rows) // 3)
        r = dict(hz=(len(rows) - 1) / span, bad=p.n_bad - bad0, lost=rd.n_lost - lost0, opens=rd.n_open - n0,
                 age_p99=pct(ages, 0.99), age_max=max(ages), gyro_std=gyr.std(0).tolist(), gyro_mean=gyr.mean(0).tolist(),
                 acc_std=(acc.std(0) * 1000).tolist(), yaw_min=yaw_att(rows) / span * 60.0, att_acc=acc_gap(rows),
                 tilt=angle_deg(grav_mean(rows[:n]), grav_mean(rows[-n:])), moved=float(np.abs(gyr).max()))
        self.judge('link', r['bad'] == 0 and r['lost'] == 0 and r['opens'] == 0,
                   f'{r["hz"]:.1f} Hz, checksum errors {r["bad"]}, lost frames {r["lost"]}, port reopened {r["opens"]} times')
        self.judge('fresh data at 50 Hz', r['age_max'] < LIM['age'], f'age p99 {r["age_p99"]:.1f} / max {r["age_max"]:.1f} ms')
        self.judge('attitude = accelerometer', r['att_acc'] < LIM['att_acc'], f'{r["att_acc"]:.2f} deg')

        def fmt(v, d):
            return ' '.join(f'{x:.{d}f}' for x in v)
        print(f'     gyro noise {fmt(r["gyro_std"], 3)} deg/s, mean {fmt(r["gyro_mean"], 3)} deg/s; accelerometer noise '
              f'{fmt(r["acc_std"], 1)} mg\n     heading drift {r["yaw_min"]:+.2f} deg/min, roll / pitch change {r["tilt"]:.2f} deg'
              + ('' if r['moved'] < 5.0 else f'   !! it MOVED ({r["moved"]:.0f} deg/s): drift and noise are not valid'))
        os.makedirs(LOGS, exist_ok=True)
        if ref:
            path = os.path.join(LOGS, f'h30_watch_{ref}.json')
            if os.path.exists(path):
                with open(path) as fh:
                    o = json.load(fh)
                self.judge(f'against {ref}', abs(r['yaw_min'] - o['yaw_min']) < LIM['yaw_ref'],
                           f'heading drift {o["yaw_min"]:+.2f} -> {r["yaw_min"]:+.2f} deg/min, gyro noise '
                           f'{max(o["gyro_std"]):.3f} -> {max(r["gyro_std"]):.3f} deg/s, accelerometer noise '
                           f'{max(o["acc_std"]):.1f} -> {max(r["acc_std"]):.1f} mg')
            else:
                self.judge(f'against {ref}', False, f'no such earlier result ({path})')
        with open(os.path.join(LOGS, f'h30_watch_{name}.json'), 'w') as fh:
            json.dump(r, fh)
        self.notes.update(r)


def save(step, bench, res):
    os.makedirs(LOGS, exist_ok=True)
    rows = list(bench.rd.rows)
    base = os.path.join(LOGS, f'h30_{step}_' + t.strftime('%Y%m%d_%H%M%S'))
    path, i = base + '.npz', 2
    while os.path.exists(path):
        path, i = f'{base}_r{i}.npz', i + 1
    keys = ('t', 'acc_g', 'gyr_dps', 'ang_deg', 'raw_acc', 'quat')
    np.savez(path, result=json.dumps(dict(step=step, result=res, fails=bench.fails, notes=bench.notes), default=str),
             **{k: np.array([r[j] for r in rows], float) for j, k in enumerate(keys)})
    return path


def run(steps, bench, kw, store=True):
    """Returns {step: 'PASS' / 'FAIL' / 'NOT DONE'}."""
    out = {}
    for step in steps:
        print(f'\n== {step} ==', flush=True)
        bench.notes, bench.fails = {}, []
        bench.rd.rows = []
        try:
            getattr(bench, step)(**(kw if step == 'watch' else {}))
            out[step] = 'FAIL' if bench.fails else 'PASS'
        except GaveUp as e:
            print(f'     not done: {e}', flush=True)
            out[step] = 'NOT DONE'
        print(f'   {step}: {out[step]}' + (f'   saved {save(step, bench, out[step])}' if store else ''), flush=True)
    print('\nresult: ' + ', '.join(f'{k} {v}' for k, v in out.items()))
    return out


def controller_uses_h30():
    """True when the running controller has the IMU port open itself (two readers would steal each other's bytes)."""
    try:
        on = subprocess.run(['systemctl', 'is-active', 'quad.service'], capture_output=True, text=True).stdout.strip()
        if on not in ('active', 'activating', 'deactivating'):
            return False
        with open(os.path.join(HERE, 'can_do_rl_f.py'), encoding='utf-8') as fh:
            return 'rl_imu_h30' in fh.read()
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description='guided H30 tests',
                                 epilog='steps: desk, robot or any of: tilt turn faces shake replug watch')
    ap.add_argument('steps', nargs='*')
    ap.add_argument('--port', default=None)
    ap.add_argument('--secs', type=float, default=60.0, help='length of the watch step')
    ap.add_argument('--name', default='still', help='name of the watch result')
    ap.add_argument('--ref', default=None, help='earlier watch result to compare with')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        import imu_h30_fake
        sys.exit(0 if imu_h30_fake.selftest() else 1)
    steps = [s for x in a.steps for s in {'desk': DESK, 'robot': ROBOT}.get(x, (x,))]
    unknown = [s for s in steps if s not in DESK + ROBOT]
    if not steps or unknown:
        ap.error('unknown step: ' + ' '.join(unknown) if unknown else 'name the steps, e.g. "desk" or "tilt"')
    if controller_uses_h30():
        print('the controller (quad.service) is running and reads the H30 itself: both would get broken data. Stop it first.')
        sys.exit(1)
    gc.disable()                # every frame is kept; the collector would hold the reader up for 70 ms and more
    rd = Rec(port=a.port)
    end = t.monotonic() + 5.0
    while not rd.ok() and t.monotonic() < end:
        t.sleep(0.05)
    if not rd.ok():
        print('no complete data from the IMU in 5 s:', rd.err or dict(rd.cnt), '- try imu_h30_test.py --scan')
        sys.exit(1)
    try:
        res = run(steps, Bench(rd), dict(secs=a.secs, name=a.name, ref=a.ref))
    except KeyboardInterrupt:
        print('\nstopped by hand')
        sys.exit(1)
    sys.exit(0 if all(v == 'PASS' for v in res.values()) else 1)


if __name__ == '__main__':
    main()
