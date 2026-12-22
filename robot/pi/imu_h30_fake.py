"""Made-up H30 for the self-test of imu_h30_steps.py: real frames through the real parser and reader, simulated time."""

import contextlib
import io
import math as m
import struct
import tempfile

import numpy as np

import imu_h30_steps as s
import rl_imu_h30 as h


def qmul(a, b):
    return np.array([a[0] * b[0] - a[1:] @ b[1:], *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))])


def axis_q(v, deg):
    v = np.array(v, float) / np.linalg.norm(v)
    return np.array([m.cos(deg / h.R2D / 2), *(v * m.sin(deg / h.R2D / 2))])


class Fake:
    """Sensor, clock and USB port. moves = (start, seconds, body axis, deg); sleep() delivers the frames of that time.

    mount: true mounting (body = mount x sensor), code_mount: what the settings say, gyro: gain of the gyro,
    conj: inverted quaternion, acc_off: offset of all axes [m/s^2], bad_after: attitude error dying out from then on,
    out: (from, to) unplugged, drift: heading drift [deg/min], lose: every n-th frame is lost."""

    def __init__(self, moves=(), mount=None, code_mount=None, gyro=1.0, conj=False, acc_off=0.0, bad_after=0.0, out=None,
                 drift=0.0, lose=0):
        self.tn, self.last, self.tid = 1000.0, 1000.0, 0
        self.moves, self.gyro, self.conj, self.acc_off = moves, gyro, conj, acc_off
        self.bad_after, self.out, self.drift, self.lose = bad_after, out, drift, lose
        self.mount = np.array(mount if mount else np.eye(3), float)
        yaw = m.degrees(m.atan2(self.mount[1, 0], self.mount[0, 0]))        # mountings turned about z only
        self.q_mount = axis_q((0, 0, 1), yaw)
        # default = sensor axes on the body axes, whatever H30_MOUNT_R says for the real robot
        self.rd = s.Rec(start=False, mount_r=code_mount or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        self.rd.ok = lambda age=0.3: all(self.tn - x < age for x in self.rd.tk.values())
        self.rng = np.random.default_rng(1)
        self.q = np.array([1.0, 0, 0, 0])
        self.port = '/dev/fake'

    def now(self):
        return self.tn

    def sleep(self, dt):
        end = self.tn + dt
        while self.last + 0.005 <= end + 1e-9:
            self.last += 0.005
            self.tn = self.last
            self.frame(self.last - 1000.0)
        self.tn = end

    def frame(self, x):
        self.port = None if self.out and self.out[0] <= x < self.out[1] else '/dev/fake'
        if self.out and self.out[0] <= x < self.out[1] + 0.6:               # 0.6 s: port there, sensor still starting
            return
        w = np.zeros(3)                                                     # body rate [deg/s]
        for a, n, ax, deg in self.moves:
            if a <= x < a + n:
                w = np.array(ax, float) * deg / n
        if np.abs(w).max() > 0:
            self.q = qmul(self.q, axis_q(w, np.linalg.norm(w) * 0.005))
        true = qmul(self.q, self.q_mount)                                   # sensor -> world
        qs = true
        if self.bad_after and x > self.bad_after:
            qs = qmul(axis_q((1, 0, 0), 8.0 * m.exp(-(x - self.bad_after) / 4.0)), qs)
        if self.drift:
            qs = qmul(axis_q((0, 0, 1), self.drift * x / 60.0), qs)
        acc = -np.array(h.gravity_sensor(true, False, True)) * h.G0 + self.acc_off + self.rng.normal(0, 0.02, 3)
        gyr = self.mount.T @ (w * self.gyro) + self.rng.normal(0, 0.05, 3)
        if self.conj:
            qs = qs * np.array([1, -1, -1, -1])
        self.tid += 1
        if self.lose and self.tid % self.lose == 0:
            return

        def i4(v):
            return struct.pack(f'<{len(v)}i', *(int(round(k * 1e6)) for k in v))
        data = h.build_frame(self.tid, [(h.ID_ACC, i4(acc)), (h.ID_GYR, i4(gyr)), (h.ID_QUAT, i4(qs))])
        for f in self.rd.parser.feed(data):
            self.rd.handle(f, self.tn)


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)              # right-handed: +Y nose down, +X right side down, +Z left
TILT = ((3, 1, Y, 35), (7, 1, Y, -35), (11, 1, X, 35), (15, 1, X, -35))
NOSE_UP = ((3, 1, Y, -35), (7, 1, Y, 35), (11, 1, X, 35), (15, 1, X, -35))
TURN = ((4, 2, Z, 90), (10, 2, Z, -90))
FACES = tuple((3 + 4 * i, 1, ax, deg) for i, (ax, deg) in enumerate(((X, 90), (X, 90), (X, 90), (X, 90), (Y, 90), (Y, 180))))
SHAKE = tuple((3 + 0.2 * i, 0.2, Y, 60 * (-1) ** i) for i in range(20))
HALF = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
QUARTER = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
CASES = [       # name, step, sensor, expected result, expected failed checks
    ('tilt right', 'tilt', dict(moves=TILT), 'PASS', []),
    ('tilt, mounted backwards, setting still identity', 'tilt', dict(moves=TILT, mount=HALF), 'FAIL',
     ['nose down', 'right side down', 'mounting']),
    ('tilt, mounted backwards, setting right', 'tilt', dict(moves=TILT, mount=HALF, code_mount=HALF), 'PASS', []),
    ('tilt, mounted a quarter turn, setting right', 'tilt', dict(moves=TILT, mount=QUARTER, code_mount=QUARTER), 'PASS', []),
    ('tilt, quaternion the other way round', 'tilt', dict(moves=TILT, conj=True), 'FAIL',
     ['nose down', 'right side down', 'attitude = accelerometer']),
    ('tilt, gyro sign wrong', 'tilt', dict(moves=TILT, gyro=-1.0), 'FAIL', ['gyro = accelerometer']),
    ('tilt, nose UP by mistake', 'tilt', dict(moves=NOSE_UP), 'FAIL', ['nose down', 'mounting']),
    ('tilt, nobody moves it', 'tilt', dict(), 'NOT DONE', []),
    ('turn right', 'turn', dict(moves=TURN), 'PASS', []),
    ('turn, gyro 5 % too small', 'turn', dict(moves=TURN, gyro=0.95), 'FAIL', ['heading = gyro']),
    ('turn to the right by mistake', 'turn', dict(moves=((4, 2, Z, -90), (10, 2, Z, 90))), 'FAIL', ['heading change']),
    ('faces', 'faces', dict(moves=FACES), 'PASS', []),
    ('faces, 0.1 g offset', 'faces', dict(moves=FACES, acc_off=0.981), 'FAIL', ['x axis', 'y axis', 'z axis']),
    ('faces, put down 6 deg crooked', 'faces', dict(moves=((2, 0.5, (1, 1, 0), 6),) + FACES), 'PASS', []),
    ('shake', 'shake', dict(moves=SHAKE), 'PASS', []),
    ('shake, attitude comes back slowly', 'shake', dict(moves=SHAKE, bad_after=7.0), 'FAIL', ['attitude back']),
    ('replug', 'replug', dict(out=(3.0, 8.0)), 'PASS', []),
    ('replug, never pulled', 'replug', dict(), 'NOT DONE', []),
    ('watch', 'watch', dict(), 'PASS', []),
    ('watch, same again', 'watch', dict(drift=0.01), 'PASS', []),
    ('watch, heading pulled away by the motors', 'watch', dict(drift=6.0), 'FAIL', ['against base']),
    ('watch, frames lost', 'watch', dict(lose=500), 'FAIL', ['link'])]


def selftest():
    s.LOGS = tempfile.mkdtemp()
    ok = True
    for name, step, kw, want, fails in CASES:
        f = Fake(**kw)
        bench = s.Bench(f.rd, f, lambda f=f: f.port)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = s.run([step], bench, dict(secs=20.0, name='x' if kw else 'base', ref='base' if kw else None))[step]
        good = res == want and (want == 'NOT DONE' or bench.fails == fails)
        if 'still identity' in name:
            good = good and f'set H30_MOUNT_R = {HALF}' in buf.getvalue()
        ok = ok and good
        print(f'  {"ok  " if good else "FAIL"} {name} -> {res} {bench.fails or ""}')
        if not good:
            print(buf.getvalue())
    print('selftest', 'PASSED' if ok else 'FAILED')
    return ok


if __name__ == '__main__':
    selftest()
