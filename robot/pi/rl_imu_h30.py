"""Wheeltec / Yesense H30 IMU on a serial port (USB-C virtual COM port or the SH1.0 UART header).

Drop-in for rl_io.ImuReader (MW-AHRS on can0): same attributes and methods (acc [g], gyr [deg/s], ang [deg],
tk / cnt with the keys 0x33 acc, 0x34 gyro, 0x35 attitude, lock, ok, snapshot, start_record, stop_record,
rec_slice). Used by can_do_rl_f.py since RL55 (2026-12-22). Run imu_h30_test.py first on a new unit.

Checked 2026-12-18 against the vendor documents (H30 user manual V2.0, Yesense YIS106 product manual 1.0, YESENSE
protocol v2.3; copies in cheondung_tools/docs/h30_vendor): the H30 is a board around the YIS106 module; default
460800 baud 8N1; USB bridge CP2102 or CH9102; sensor frame Front-Left-Up, world East-North-Up, euler order Z-Y-X;
internal sampling 200 Hz, output 1..200 Hz; factory heading mode = no reference (relative to power-on, no
magnetometer). The parser below decodes the example frame of the protocol document.

YESENSE output frame:
    0x59 0x53 | frame number (2, little endian, 1..60000) | LEN (1) | payload (LEN) | CK1 | CK2
    CK1 / CK2: over frame number, LEN, payload: ck1 += byte, ck2 += ck1 (both mod 256)
    payload = blocks of  data id (1) | length (1) | data:
        0x01 temperature   int16 x 0.01 deg C
        0x10 acceleration  3 x int32 x 1e-6 m/s^2  (unit still checked at start: m/s^2 or g)
        0x20 angular rate  3 x int32 x 1e-6 deg/s
        0x30 / 0x31 magnetic field (normalised / mGauss), not used
        0x40 euler         pitch, roll, yaw  3 x int32 x 1e-6 deg   (logged only)
        0x41 quaternion    q0..q3  4 x int32 x 1e-6
        0x51 sampling timestamp  uint32 [us]   (off by default; switched on by the output content command)
        0x52 data-ready timestamp uint32 [us]
        0x80 status        1 byte
YESENSE command frame (host -> sensor, and the sensor's answer):
    0x59 0x53 | command type (1) | op (3 bits) + payload length (13 bits), 16 bit little endian | payload | CK1 | CK2
    op 0 query, 1 write without saving, 2 write and save; answer to a write = same type and op, payload 0x00 ok /
    0xFF failed (the baud rate command has no answer). build_cmd() reproduces the byte strings of the manuals.
The reader itself never sends anything; the commands are used by imu_h30_test.py --setup / --gyrocal.

Accelerometer sign: the example frame of the protocol document shows a level unit reporting z = -9.79 m/s^2, i.e.
the sensor may report -g on the axis that points up (gravity vector) instead of +g (what an accelerometer at rest
measures, and what rl_io.ImuReader / the logs use). H30_ACC_SIGN covers it; 'auto' decides from the first samples
(the body z axis must be near vertical then, which holds for the robot at start-up and for the unit lying flat).

Output convention = the robot body frame (URDF base: x forward, y left, z up), so rl_io needs the mount 'body'
(identity vector map, roll0 0, sign +1) when this reader is used:
    acc, gyr : body axes (H30_MOUNT_R x sensor vector)
    ang      : [roll, pitch, yaw] with roll > 0 right side down, pitch > 0 nose down (what rl_io.body_rp returns),
               computed from the gravity direction of the H30 attitude solution:
               gravity_body = (sin pitch, -sin roll cos pitch, -cos roll cos pitch)
The attitude comes from the quaternion only. Two things about it are NOT known before the unit is on the table and
are settings below, checked by imu_h30_test.py against the accelerometer with the unit held tilted:
    H30_QUAT_CONJ    False: q rotates sensor -> world;  True: world -> sensor
    H30_WORLD_Z_UP   True: world z points up (ENU);  False: down (NED)
If the frames carry no quaternion the attitude stays stale and the controller refuses to start (safe).
"""

import glob
import math as m
import struct
import threading
import time as t

H30_PORTS = ('/dev/ttyH30', '/dev/serial/by-id/*CP210*', '/dev/serial/by-id/*CH910*', '/dev/serial/by-id/*1a86*',
             '/dev/ttyUSB0', '/dev/ttyACM0')        # first existing one is used ('/dev/ttyH30' = udev rule name)
H30_BAUD = 460800
# body vector = H30_MOUNT_R x sensor vector (rows = body x forward, y left, z up). Identity = the sensor axes
# printed on the case point forward / left / up. Set after mounting, from the check with imu_h30_test.py.
# KJ's robot (2026-12-21 tilt test, label up, USB-C port toward the robot's LEFT): the case is turned 90 deg about the
# vertical axis - sensor x = body right (-y), sensor y = body forward (+x), sensor z = body up.
H30_MOUNT_R = ((0.0, 1.0, 0.0),
               (-1.0, 0.0, 0.0),
               (0.0, 0.0, 1.0))
H30_QUAT_CONJ = False
H30_WORLD_Z_UP = True
H30_ACC_UNIT = 'auto'           # 'auto' (decided from the first samples), 'ms2' or 'g'
H30_ACC_SIGN = 1                # +1: the sensor reports +g on the axis pointing up at rest, -1: it reports -g,
                                # 'auto': decided from the first samples (only right when H30_MOUNT_R is right).
                                # Measured on KJ's unit 2026-12-18 (YIS106T V01.02.04, lying flat label up: z = +9.80).
# KJ 2026-12-18 (decided): the unit is mounted LABEL UP (sensor z = body up). H30_MOUNT_R is then the identity
# above if the case x axis points to the robot's front; a unit turned about the vertical axis needs the matching
# rotation about z. Either way the matrix is measured after mounting (imu_h30_test.py: robot level, then nose
# down) and the test must print "sensor axis pointing up: +z". For reference, an upside-down unit would need a
# flipped matrix (rows = body forward, left, up written in sensor axes), e.g.
#   sensor x forward, y right, z down:  ((1, 0, 0), (0, -1, 0), (0, 0, -1))
#   sensor x backward, y left, z down:  ((-1, 0, 0), (0, 1, 0), (0, 0, -1))
# imu_h30_test.py prints the matrix for the real mounting (robot level, then nose down by hand).

HDR = b'\x59\x53'
ID_TEMP, ID_ACC, ID_GYR, ID_EUL, ID_QUAT, ID_STATUS = 0x01, 0x10, 0x20, 0x40, 0x41, 0x80
ID_TS, ID_TS_DR = 0x51, 0x52                    # sampling / data-ready timestamp [us], unsigned
_VEC3 = (ID_ACC, ID_GYR, ID_EUL, 0x30, 0x31)
TID_WRAP = 60000
G0 = 9.80665
R2D = 180.0 / m.pi
K_ACC, K_GYR, K_ANG = 0x33, 0x34, 0x35          # stream keys of rl_io.ImuReader


def checksum(data):
    """YESENSE CK1, CK2 over TID + LEN + payload."""
    a = b = 0
    for x in data:
        a = (a + x) & 0xFF
        b = (b + a) & 0xFF
    return a, b


# ---- command frames (vendor documents; byte strings of the manuals are reproduced by build_cmd, see the self-test)
OP_QUERY, OP_WRITE, OP_SAVE = 0, 1, 2
CT_INFO, CT_BAUD, CT_RATE, CT_CONTENT, CT_CAL, CT_MODE = 0x00, 0x02, 0x03, 0x04, 0x05, 0x4D
RATE_CODE = {1: 1, 2: 2, 5: 3, 10: 4, 20: 5, 25: 6, 50: 7, 100: 8, 200: 9}
CONTENT_ROBOT = b'\xD8\x80'     # acceleration, angular rate, euler, quaternion + sampling timestamp
MODE_FUSION = 0x02              # sub-type of CT_MODE: 1 AHRS (magnetic heading), 2 VRU (no reference), 3 IMU only
MODE_GYRO_BIAS = 0x50           # sub-type of CT_MODE: 1 = estimate the gyro zero bias now (unit at rest)


def build_cmd(ctype, op, payload=b''):
    """Command frame bytes."""
    core = bytes((ctype,)) + struct.pack('<H', (len(payload) << 3) | (op & 7)) + bytes(payload)
    return HDR + core + bytes(checksum(core))


def find_reply(buf, ctype):
    """First valid command-format frame of type ctype in the byte string buf -> (op, payload) or None.

    Output frames in between are skipped (their checksum does not fit the command layout)."""
    i = 0
    while True:
        i = buf.find(HDR + bytes((ctype,)), i)
        if i < 0 or len(buf) < i + 7:
            return None
        word = struct.unpack_from('<H', buf, i + 3)[0]
        n = word >> 3
        end = i + 5 + n
        if n <= 64 and len(buf) >= end + 2 and tuple(buf[end:end + 2]) == checksum(buf[i + 2:end]):
            return word & 7, bytes(buf[i + 5:end])
        i += 2


def command(ser, ctype, op, payload=b'', timeout=0.8):
    """Send one command on the open pyserial port and wait for its answer.

    Returns (op, payload) of the answer or None (no answer in time; normal for the baud rate command)."""
    ser.reset_input_buffer()
    ser.write(build_cmd(ctype, op, payload))
    ser.flush()
    buf = bytearray()
    end = t.monotonic() + timeout
    while t.monotonic() < end:
        buf += ser.read(ser.in_waiting or 1)
        got = find_reply(buf, ctype)
        if got is not None:
            return got
    return None


def build_frame(tid, blocks):
    """Frame bytes from [(data id, payload bytes), ...] (for tests)."""
    body = b''.join(bytes((i, len(d))) + d for i, d in blocks)
    core = struct.pack('<HB', tid & 0xFFFF, len(body)) + body
    return HDR + core + bytes(checksum(core))


class YisParser:
    """Byte stream -> frames. feed() returns a list of dicts {'tid': n, data id: tuple of scaled values}."""

    def __init__(self):
        self.buf = bytearray()
        self.n_ok = 0
        self.n_bad = 0          # frames dropped by the checksum
        self.n_skip = 0         # bytes thrown away while looking for a header

    def feed(self, data):
        self.buf += data
        out = []
        b = self.buf
        while True:
            i = b.find(HDR)
            if i < 0:
                keep = 1 if b[-1:] == HDR[:1] else 0
                self.n_skip += len(b) - keep
                del b[:len(b) - keep]
                break
            if i:
                self.n_skip += i
                del b[:i]
            if len(b) < 5:
                break
            n = b[4]
            if len(b) < 7 + n:
                break
            if tuple(b[5 + n:7 + n]) != checksum(b[2:5 + n]):
                self.n_bad += 1
                del b[:2]       # not a frame start (or a damaged frame): search again behind this header
                continue
            out.append(self._blocks(struct.unpack_from('<H', b, 2)[0], bytes(b[5:5 + n])))
            self.n_ok += 1
            del b[:7 + n]
        return out

    @staticmethod
    def _blocks(tid, p):
        f = {'tid': tid}
        i = 0
        while i + 2 <= len(p):
            k, n = p[i], p[i + 1]
            d = p[i + 2:i + 2 + n]
            if len(d) < n:
                break
            if k in _VEC3 and n == 12:
                f[k] = tuple(x * 1e-6 for x in struct.unpack('<3i', d))
            elif k == ID_QUAT and n == 16:
                f[k] = tuple(x * 1e-6 for x in struct.unpack('<4i', d))
            elif k == ID_TEMP and n == 2:
                f[k] = (struct.unpack('<h', d)[0] * 0.01,)
            elif k == ID_STATUS and n == 1:
                f[k] = (d[0],)
            elif k in (ID_TS, ID_TS_DR) and n == 4:
                f[k] = (struct.unpack('<I', d)[0],)
            else:
                f[k] = d        # unknown block: kept raw, its length byte still lets us step over it
            i += 2 + n
        return f


def gravity_sensor(q, conj=H30_QUAT_CONJ, z_up=H30_WORLD_Z_UP):
    """Unit gravity (pointing down) in the sensor frame from the quaternion (q0 = scalar)."""
    w, x, y, z = q
    n = m.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-6:
        return None
    w, x, y, z = w / n, x / n, y / n, z / n
    if conj:
        x, y, z = -x, -y, -z
    # world z axis seen from the sensor = third row of R(sensor -> world)
    up = (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
    s = -1.0 if z_up else 1.0
    return (s * up[0], s * up[1], s * up[2])


def heading_deg(q, fwd, conj=H30_QUAT_CONJ, z_up=H30_WORLD_Z_UP):
    """Heading of the sensor-frame vector fwd in the world frame [deg], positive = turning left seen from above."""
    w, x, y, z = q
    n = m.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    if conj:
        x, y, z = -x, -y, -z
    r0 =(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y))
    r1 = (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x))
    wx = r0[0] * fwd[0] + r0[1] * fwd[1] + r0[2] * fwd[2]
    wy = r1[0] * fwd[0] + r1[1] * fwd[1] + r1[2] * fwd[2]
    yaw = m.atan2(wy, wx) * R2D
    return yaw if z_up else -yaw


def mat_vec(r, v):
    return [r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2] for i in range(3)]


def rp_from_gravity(g):
    """Body roll, pitch [deg] (roll > 0 right side down, pitch > 0 nose down) from the body-frame gravity."""
    pitch = m.asin(max(-1.0, min(1.0, g[0])))
    roll = m.atan2(-g[1], -g[2])
    return roll * R2D, pitch * R2D


def find_port(ports=H30_PORTS):
    for p in ports:
        hit = sorted(glob.glob(p))
        if hit:
            return hit[0]
    return None


class H30Reader:
    """Same interface as rl_io.ImuReader; values already in the body frame (rl_io mount 'body')."""

    mount = 'body'

    def __init__(self, port=None, baud=H30_BAUD, mount_r=H30_MOUNT_R, start=True):
        self.acc = [0.0, 0.0, 0.0]      # body frame [g]
        self.gyr = [0.0, 0.0, 0.0]      # body frame [deg/s]
        self.ang = [0.0, 0.0, 0.0]      # body roll, pitch, yaw [deg]
        self.t = 0.0
        self.tk = {K_ACC: 0.0, K_GYR: 0.0, K_ANG: 0.0}
        self.cnt = {K_ACC: 0, K_GYR: 0, K_ANG: 0}
        self.rec = None                 # list of (time, key, x, y, z) in the MW-AHRS raw units (mg, 0.1 deg/s, 0.01 deg)
        self.lock = threading.Lock()
        self.port, self.baud, self.mount_r = port, baud, mount_r
        self.parser = YisParser()
        self.acc_div = {'ms2': G0, 'g': 1.0}.get(H30_ACC_UNIT)      # None = decide from the data
        self.acc_sign = float(H30_ACC_SIGN) if H30_ACC_SIGN in (1, -1) else None    # None = decide from the data
        self._acc_n = []
        self._acc_warn = False
        self.ts_us = None               # last sampling timestamp of the sensor [us] (None: block not in the output)
        self.quat = None
        self.eul = None                 # raw H30 euler (pitch, roll, yaw), not used for control
        self.temp = None
        self.status = None
        self.tid = None
        self.n_lost = 0                 # frames missing by the TID counter
        self.n_open = 0                 # port (re)opens
        self.err = ''
        if start:
            threading.Thread(target=self._run, daemon=True).start()

    # ---- frame handling (also used directly by the tests, without a port)
    def handle(self, f, now):
        acc, gyr, quat = f.get(ID_ACC), f.get(ID_GYR), f.get(ID_QUAT)
        if acc is not None and (self.acc_div is None or self.acc_sign is None):
            self._acc_n.append(acc)
            if len(self._acc_n) >= 20:
                rows, self._acc_n = self._acc_n, []
                norm = sorted(m.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2) for a in rows)
                med = norm[len(norm) // 2]
                if self.acc_div is None:
                    self.acc_div = G0 if med > 3.0 else 1.0
                    print(f'h30: acceleration unit {"m/s^2" if med > 3.0 else "g"} (|acc| {med:.2f})')
                if self.acc_sign is None:
                    up = mat_vec(self.mount_r, [sum(a[i] for a in rows) / len(rows) for i in range(3)])[2] / (med or 1.0)
                    if abs(up) > 0.5:
                        self.acc_sign = 1.0 if up > 0.0 else -1.0
                        print(f'h30: accelerometer reports {"+g" if up > 0.0 else "-g"} on the up axis '
                              f'-> H30_ACC_SIGN {self.acc_sign:+.0f}')
                    elif not self._acc_warn:
                        self._acc_warn = True
                        print('h30: body z axis is not near vertical - accelerometer sign not decided yet '
                              '(start upright or set H30_ACC_SIGN)')
        with self.lock:
            if self.tid is not None:
                gap = f['tid'] - self.tid       # the frame number runs 1..60000 and starts again at 1 (seen on the unit)
                if gap <= 0:
                    gap += TID_WRAP
                if 1 < gap < TID_WRAP // 2:
                    self.n_lost += gap - 1
            self.tid = f['tid']
            self.t = now
            if acc is not None and self.acc_div is not None and self.acc_sign is not None:
                self.acc = [self.acc_sign * x / self.acc_div for x in mat_vec(self.mount_r, acc)]
                self._put(K_ACC, now, [x * 1000.0 for x in self.acc])
            if gyr is not None:
                self.gyr = mat_vec(self.mount_r, gyr)
                self._put(K_GYR, now, [x * 10.0 for x in self.gyr])
            if quat is not None:
                gs = gravity_sensor(quat)
                if gs is not None:
                    self.quat = quat
                    roll, pitch = rp_from_gravity(mat_vec(self.mount_r, gs))
                    yaw = heading_deg(quat, [self.mount_r[0][i] for i in range(3)])
                    self.ang = [roll, pitch, yaw]
                    self._put(K_ANG, now, [x * 100.0 for x in self.ang])
            if ID_EUL in f:
                self.eul = f[ID_EUL]
            if ID_TEMP in f:
                self.temp = f[ID_TEMP][0]
            if ID_STATUS in f:
                self.status = f[ID_STATUS][0]
            if ID_TS in f:
                self.ts_us = f[ID_TS][0]

    def _put(self, k, now, v):
        self.tk[k] = now
        self.cnt[k] += 1
        if self.rec is not None:
            self.rec.append((now, k, v[0], v[1], v[2]))

    def _run(self):
        import serial                   # pyserial; imported here so the parser can be tested without it
        ser = None
        while True:
            if ser is None:
                port = self.port or find_port()
                try:
                    if port is None:
                        raise OSError('no serial port found')
                    ser = serial.Serial(port, self.baud, timeout=0.02)
                    try:
                        ser.set_low_latency_mode(True)      # USB serial adapters buffer up to 16 ms otherwise
                    except Exception:
                        pass
                    self.n_open += 1
                    self.err = ''
                    print(f'h30: {port} open at {self.baud} baud')
                except Exception as e:
                    if str(e) != self.err:
                        self.err = str(e)
                        print('h30: open failed:', e)
                    ser = None
                    t.sleep(0.5)
                    continue
            try:
                data = ser.read(ser.in_waiting or 1)
            except Exception as e:      # unplugged: the data goes stale, the controller stops on its own check
                print('h30: read failed:', e)
                self.err = str(e)
                try:
                    ser.close()
                except Exception:
                    pass
                ser = None
                t.sleep(0.2)
                continue
            if not data:
                continue
            now = t.monotonic()
            for f in self.parser.feed(data):
                self.handle(f, now)

    # ---- rl_io.ImuReader interface
    def ok(self, age=0.3):
        now = t.monotonic()
        with self.lock:
            return all(now - x < age for x in self.tk.values())

    def snapshot(self):
        with self.lock:
            return list(self.acc), list(self.gyr), list(self.ang), dict(self.cnt)

    def start_record(self):
        with self.lock:
            self.rec = []

    def stop_record(self, t0=0.0):
        import rl_io
        with self.lock:
            rec, self.rec = self.rec, None
        return rl_io.imu_rec_arrays(rec, t0)

    def rec_slice(self, i0):
        with self.lock:
            if self.rec is None:
                return [], i0
            return self.rec[i0:], len(self.rec)
