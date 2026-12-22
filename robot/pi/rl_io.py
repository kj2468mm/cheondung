"""Deployment I/O for the Cheondung RL controller (Raspberry Pi side).

Joint order (same as the policy, ACTUATED_JOINTS in cheondung_cfg.py):
    FL, FR, RL, RR  x  (roll, hip, knee)
Code legs (leg_mount in can_do): 0 = RL, 1 = RR, 2 = FL, 3 = FR.
Nodes of code leg L: hip idl[2L], knee idl[2L+1], roll sidl[L].

Code angles [deg] <-> URDF joint angles [rad]:
    wpos0 = deg(q_hip) + 71
    wpos1 = 90 - deg(q_knee)
    wpos2 = side * deg(q_roll)          side = +1 left legs (0, 2), -1 right legs (1, 3)
Motor positions [turn] (same formulas as _ik_send):
    hip  = home + sh * (180 - wpos0) / 18
    knee = home - sh * ((180 - wpos0 + wpos1) - 21) / 22.5
    roll = home + sr * (35 - wpos2) / 10
    sh = -1 if 2L in ccw_list else +1,   sr = -1 if L + 8 in ccw_list else +1

Body frame = URDF base: x forward, y left, z up.
IMU (MW-AHRS) as reported by KJ (tared): pitch < 0 nose down, roll > 0 left side down, yaw > 0 nose left.
Two mountings give exactly these signs (ZYX euler, R_sensor = R_body * M):
    inverted, flipped about y  M = Ry(180): raw roll ~ +-180   body vec = (-sx, +sy, -sz)
    upright, turned about z    M = Rz(180): raw roll ~ 0       body vec = (-sx, -sy, +sz)
    flipped, turned about x    M = Rx(180): raw roll ~ +-180   body vec = (+sx, -sy, -sz)
KJ (2026-11-22): the IMU is NOT inverted -> IMU_MOUNT = 'upright' (sensor x backward, y right, z up).
KJ (2026-12-01): IMU remounted turned 180 deg about the body pitch (y) axis from 'upright' for maintenance
-> IMU_MOUNT = 'flipped' (sensor x forward, y right, z down). io8.
IMU_MOUNT = 'auto' picks only between 'inverted' and 'upright' from the raw roll at start (|roll| > 90 -> inverted);
'flipped' has the same raw roll as 'inverted', so it must be set explicitly.
For all three cases the body angles are exact (s = -1 inverted / upright, +1 flipped):
    body roll  phi   = s * wrap(raw_roll - roll0 - IMU_ROLL_OFF)     roll0 = 180 (inverted, flipped) or 0 (upright)
    body pitch theta = s * (raw_pitch - IMU_PITCH_OFF)
    gravity          = (sin theta, -cos theta sin phi, -cos theta cos phi)
Check after a mount change (RUN_MODE 'check'): body level -> body roll / pitch ~ 0 and 'grav euler' = 'grav acc'
~ (0, 0, -1); nose down -> pitch > 0 and gravity x > 0; right side down -> roll > 0 and gravity y < 0.
io9 (RL55, 2026-12-22): Wheeltec / Yesense H30 over USB (rl_imu_h30.H30Reader) replaces the MW-AHRS. That reader gives
acc / gyro in the body frame already and ang = [body roll, body pitch, heading] with the signs above, and has
mount = 'body': identity map, roll0 0, sign +1 (imu_set_mount picks it from the reader, IMU_MOUNT is not used then).
"""

import math as m
import struct
import threading
import time as t

import numpy as np

import can

CTRL_VER_IO = 'io9'

# Heartbeat age [s] before a drive counts as lost. Heartbeats come every 100 ms, but on the busy can1 bus
# (12 x 50 Hz position commands + 12 x 50 Hz encoder frames, ~70 % load) a drive may drop a few of them
# while its encoder frames still arrive (rl_log_20261123_173335: 'no heartbeat' stop, all encoders fresh).
# A lost link or a drive reset is caught first by the encoder data check in rl_ctrl.py (0.1 s x 3 ticks);
# error flags and a state other than closed loop in a received heartbeat still stop at once.
HB_MAX_AGE = 1.5

JOINT_NAMES = [f'{g}_{j}' for g in ('FL', 'FR', 'RL', 'RR') for j in ('roll', 'hip', 'knee')]
SIM_TO_CODE_LEG = (2, 3, 0, 1)          # FL, FR, RL, RR -> code leg

# code IK clamps [deg]
W0_LIM = (-45.0, 179.0)
W1_LIM = (22.0, 134.0)
W2_LIM = (-35.0, 35.0)

# IMU mounting: 'auto', 'inverted' (Ry 180), 'upright' (Rz 180) or 'flipped' (Rx 180)
IMU_MOUNT = 'flipped'           # KJ 2026-12-01 remount (was 'upright')
# mounting tilt left after the 180 deg turn [deg], measured with the body level (wrap(raw roll - roll0) and raw pitch);
# re-measure after a remount
IMU_ROLL_OFF = 0.0
IMU_PITCH_OFF = 0.0
# IMU output written at start (RAM only, not saved to flash): sc 7 = acc + gyr + ang, sp = period [ms]
IMU_SC = 7
IMU_SP_MS = 10
# body axis k = sign * sensor[index] (gyro and accelerometer), set by imu_set_mount()
_VEC_MAP = {'inverted': ((0, -1.0), (1, 1.0), (2, -1.0)),
            'upright': ((0, -1.0), (1, -1.0), (2, 1.0)),
            'flipped': ((0, 1.0), (1, -1.0), (2, -1.0)),
            'body': ((0, 1.0), (1, 1.0), (2, 1.0))}         # io9: reader already in the body frame (H30)
_ROLL0 = {'inverted': 180.0, 'upright': 0.0, 'flipped': 180.0, 'body': 0.0}
_RP_SIGN = {'inverted': -1.0, 'upright': -1.0, 'flipped': 1.0, 'body': 1.0}     # body roll / pitch = sign * raw (offsets removed)
imu_mount = None

D2R = m.pi / 180.0


class JointMap:
    """Motor turns <-> URDF joint angles for the 12 actuated joints in policy order."""

    def __init__(self, idl, sidl, home_list, ccw_list):
        self.home = list(home_list)
        self.node = [0] * 12
        self.home_of = [0.0] * 12
        self.leg = [0] * 12
        self.kind = [0] * 12            # 0 roll, 1 hip, 2 knee
        self.sh = [1.0] * 4
        self.sr = [1.0] * 4
        self.side = [1.0, -1.0, 1.0, -1.0]
        for L in range(4):
            self.sh[L] = -1.0 if (2 * L) in ccw_list else 1.0
            self.sr[L] = -1.0 if (L + 8) in ccw_list else 1.0
        for i in range(12):
            L = SIM_TO_CODE_LEG[i // 3]
            k = i % 3
            self.leg[i], self.kind[i] = L, k
            if k == 0:
                self.node[i], self.home_of[i] = sidl[L], home_list[L + 8]
            elif k == 1:
                self.node[i], self.home_of[i] = idl[2 * L], home_list[2 * L]
            else:
                self.node[i], self.home_of[i] = idl[2 * L + 1], home_list[2 * L + 1]

    def motor_to_joint(self, pos, vel=None):
        """pos / vel: dict node -> turn, turn/s. Returns q [rad], qd [rad/s] (qd zeros without vel)."""
        q = [0.0] * 12
        qd = [0.0] * 12
        for b in range(4):
            i_r, i_h, i_k = 3 * b, 3 * b + 1, 3 * b + 2
            L = self.leg[i_r]
            sh, sr, sd = self.sh[L], self.sr[L], self.side[L]
            dh = pos[self.node[i_h]] - self.home_of[i_h]
            dk = pos[self.node[i_k]] - self.home_of[i_k]
            dr = pos[self.node[i_r]] - self.home_of[i_r]
            w0 = 180.0 - 18.0 * sh * dh
            w1 = w0 - 159.0 - 22.5 * sh * dk
            w2 = 35.0 - 10.0 * sr * dr
            q[i_h] = (w0 - 71.0) * D2R
            q[i_k] = (90.0 - w1) * D2R
            q[i_r] = sd * w2 * D2R
            if vel is not None:
                dw0 = -18.0 * sh * vel[self.node[i_h]]
                dw1 = dw0 - 22.5 * sh * vel[self.node[i_k]]
                dw2 = -10.0 * sr * vel[self.node[i_r]]
                qd[i_h] = dw0 * D2R
                qd[i_k] = -dw1 * D2R
                qd[i_r] = sd * dw2 * D2R
        return q, qd

    def joint_to_motor(self, q):
        """q [rad] in policy order -> (list of (node, turn) in policy order, clamped flag)."""
        out = [None] * 12
        clamped = False
        for b in range(4):
            i_r, i_h, i_k = 3 * b, 3 * b + 1, 3 * b + 2
            L = self.leg[i_r]
            sh, sr, sd = self.sh[L], self.sr[L], self.side[L]
            w0 = q[i_h] / D2R + 71.0
            w1 = 90.0 - q[i_k] / D2R
            w2 = sd * q[i_r] / D2R
            c0 = min(max(w0, W0_LIM[0]), W0_LIM[1])
            c1 = min(max(w1, W1_LIM[0]), W1_LIM[1])
            c2 = min(max(w2, W2_LIM[0]), W2_LIM[1])
            if c0 != w0 or c1 != w1 or c2 != w2:
                clamped = True
            out[i_h] = (self.node[i_h], self.home_of[i_h] + sh * (180.0 - c0) / 18.0)
            out[i_k] = (self.node[i_k], self.home_of[i_k] - sh * ((180.0 - c0 + c1) - 21.0) / 22.5)
            out[i_r] = (self.node[i_r], self.home_of[i_r] + sr * (35.0 - c2) / 10.0)
        return out, clamped


class EncoderReader:
    """Collects the auto-sent encoder frames (cmd 0x009: pos, vel as float32) and heartbeats (cmd 0x001:
    axis error, axis state, motor / encoder / controller error flags) of the given nodes, and the answers to
    Get_Iq requests (cmd 0x014, RTR: Iq setpoint, Iq measured [A] as float32; see iq_request())."""

    def __init__(self, nodes, channel='can1'):
        # pass the nodes in policy order (JointMap.node) so per-node lists line up with the joints
        self.nodes = list(nodes)
        self.ids = {(n << 5) | 0x009: n for n in self.nodes}
        self.hb_ids = {(n << 5) | 0x001: n for n in self.nodes}
        self.iq_ids = {(n << 5) | 0x014: n for n in self.nodes}
        self.iq = {n: None for n in self.nodes}          # (Iq setpoint, Iq measured [A], time)
        self.iq_cnt = {n: 0 for n in self.nodes}
        self.iq_rec = None                               # list of (time, node, Iq set, Iq meas) while recording
        self.hb = {n: None for n in self.nodes}          # (axis_error, state, motor_f, encoder_f, ctrl_f, time)
        self.pos = {n: 0.0 for n in self.nodes}
        self.vel = {n: 0.0 for n in self.nodes}
        self.t = {n: 0.0 for n in self.nodes}
        self.cnt = {n: 0 for n in self.nodes}
        self.lock = threading.Lock()
        self.bus = can.interface.Bus(channel=channel, interface='socketcan',
                                     can_filters=[{'can_id': i, 'can_mask': 0x7FF, 'extended': False}
                                                  for i in list(self.ids) + list(self.hb_ids) + list(self.iq_ids)])
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            g = self.bus.recv(0.5)
            if g is None or g.is_remote_frame or len(g.data) < 8:
                continue
            h = self.hb_ids.get(g.arbitration_id)
            if h is not None:
                ax_err, ax_st, m_f, e_f, c_f = struct.unpack('<IBBBB', bytes(g.data[:8]))
                with self.lock:
                    self.hb[h] = (ax_err, ax_st, m_f, e_f, c_f & 0x01, t.monotonic())
                continue
            q = self.iq_ids.get(g.arbitration_id)
            if q is not None:
                i_set, i_meas = struct.unpack('<ff', bytes(g.data[:8]))
                now = t.monotonic()
                with self.lock:
                    self.iq[q] = (i_set, i_meas, now)
                    self.iq_cnt[q] += 1
                    if self.iq_rec is not None:
                        self.iq_rec.append((now, q, i_set, i_meas))
                continue
            n = self.ids.get(g.arbitration_id)
            if n is None:
                continue
            p, v = struct.unpack('<ff', bytes(g.data[:8]))
            with self.lock:
                self.pos[n], self.vel[n] = p, v
                self.t[n] = t.monotonic()
                self.cnt[n] += 1

    def snapshot(self):
        with self.lock:
            return dict(self.pos), dict(self.vel), dict(self.t), dict(self.cnt)

    def drive_faults(self, max_age=HB_MAX_AGE):
        """List of 'node: problem' for drives with an error, not in closed loop, or without a recent heartbeat."""
        now = t.monotonic()
        out = []
        with self.lock:
            items = list(self.hb.items())
        for n, h in items:
            if h is None or now - h[5] > max_age:
                out.append(f'0x{n:03X}: no heartbeat')
                continue
            ax_err, ax_st, m_f, e_f, c_f, _ = h
            errs = []
            if ax_err:
                errs.append(f'axis 0x{ax_err:X}')
            if m_f:
                errs.append('motor')
            if e_f:
                errs.append('encoder')
            if c_f:
                errs.append('controller')
            if ax_st != 8:
                errs.append(f'state {ax_st}')
            if errs:
                out.append(f'0x{n:03X}: ' + ' '.join(errs))
        return out

    def start_iq_record(self):
        with self.lock:
            self.iq_rec = []

    def stop_iq_record(self, t0=0.0):
        """Recorded Get_Iq answers: iq_t [s from t0], iq_node (CAN node id), iq_set, iq_meas [A]."""
        with self.lock:
            rec, self.iq_rec = self.iq_rec, None
        return iq_rec_arrays(rec, t0)

    def iq_slice(self, i0):
        """Get_Iq answers recorded since index i0 (raw tuples, for periodic saves) and the new index."""
        with self.lock:
            if self.iq_rec is None:
                return [], i0
            return self.iq_rec[i0:], len(self.iq_rec)

    def ready(self, age=0.1):
        now = t.monotonic()
        with self.lock:
            return all(now - self.t[n] < age for n in self.nodes)


def iq_rec_arrays(rec, t0=0.0):
    if not rec:
        return {}
    a = np.asarray(rec, dtype=np.float64)
    return {'iq_t': (a[:, 0] - t0).astype(np.float32), 'iq_node': a[:, 1].astype(np.int16),
            'iq_set': a[:, 2].astype(np.float32), 'iq_meas': a[:, 3].astype(np.float32)}


def iq_request(node):
    """Get_Iq request (cmd 0x014 as a remote frame); the drive answers with Iq setpoint / measured."""
    return can.Message(arbitration_id=(node << 5) | 0x014, is_remote_frame=True, dlc=8, is_extended_id=False)


class ImuReader:
    """MW-AHRS frames on CAN (0xF0 header): 0x33 acc [g], 0x34 gyro [deg/s], 0x35 euler [deg]."""

    NODE = 1                            # MW-AHRS device id (CAN arbitration id)

    def __init__(self, channel='can0', configure=True):
        self.acc = [0.0, 0.0, 0.0]
        self.gyr = [0.0, 0.0, 0.0]
        self.ang = [0.0, 0.0, 0.0]      # roll, pitch, yaw [deg]
        self.t = 0.0
        self.tk = {0x33: 0.0, 0x34: 0.0, 0x35: 0.0}
        self.cnt = {0x33: 0, 0x34: 0, 0x35: 0}
        self.rec = None                 # list of (time, frame type, x, y, z raw) while recording
        self.lock = threading.Lock()
        self.bus = can.interface.Bus(channel=channel, interface='socketcan')
        if configure:
            self.configure()
        threading.Thread(target=self._run, daemon=True).start()

    # ---- object access (same protocol as imu_cfg.py), only before the reader thread runs
    def _obj_read(self, index, timeout=0.3):
        self.bus.send(can.Message(arbitration_id=self.NODE, data=struct.pack('<BHB4x', 0x38, index, 0),
                                  is_extended_id=False))
        dl = t.monotonic() + timeout
        while t.monotonic() < dl:
            g = self.bus.recv(0.02)
            if g is None or len(g.data) < 8:
                continue
            d = g.data
            if d[0] == 0x80:
                return None
            if (d[0] & 0xF0) != 0x40 or struct.unpack_from('<H', bytes(d), 1)[0] != index:
                continue
            return struct.unpack('<i', bytes(d[4:8]))[0]
        return None

    def _obj_write(self, index, value):
        self.bus.send(can.Message(arbitration_id=self.NODE, data=struct.pack('<BHBi', 0x18, index, 0, value),
                                  is_extended_id=False))
        t.sleep(0.08)

    def configure(self):
        # make sure euler frames are on (imu_test.py sets sc = 3 = acc + gyr only)
        try:
            self._obj_write(24, IMU_SP_MS)
            self._obj_write(22, IMU_SC)
            sc, sp, av = self._obj_read(22), self._obj_read(24), self._obj_read(20)
        except can.CanError as e:
            print('imu config failed:', e)
            return
        print(f'imu config: sc {sc} (want {IMU_SC}), sp {sp} ms (want {IMU_SP_MS}), av {av}')
        if sc != IMU_SC or sp != IMU_SP_MS:
            print('  !! imu config not applied - check with imu_cfg.py')
        if av == 0:
            print('  !! av = 0: roll / pitch are not corrected by the accelerometer (gyro drift)')

    def _run(self):
        while True:
            g = self.bus.recv(1.0)
            if g is None or len(g.data) < 8 or g.data[0] != 0xF0:
                continue
            k = g.data[1]
            if k not in self.cnt:
                continue
            v = struct.unpack('<3h', bytes(g.data[2:8]))
            with self.lock:
                if k == 0x33:
                    self.acc = [x / 1000.0 for x in v]
                elif k == 0x34:
                    self.gyr = [x / 10.0 for x in v]
                else:
                    self.ang = [x / 100.0 for x in v]
                self.t = t.monotonic()
                self.tk[k] = self.t
                self.cnt[k] += 1
                if self.rec is not None:
                    self.rec.append((self.t, k, v[0], v[1], v[2]))

    def ok(self, age=0.3):
        # every frame type must be fresh (a missing euler stream would freeze the gravity)
        now = t.monotonic()
        with self.lock:
            return all(now - x < age for x in self.tk.values())

    def snapshot(self):
        with self.lock:
            return list(self.acc), list(self.gyr), list(self.ang), dict(self.cnt)

    def start_record(self):
        """Keep every IMU frame (100 Hz per type) until stop_record()."""
        with self.lock:
            self.rec = []

    def stop_record(self, t0=0.0):
        """Recorded frames as arrays: imu_{acc,gyr,ang}_t [s from t0], imu_acc [m/s^2] and imu_gyr [rad/s] mapped to
        the body frame (acc keeps the sensor sign convention; check its mean at rest), imu_ang raw roll, pitch,
        yaw [deg]."""
        with self.lock:
            rec, self.rec = self.rec, None
        return imu_rec_arrays(rec, t0)

    def rec_slice(self, i0):
        """Frames recorded since index i0 (raw tuples, for periodic saves) and the new index."""
        with self.lock:
            if self.rec is None:
                return [], i0
            return self.rec[i0:], len(self.rec)


def imu_rec_arrays(rec, t0=0.0):
    """Raw IMU frames (t, type, v0, v1, v2) -> imu_{acc,gyr,ang}_t [s from t0], imu_acc, imu_gyr, imu_ang."""
    out = {}
    if not rec:
        return out
    a = np.asarray(rec, dtype=np.float64)
    for k, name, scale in ((0x33, 'acc', 9.80665 / 1000.0), (0x34, 'gyr', D2R / 10.0), (0x35, 'ang', 1.0 / 100.0)):
        sel = a[a[:, 1] == k]
        v = sel[:, 2:5] * scale
        if name != 'ang':
            v = np.stack([s * v[:, i] for i, s in _VEC_MAP[_mount()]], axis=1)
        out[f'imu_{name}_t'] = (sel[:, 0] - t0).astype(np.float32)
        out[f'imu_{name}'] = v.astype(np.float32)
    return out


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def imu_set_mount(imu, timeout=2.0):
    """Pick the mounting from the raw roll (IMU_MOUNT = 'auto') and print it. Returns the mount name."""
    global imu_mount
    mode = IMU_MOUNT
    if getattr(imu, 'mount', None) == 'body':      # io9: H30 reader, values already in the body frame
        dl = t.monotonic() + timeout
        while imu.cnt[0x35] == 0 and t.monotonic() < dl:
            t.sleep(0.02)
        _, _, ang, _ = imu.snapshot()
        print(f'imu mount: body (reader {type(imu).__name__}), roll {ang[0]:.1f} pitch {ang[1]:.1f}')
        imu_mount = 'body'
        return 'body'
    if mode == 'auto':
        dl = t.monotonic() + timeout
        while imu.cnt[0x35] == 0 and t.monotonic() < dl:
            t.sleep(0.02)
        if imu.cnt[0x35] == 0:
            print('imu mount: no euler frames, assuming inverted')
            mode = 'inverted'
        else:
            _, _, ang, _ = imu.snapshot()
            mode = 'inverted' if abs(wrap180(ang[0])) > 90.0 else 'upright'
            print(f'imu mount: raw roll {ang[0]:.1f} pitch {ang[1]:.1f} -> {mode}')
    else:
        dl = t.monotonic() + timeout
        while imu.cnt[0x35] == 0 and t.monotonic() < dl:
            t.sleep(0.02)
        _, _, ang, _ = imu.snapshot()
        print(f'imu mount: {mode} (fixed), raw roll {ang[0]:.1f} pitch {ang[1]:.1f}')
        if imu.cnt[0x35] and (abs(wrap180(ang[0])) > 90.0) != (_ROLL0[mode] == 180.0):
            print('  !! raw roll does not match the fixed mount - check IMU_MOUNT')
    imu_mount = mode
    return mode


def _mount():
    return imu_mount if imu_mount is not None else (IMU_MOUNT if IMU_MOUNT != 'auto' else 'inverted')


def map_vec(v):
    return [s * v[i] for i, s in _VEC_MAP[_mount()]]


def body_rp(ang):
    """Body roll / pitch [deg] (URDF convention: roll > 0 right side down, pitch > 0 nose down)."""
    s = _RP_SIGN[_mount()]
    r = wrap180(ang[0] - _ROLL0[_mount()] - IMU_ROLL_OFF)
    return s * r, s * (ang[1] - IMU_PITCH_OFF)


def gravity_from_euler(ang):
    """Unit gravity in the body frame from the raw IMU euler angles [deg]."""
    phi, theta = body_rp(ang)
    phi *= D2R
    theta *= D2R
    return [m.sin(theta), -m.sin(phi) * m.cos(theta), -m.cos(phi) * m.cos(theta)]


def gravity_from_acc(acc):
    """Unit gravity in the body frame from the accelerometer (valid when the body is not accelerating)."""
    a = map_vec(acc)
    n = m.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    if n < 1e-6:
        return [0.0, 0.0, 0.0]
    return [-x / n for x in a]


def body_gyro(gyr):
    """Body angular velocity [rad/s] from the gyro [deg/s]."""
    return [x * D2R for x in map_vec(gyr)]


def _rate(cnt, cnt0, dt):
    return (cnt - cnt0) / dt if dt > 0 else 0.0


def run_check(enc, imu, jmap, last_tgt, get_cmd, cmd_cnt, bat_low, tick=0.02, period=0.5, ver=''):
    """Passive check loop: the drives keep the stand pose, nothing is sent.

    Prints every `period` seconds:
      joint angles q (measured), q - target (stand-pose tracking error), joint speeds
      gravity from euler / from accelerometer, body gyro (signed peak in the window), raw IMU
      receive rates (encoder per node, IMU per frame type, controller UART) and loop timing
    """
    print(f'[{ver}] check mode: hold the robot, push the legs and tilt the body by hand')
    imu_set_mount(imu)
    t0 = t.monotonic()
    while not enc.ready(0.2):
        if t.monotonic() - t0 > 2.0:
            _, _, ts, _ = enc.snapshot()
            now = t.monotonic()
            miss = [f'0x{n:03X}' for n in enc.nodes if now - ts[n] > 0.2]
            print('waiting for encoder frames:', ' '.join(miss))
            t0 = t.monotonic()
        t.sleep(0.05)

    tgt_q = None
    if all(n in last_tgt for n in jmap.node):
        tgt_q, _ = jmap.motor_to_joint({n: last_tgt[n] for n in jmap.node})

    t_start = t.monotonic()
    _, _, _, c_enc0 = enc.snapshot()
    _, _, _, c_imu0 = imu.snapshot()
    c_cmd0 = cmd_cnt[0]
    t_win = t.monotonic()
    t_next = t_win
    pk = [0.0, 0.0, 0.0]
    dt_max = 0.0
    t_prev = t.monotonic()

    while True:
        now = t.monotonic()
        dt_max = max(dt_max, now - t_prev)
        t_prev = now
        if bat_low():
            print('battery low - check stopped')
            return

        pos, vel, ts, c_enc = enc.snapshot()
        acc, gyr, ang, c_imu = imu.snapshot()
        w = body_gyro(gyr)
        for k in range(3):
            if abs(w[k]) > abs(pk[k]):
                pk[k] = w[k]

        if now - t_win >= period:
            span = now - t_win
            q, qd = jmap.motor_to_joint(pos, vel)
            back, _ = jmap.joint_to_motor(q)
            map_err = max(abs(tn - pos[n]) for n, tn in back)
            stale = [f'0x{n:03X}' for n in enc.nodes if now - ts[n] > 0.1]

            print(f'---- [{ver}] t {now - t_start:7.1f} s ----')
            print('  leg   q [deg]  roll    hip   knee |  q-tgt [deg]  roll    hip   knee |  qd [deg/s]  roll   hip  knee')
            for b, name in enumerate(('FL', 'FR', 'RL', 'RR')):
                s = slice(3 * b, 3 * b + 3)
                qq = [x / D2R for x in q[s]]
                dd = [x / D2R for x in qd[s]]
                if tgt_q is not None:
                    ee = [(a - c) / D2R for a, c in zip(q[s], tgt_q[s])]
                else:
                    ee = [0.0, 0.0, 0.0]
                print(f'  {name}{"":11}{qq[0]:6.1f} {qq[1]:6.1f} {qq[2]:6.1f} |'
                      f'{"":13}{ee[0]:6.1f} {ee[1]:6.1f} {ee[2]:6.1f} |'
                      f'{"":12}{dd[0]:6.0f} {dd[1]:5.0f} {dd[2]:5.0f}')

            ge = gravity_from_euler(ang)
            ga = gravity_from_acc(acc)
            br, bp = body_rp(ang)
            print(f'  imu raw r {ang[0]:7.1f} p {ang[1]:6.1f} y {ang[2]:7.1f} | body roll {br:6.1f}'
                  f' pitch {bp:6.1f} deg ({_mount()}) | ok {imu.ok()}')
            print(f'  grav euler ({ge[0]:5.2f} {ge[1]:5.2f} {ge[2]:5.2f})'
                  f'  acc ({ga[0]:5.2f} {ga[1]:5.2f} {ga[2]:5.2f})')
            print(f'  gyro body peak [deg/s] x {pk[0] / D2R:6.0f} y {pk[1] / D2R:6.0f} z {pk[2] / D2R:6.0f}'
                  f' | raw gyr ({gyr[0]:6.1f} {gyr[1]:6.1f} {gyr[2]:6.1f}) acc ({acc[0]:5.2f} {acc[1]:5.2f} {acc[2]:5.2f})')

            r_enc = [_rate(c_enc[n], c_enc0[n], span) for n in enc.nodes]
            r_imu = {k: _rate(c_imu[k], c_imu0[k], span) for k in c_imu}
            r_cmd = _rate(cmd_cnt[0], c_cmd0, span)
            enc_s = ' | '.join(nm + ' ' + ' '.join(f'{r:3.0f}' for r in r_enc[3 * b:3 * b + 3])
                               for b, nm in enumerate(('FL', 'FR', 'RL', 'RR')))
            print(f'  rate enc [Hz] (roll hip knee) {enc_s}')
            print(f'  rate imu acc {r_imu[0x33]:4.0f} gyr {r_imu[0x34]:4.0f} ang {r_imu[0x35]:4.0f} Hz'
                  f' | uart {r_cmd:4.0f} Hz | loop max dt {dt_max * 1000:5.1f} ms | map err {map_err:.1e} turn')
            faults = enc.drive_faults()
            print('  drives ' + ('ok (12 closed loop, no error)' if not faults else 'FAULT ' + ' | '.join(faults)))
            c = get_cmd()
            print(f'  cmd m {c["m"]} vx {c["vx"] / 1000.0:5.2f} vy {c["vz"] / 1000.0:5.2f}'
                  f' wz {m.radians(c["vr"]):5.2f} a {c["a"]} h {c["h"]:5.1f}'
                  + (f' | STALE {" ".join(stale)}' if stale else ''))

            c_enc0, c_imu0, c_cmd0 = c_enc, c_imu, cmd_cnt[0]
            t_win = now
            pk = [0.0, 0.0, 0.0]
            dt_max = 0.0

        t_next += tick
        dl = t_next - t.monotonic()
        if dl > 0.0:
            t.sleep(dl)
        else:
            t_next = t.monotonic()
