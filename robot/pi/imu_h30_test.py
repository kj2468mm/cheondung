"""Stand-alone check of the Wheeltec / Yesense H30 IMU (no CAN, no motors). Without --setup / --gyrocal it only
reads and sends nothing to the sensor.

    python3 imu_h30_test.py                 # first port found, 460800 baud, 20 s
    python3 imu_h30_test.py --port /dev/ttyUSB0 --secs 30
    python3 imu_h30_test.py --scan          # try 115200 / 230400 / 460800 / 921600 when nothing decodes
    python3 imu_h30_test.py --raw           # hex dump of the first bytes (when no frame is found at all)
    python3 imu_h30_test.py --info          # ask the sensor for its version and fusion mode, then read
    python3 imu_h30_test.py --setup         # WRITES AND SAVES in the sensor: output = acceleration, angular rate,
                                            # euler, quaternion, sampling timestamp; 200 Hz (--rate 100 for 100 Hz);
                                            # fusion mode VRU = heading without the magnetometer. Then reads.
    python3 imu_h30_test.py --gyrocal       # WRITES AND SAVES the gyro zero bias: unit at rest, powered > 10 s
    python3 imu_h30_test.py --secs 600      # drift test: leave the unit still for the whole time (10 min)
    python3 imu_h30_test.py --loop --secs 300   # the real H30Reader thread under a 50 Hz loop: age of the newest
                                            # frame at every 20 ms tick (what the controller will see), CPU use
    python3 imu_h30_test.py --selftest      # parser / command check with made-up frames, no sensor needed

What to do while it runs (it prints a line twice a second):
  1. first 5 s: leave the unit still, lying flat with the label up -> rates, lost frames, gyro bias / noise,
     acceleration unit and SIGN (does the up axis read +g or -g -> H30_ACC_SIGN in rl_imu_h30.py)
  2. then tilt it about 30-45 deg nose down, hold 3 s; right side down, hold 3 s; back to level
     -> the table at the end tells which quaternion setting (H30_QUAT_CONJ, H30_WORLD_Z_UP in rl_imu_h30.py)
        agrees with the accelerometer AND with the sensor's own euler angles (independent of the accelerometer
        sign), and the live line must show pitch > 0 nose down, roll > 0 right side down once H30_MOUNT_R matches
        the mounting.
With the sampling timestamp in the output (--setup) the report also gives the sensor's own frame spacing, the
delivery delay spread of the USB / UART link and the clock difference host - sensor.
"""

import argparse
import gc
import math as m
import struct
import sys
import time as t

import rl_imu_h30 as h

CAND = [(c, z) for c in (False, True) for z in (True, False)]


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float('nan')


def angle_deg(a, b):
    na = m.sqrt(sum(x * x for x in a))
    nb = m.sqrt(sum(x * x for x in b))
    if na < 1e-9 or nb < 1e-9:
        return float('nan')
    c = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return m.acos(max(-1.0, min(1.0, c))) * h.R2D


def euler_gravity(eul, pitch_sign=1.0):
    """Unit gravity in the sensor frame from the sensor's own euler block (pitch, roll, yaw [deg]; frame
    Front-Left-Up, order Z-Y-X as the manual says). pitch_sign +1: positive pitch = nose down (right-handed about
    the left axis), -1: positive pitch = nose up."""
    pitch, roll = pitch_sign * eul[0] / h.R2D, eul[1] / h.R2D
    return (m.sin(pitch), -m.sin(roll) * m.cos(pitch), -m.cos(roll) * m.cos(pitch))


def send_setup(ser, a):
    """--info / --setup / --gyrocal: talk to the sensor before reading. Returns False when a write was refused."""
    ok = True

    def write(name, ctype, payload):
        nonlocal ok
        got = h.command(ser, ctype, h.OP_SAVE, payload)
        res = 'no answer' if got is None else ('ok' if got[1][:1] == b'\x00' else f'REFUSED ({got[1].hex()})')
        ok = ok and res == 'ok'
        print(f'  {name}: {res}')

    if a.info or a.setup:
        got = h.command(ser, h.CT_INFO, h.OP_QUERY, b'\x02')
        txt = bytes(x for x in (got[1] if got else b'') if 32 <= x < 127).decode('ascii', 'replace')
        print(f'  product information: {txt or "no answer"}')
        got = h.command(ser, h.CT_MODE, h.OP_QUERY, bytes((h.MODE_FUSION,)))
        mode = {1: 'AHRS (magnetic heading)', 2: 'VRU (no reference heading)', 3: 'IMU only (no attitude)'}
        print('  fusion mode: ' + (mode.get(got[1][-1], got[1].hex()) if got and got[1] else 'no answer'))
    if a.setup:
        write('output content acc + gyro + euler + quaternion + sampling timestamp',
              h.CT_CONTENT, h.CONTENT_ROBOT)
        write(f'output rate {a.rate} Hz', h.CT_RATE, bytes((h.RATE_CODE[a.rate],)))
        write('fusion mode VRU (heading without the magnetometer)', h.CT_MODE, bytes((h.MODE_FUSION, 2)))
    if a.gyrocal:
        print('  gyro zero-bias estimate: keep the unit still ...')
        t.sleep(1.0)
        write('gyro zero bias', h.CT_MODE, bytes((h.MODE_GYRO_BIAS, 1)))
        t.sleep(1.5)
    return ok


def read_port(port, baud, secs, raw=False, setup=None, keep_gc=False):
    import serial
    ser = serial.Serial(port, baud, timeout=0.02)
    try:
        ser.set_low_latency_mode(True)
    except Exception as e:
        print('  (low latency mode not set:', e, ')')
    if setup is not None and not send_setup(ser, setup):
        print('  !! a setting was refused or not answered: check the baud rate / cable, then run again')
    ser.reset_input_buffer()
    p = h.YisParser()
    rd = h.H30Reader(start=False)
    frames, n_bytes, first = [], 0, b''
    rd.stalls = []                  # (time, gap [ms], empty 20 ms reads in the gap) for data gaps above 15 ms
    idle, last = 0, None
    # Every frame is kept for the report, so the cyclic garbage collector would walk a list of 100000+ dicts now
    # and then and hold this loop for 80-120 ms (seen on the Pi 2026-12-18). The frames hold no reference cycles:
    # switch the collector off while reading (--gc keeps it on, to show the effect).
    gc_was = gc.isenabled()
    if not keep_gc:
        gc.disable()
    rd.gc_ms = []
    gc_t = [0.0]

    def gc_watch(phase, info):
        if phase == 'start':
            gc_t[0] = t.monotonic()
        elif (t.monotonic() - gc_t[0]) > 0.010:
            rd.gc_ms.append((gc_t[0] - t0, (t.monotonic() - gc_t[0]) * 1000.0, info.get('generation')))
    gc.callbacks.append(gc_watch)
    t0 = t.monotonic()
    nxt = t0 + 0.5
    while t.monotonic() - t0 < secs:
        data = ser.read(ser.in_waiting or 1)
        if not data:
            idle += 1
            continue
        now = t.monotonic()
        if last is not None and now - last > 0.015:
            rd.stalls.append((last - t0, (now - last) * 1000.0, idle))
        idle, last = 0, now
        n_bytes += len(data)
        if len(first) < 96:
            first += data[:96 - len(first)]
        for f in p.feed(data):
            frames.append((now, f))
            rd.handle(f, now)
        if now >= nxt and frames:
            nxt = now + 0.5
            acc, gyr, ang, _ = rd.snapshot()
            ga = [-x for x in acc]          # rd.acc is +g on the up axis whatever the sensor's own sign
            n = m.sqrt(sum(x * x for x in ga)) or 1.0
            print(f'  {now - t0:5.1f} s  roll {ang[0]:7.1f} pitch {ang[1]:7.1f} yaw {ang[2]:7.1f} deg | '
                  f'grav acc ({ga[0] / n:5.2f} {ga[1] / n:5.2f} {ga[2] / n:5.2f}) | '
                  f'gyro {gyr[0]:7.1f} {gyr[1]:7.1f} {gyr[2]:7.1f} deg/s | frames {p.n_ok} bad {p.n_bad}')
    ser.close()
    gc.callbacks.remove(gc_watch)
    if gc_was:
        gc.enable()
    if raw or not frames:
        print('  first bytes:', first.hex(' '))
    return frames, p, rd, n_bytes, t.monotonic() - t0


def loop_test(port, baud, secs):
    """H30Reader (the class the controller will use) read by a 50 Hz loop like the control loop."""
    rd = h.H30Reader(port=port, baud=baud)
    t0 = t.monotonic()
    while not rd.ok() and t.monotonic() - t0 < 5.0:
        t.sleep(0.05)
    if not rd.ok():
        print('the reader delivered no complete data in 5 s:', rd.err or 'acc / gyro / attitude not all fresh',
              dict(rd.cnt))
        return False
    ages, late = [], []
    t1, c1, n1 = t.monotonic(), t.process_time(), rd.parser.n_ok
    nxt = t1
    while t.monotonic() - t1 < secs:
        nxt += 0.02
        d = nxt - t.monotonic()
        if d > 0:
            t.sleep(d)
        else:
            nxt = t.monotonic()
        now = t.monotonic()
        with rd.lock:
            age = (now - rd.t) * 1000.0
        ages.append(age)
        if age > 20.0:
            late.append((now - t1, age))
    span = t.monotonic() - t1
    acc, gyr, ang, cnt = rd.snapshot()
    print(f'reader thread under a 50 Hz loop, {span:.0f} s: frames {rd.parser.n_ok - n1} '
          f'({(rd.parser.n_ok - n1) / span:.1f} Hz), checksum errors {rd.parser.n_bad}, lost by frame number {rd.n_lost}, '
          f'port opens {rd.n_open}')
    print(f'age of the newest frame at the 20 ms ticks [ms]: p50 {pct(ages, 0.5):.1f}  p99 {pct(ages, 0.99):.1f}  '
          f'max {max(ages):.1f};  ticks with a frame older than 20 ms: {len(late)} of {len(ages)}')
    for at, age in late[:12]:
        print(f'  at {at:7.1f} s: newest frame {age:.1f} ms old')
    print(f'CPU time of this process (reader thread + loop): {(t.process_time() - c1) / span * 100.0:.1f} % of one core')
    print(f'last values: acc ({acc[0]:.3f} {acc[1]:.3f} {acc[2]:.3f}) g, gyro ({gyr[0]:.2f} {gyr[1]:.2f} {gyr[2]:.2f}) deg/s, '
          f'roll {ang[0]:.2f} pitch {ang[1]:.2f} yaw {ang[2]:.2f} deg, rl_io.ImuReader-style ok(): {rd.ok()}')
    return True


def report(frames, p, rd, n_bytes, span):
    print(f'\nbytes {n_bytes} ({n_bytes / span:.0f} /s), frames ok {p.n_ok} ({p.n_ok / span:.1f} Hz), '
          f'checksum errors {p.n_bad}, skipped bytes {p.n_skip}, lost by TID {rd.n_lost}')
    if not frames:
        print('NO FRAME decoded: wrong baud rate (try --scan), wrong port, or the output is not the YESENSE format.')
        return False
    ids = {}
    for _, f in frames:
        for k, v in f.items():
            if k != 'tid':
                ids.setdefault(k, [0, len(v)])[0] += 1
    names = {h.ID_TEMP: 'temperature', h.ID_ACC: 'acceleration', h.ID_GYR: 'angular rate', 0x30: 'mag (norm)',
             0x31: 'mag (raw)', h.ID_EUL: 'euler', h.ID_QUAT: 'quaternion', h.ID_STATUS: 'status',
             h.ID_TS: 'sampling timestamp', h.ID_TS_DR: 'data-ready timestamp'}
    print('data blocks: ' + ', '.join(f'0x{k:02X} {names.get(k, "?")} x{n}' for k, (n, _) in sorted(ids.items())))
    for need, what in ((h.ID_ACC, 'acceleration'), (h.ID_GYR, 'angular rate'), (h.ID_QUAT, 'quaternion')):
        if need not in ids:
            print(f'  !! no {what} block: switch it on in the output content (YIS Manager) - the robot code needs it')
    gaps = [(b[0] - a[0]) * 1000.0 for a, b in zip(frames, frames[1:])]
    if gaps:
        print(f'arrival gap [ms]: p50 {pct(gaps, 0.5):.1f}  p99 {pct(gaps, 0.99):.1f}  max {max(gaps):.1f}'
              '   (USB serial delivers in bursts; the control loop needs a fresh frame every 20 ms)')
    stalls = getattr(rd, 'stalls', [])
    print(f'data gaps above 15 ms: {len(stalls)}' + ('' if stalls else '  (none)'))
    for at, gap, idle in stalls[:12]:
        why = 'nothing arrived from the port' if idle else 'the reading process was held up'
        print(f'  at {at:7.1f} s: {gap:6.1f} ms, {idle} empty 20 ms reads -> {why}')
    for at, ms, gen in getattr(rd, 'gc_ms', [])[:12]:
        print(f'  garbage collection (generation {gen}) at {at:7.1f} s took {ms:.1f} ms')
    stamped = [(ts, f[h.ID_TS][0]) for ts, f in frames if h.ID_TS in f]
    if len(stamped) > 20:
        dev = [0.0]                         # sensor time [s] from the first frame, uint32 microseconds unwrapped
        for (_, a), (_, b) in zip(stamped, stamped[1:]):
            dev.append(dev[-1] + ((b - a) & 0xFFFFFFFF) * 1e-6)
        host = [ts - stamped[0][0] for ts, _ in stamped]
        step = [(b - a) * 1000.0 for a, b in zip(dev, dev[1:])]
        drift = (host[-1] - dev[-1]) / dev[-1] * 1e6 if dev[-1] > 1.0 else float('nan')
        k = host[-1] / dev[-1] if dev[-1] > 1.0 else 1.0
        late = [(hh - d * k) * 1000.0 for hh, d in zip(host, dev)]
        base = min(late)
        late = [x - base for x in late]
        print(f'sensor sampling step [ms]: p50 {pct(step, 0.5):.2f}  p99 {pct(step, 0.99):.2f}  max {max(step):.2f}'
              f'  (sensor rate {1000.0 / pct(step, 0.5):.1f} Hz)')
        print(f'delivery delay spread [ms] (arrival against the sensor clock, earliest = 0): p50 {pct(late, 0.5):.1f}'
              f'  p99 {pct(late, 0.99):.1f}  max {max(late):.1f};  host clock - sensor clock {drift:+.0f} ppm')
    else:
        print('no sampling timestamp in the output (run once with --setup to switch it on)')
    still = [f for ts, f in frames if ts - frames[0][0] < 5.0]
    acc = [f[h.ID_ACC] for f in still if h.ID_ACC in f]
    gyr = [f[h.ID_GYR] for f in still if h.ID_GYR in f]
    acc_sign = None                         # +1: the sensor reads +g on the up axis, -1: it reads -g
    if acc:
        an = [m.sqrt(sum(x * x for x in a)) for a in acc]
        mean = [sum(a[i] for a in acc) / len(acc) for i in range(3)]
        std = [m.sqrt(sum((a[i] - mean[i]) ** 2 for a in acc) / len(acc)) for i in range(3)]
        med = pct(an, 0.5)
        print(f'first 5 s  |acc| median {med:.3f} -> unit {"m/s^2" if med > 3.0 else "g"}, '
              f'mean sensor axes ({mean[0]:.3f} {mean[1]:.3f} {mean[2]:.3f}), '
              f'noise std ({std[0]:.4f} {std[1]:.4f} {std[2]:.4f})')
        if h.H30_ACC_SIGN in (1, -1):       # sign known for this unit: the reading tells how the unit lies
            acc_sign = float(h.H30_ACC_SIGN)
            k = max(range(3), key=lambda i: abs(mean[i]))
            up = ('+' if acc_sign * mean[k] > 0.0 else '-') + 'xyz'[k]
            off = angle_deg([acc_sign * x for x in mean], [1.0 if i == k else 0.0 for i in range(3)])
            off = min(off, 180.0 - off)
            print(f'sensor axis pointing up in the first 5 s: {up} ({off:.1f} deg off)'
                  + ('  = label up' if up == '+z' else '  = UPSIDE DOWN (label down)' if up == '-z' else '  = on its side')
                  + f'   (H30_ACC_SIGN {h.H30_ACC_SIGN:+d} from rl_imu_h30.py)')
        elif abs(mean[2]) > 0.9 * med:
            acc_sign = 1.0 if mean[2] > 0.0 else -1.0
            print(f'accelerometer sign: lying flat, label up, the sensor z axis reads {"+g" if acc_sign > 0 else "-g"}'
                  f'  -> H30_ACC_SIGN = {acc_sign:+.0f}')
        else:
            print('  !! the unit was not lying flat in the first 5 s (sensor z is not the vertical axis): the '
                  'accelerometer sign is not decided - run again with the unit flat, label up')
    if gyr:
        mean = [sum(g[i] for g in gyr) / len(gyr) for i in range(3)]
        std = [m.sqrt(sum((g[i] - mean[i]) ** 2 for g in gyr) / len(gyr)) for i in range(3)]
        print(f'first 5 s  gyro bias ({mean[0]:.3f} {mean[1]:.3f} {mean[2]:.3f}) deg/s, '
              f'noise std ({std[0]:.3f} {std[1]:.3f} {std[2]:.3f}) deg/s')
    if rd.temp is not None:
        print(f'temperature {rd.temp:.1f} deg C, fusion status {rd.status}')
    if rd.eul is not None:
        print(f'last H30 euler (pitch, roll, yaw as the sensor names them): {rd.eul[0]:.1f} {rd.eul[1]:.1f} {rd.eul[2]:.1f}')
    # drift (long still runs): attitude and gyro mean of the first against the last 5 s
    if span >= 60.0:
        def mean_of(sel, key, n):
            rows = [f[key] for _, f in sel if key in f]
            return [sum(r[i] for r in rows) / len(rows) for i in range(n)] if rows else None
        head = [(ts, f) for ts, f in frames if ts - frames[0][0] < 5.0]
        tail = [(ts, f) for ts, f in frames if frames[-1][0] - ts < 5.0]
        gmax = max((max(abs(x) for x in f[h.ID_GYR]) for _, f in frames if h.ID_GYR in f), default=0.0)
        e0, e1 = mean_of(head, h.ID_EUL, 3), mean_of(tail, h.ID_EUL, 3)
        g0, g1 = mean_of(head, h.ID_GYR, 3), mean_of(tail, h.ID_GYR, 3)
        mins = span / 60.0
        print(f'drift over {mins:.1f} min (largest gyro reading {gmax:.1f} deg/s'
              + (' - the unit MOVED, the numbers below are not a drift' if gmax > 3.0 else ', unit at rest') + '):')
        if e0 and e1:
            dy = (e1[2] - e0[2] + 180.0) % 360.0 - 180.0
            print(f'  sensor euler: pitch {e1[0] - e0[0]:+.2f} deg, roll {e1[1] - e0[1]:+.2f} deg, yaw {dy:+.2f} deg'
                  f' ({dy / mins:+.3f} deg/min)')
        if g0 and g1:
            print(f'  gyro mean first 5 s ({g0[0]:+.3f} {g0[1]:+.3f} {g0[2]:+.3f}) -> last 5 s '
                  f'({g1[0]:+.3f} {g1[1]:+.3f} {g1[2]:+.3f}) deg/s')
        temps = [f[h.ID_TEMP][0] for _, f in frames if h.ID_TEMP in f]
        if temps:
            print(f'  temperature {temps[0]:.1f} -> {temps[-1]:.1f} deg C')
    # quaternion convention: gravity from the attitude against gravity from the accelerometer (slow motion only)
    rows = []
    for _, f in frames:
        if h.ID_ACC in f and h.ID_QUAT in f:
            a = f[h.ID_ACC]
            g = f.get(h.ID_GYR, (0.0, 0.0, 0.0))
            if max(abs(x) for x in g) < 20.0:
                rows.append((a, f[h.ID_QUAT], f.get(h.ID_EUL)))
    if rows:
        ref = rows[0][0]                    # tilt = how far the accelerometer direction moved from the first sample
        tilt = [angle_deg(a, ref) for a, q, e in rows]
        sgn = acc_sign if acc_sign is not None else (h.H30_ACC_SIGN if h.H30_ACC_SIGN in (1, -1) else 1.0)
        eul = [(q, e) for a, q, e in rows if e is not None]
        res = []
        for conj, z_up in CAND:
            ea = [angle_deg([-sgn * x for x in a], h.gravity_sensor(q, conj, z_up) or (0, 0, 0)) for a, q, e in rows]
            ee = [min(pct([angle_deg(euler_gravity(e, ps), h.gravity_sensor(q, conj, z_up) or (0, 0, 0))
                           for q, e in eul], 0.5) for ps in (1.0, -1.0))] if eul else [float('nan')]
            res.append((pct(ea, 0.5), pct(ea, 0.95), conj, z_up, ee[0]))
        best = min(res)
        print('quaternion setting check: angle between gravity from the attitude and (a) the accelerometer'
              + ('' if acc_sign is not None else ' [SIGN NOT DECIDED, assumed %+.0f]' % sgn)
              + ', (b) the sensor euler angles:')
        for med, p95, conj, z_up, e_med in res:
            mark = '  <== matches' if (med, p95, conj, z_up, e_med) == best and med < 5.0 else ''
            cur = '  (current setting)' if (conj, z_up) == (h.H30_QUAT_CONJ, h.H30_WORLD_Z_UP) else ''
            print(f'  H30_QUAT_CONJ {str(conj):5s} H30_WORLD_Z_UP {str(z_up):5s}: (a) median {med:6.1f} deg, '
                  f'p95 {p95:6.1f} deg  (b) median {e_med:6.1f} deg{mark}{cur}')
        if eul:
            by_e = min(res, key=lambda r: r[4])
            if by_e[2:4] != best[2:4] or by_e[4] > 5.0 or best[0] > 5.0:
                print('  !! accelerometer and euler angles do NOT point to the same setting: do not trust the pick. '
                      'Check the accelerometer sign (unit flat, label up in the first 5 s) and run again.')
            else:
                q, e = eul[-1]
                ps = min((1.0, -1.0), key=lambda s_: pct(
                    [angle_deg(euler_gravity(e_, s_), h.gravity_sensor(q_, by_e[2], by_e[3])) for q_, e_ in eul], 0.5))
                print(f'  accelerometer and euler agree; sensor euler pitch is positive nose {"down" if ps > 0 else "up"}')
        span_tilt = pct([x for x in tilt if x == x], 0.95)
        if span_tilt < 15.0:
            print('  !! the unit stayed nearly level: the two H30_QUAT_CONJ settings cannot be told apart. '
                  'Run again and tilt it 30-45 deg.')
        got = suggest_mount([a for a, q, e in rows], sgn)
        if got is not None:
            raw, snap, err = got
            fmt = lambda r: '(' + ', '.join('(' + ', '.join(f'{x:.2f}' if isinstance(x, float) and x != round(x)
                                                           else f'{x:.1f}' for x in row) + ')' for row in r) + ')'
            print('mounting matrix from the level start and the FIRST tilt (valid only if that tilt was NOSE DOWN):')
            print(f'  measured  {fmt(raw)}')
            if err < 0.35:
                same = tuple(tuple(float(x) for x in row) for row in h.H30_MOUNT_R) == snap
                print(f'  H30_MOUNT_R = {fmt(snap)}' + ('   (= current setting)' if same else '   !! differs from rl_imu_h30.py'))
            else:
                print('  !! not close to an axis-aligned mounting (level start not level, or the tilt was not straight '
                      'nose down): repeat, or use the measured matrix after making it orthonormal')
    return True


def suggest_mount(accs, sgn):
    """Mounting matrix (rows = body forward, left, up in sensor axes) from accelerometer samples in time order:
    the first second must be the robot standing level, the first tilt above 15 deg must be nose down.
    Returns (measured rows, rows snapped to -1 / 0 / 1, largest snap error) or None without a tilt."""
    def unit(v):
        n = m.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]
    n0 = min(len(accs), 200)
    up = unit([sgn * sum(a[i] for a in accs[:n0]) / n0 for i in range(3)])
    tilted = [a for a in accs if angle_deg([sgn * x for x in a], up) > 15.0][:200]
    if len(tilted) < 20:
        return None
    down = unit([-sgn * sum(a[i] for a in tilted) / len(tilted) for i in range(3)])
    d = sum(down[i] * up[i] for i in range(3))
    fwd = unit([down[i] - d * up[i] for i in range(3)])     # nose down: gravity leans toward body +x
    left = [up[1] * fwd[2] - up[2] * fwd[1], up[2] * fwd[0] - up[0] * fwd[2], up[0] * fwd[1] - up[1] * fwd[0]]
    raw = (tuple(fwd), tuple(left), tuple(up))
    snap = tuple(tuple(float(round(x)) + 0.0 for x in row) for row in raw)
    err = max(abs(raw[i][j] - snap[i][j]) for i in range(3) for j in range(3))
    return raw, snap, err


def selftest():
    """Parser / reader check with made-up frames (no sensor)."""
    ok = True
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))       # made-up frames: not the mounting of the robot

    def expect(name, cond):
        nonlocal ok
        print(('  ok   ' if cond else '  FAIL ') + name)
        ok = ok and cond

    def quat_rp(roll, pitch, yaw):          # ZYX euler [deg], frame x forward y left z up, q = sensor -> world
        r, p, y = (x / h.R2D / 2.0 for x in (roll, pitch, yaw))
        cr, sr, cp, sp, cy, sy = m.cos(r), m.sin(r), m.cos(p), m.sin(p), m.cos(y), m.sin(y)
        return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)

    def frame(tid, acc, gyr, q, eul=(0.0, 0.0, 0.0), ts=None):
        i3 = lambda v: struct.pack('<3i', *(int(round(x * 1e6)) for x in v))
        return h.build_frame(tid, [(h.ID_TEMP, struct.pack('<h', 2534)), (h.ID_ACC, i3(acc)), (h.ID_GYR, i3(gyr)),
                                   (h.ID_EUL, i3(eul)),
                                   (h.ID_QUAT, struct.pack('<4i', *(int(round(x * 1e6)) for x in q))),
                                   (h.ID_STATUS, b'\x03')]
                             + ([(h.ID_TS, struct.pack('<I', ts & 0xFFFFFFFF))] if ts is not None else []))

    hx = lambda txt: bytes(int(x, 16) for x in txt.split())

    # 0) vendor documents: example output frame (protocol v2.3, 3.1.1) and the command byte strings of the manuals
    doc = hx("""59 53 40 92 58 10 0c 3b 21 fe ff 89 2c fe ff 59 9c 6a ff 20 0c d1 a2 02 00 fa b1 05 00 38
                d0 00 00 30 0c 20 ff f1 07 d0 a0 ea f4 c0 8e c6 ef 31 0c b4 08 02 00 a2 29 fd ff b8 d8 fb
                ff 40 0c cb e4 f4 ff b1 be 09 00 30 32 b6 f6 41 10 d4 31 03 00 4d ec ff ff 86 e5 ff ff a9
                14 f1 ff 12 f3""")
    got = h.YisParser().feed(doc)
    f = got[0] if got else {}
    expect('document example frame: decoded, acc z -9.790375, gyro y 0.373242, yaw -155.83176, q3 -0.977751',
           len(got) == 1 and f['tid'] == 0x9240 and abs(f[h.ID_ACC][2] + 9.790375) < 1e-9
           and abs(f[h.ID_GYR][1] - 0.373242) < 1e-9 and abs(f[h.ID_EUL][2] + 155.83176) < 1e-9
           and abs(f[h.ID_QUAT][3] + 0.977751) < 1e-9)
    expect('document example: gravity from its quaternion and from its euler angles agree (settings as shipped)',
           angle_deg(h.gravity_sensor(f[h.ID_QUAT]), euler_gravity(f[h.ID_EUL], 1.0)) < 0.5
           or angle_deg(h.gravity_sensor(f[h.ID_QUAT]), euler_gravity(f[h.ID_EUL], -1.0)) < 0.5)
    cmds = [('200 Hz, saved', h.build_cmd(h.CT_RATE, h.OP_SAVE, bytes((h.RATE_CODE[200],))), '59 53 03 0A 00 09 16 33'),
            ('100 Hz, saved', h.build_cmd(h.CT_RATE, h.OP_SAVE, bytes((h.RATE_CODE[100],))), '59 53 03 0A 00 08 15 32'),
            ('20 Hz, not saved', h.build_cmd(h.CT_RATE, h.OP_WRITE, bytes((h.RATE_CODE[20],))), '59 53 03 09 00 05 11 2C'),
            ('460800 baud, saved', h.build_cmd(h.CT_BAUD, h.OP_SAVE, b'\x04'), '59 53 02 0A 00 04 10 2A'),
            ('content + timestamp, saved', h.build_cmd(h.CT_CONTENT, h.OP_SAVE, h.CONTENT_ROBOT), '59 53 04 12 00 D8 80 6E 8C'),
            ('VRU / no reference heading', h.build_cmd(h.CT_MODE, h.OP_SAVE, bytes((h.MODE_FUSION, 2))), '59 53 4D 12 00 02 02 63 CF'),
            ('AHRS / magnetic heading', h.build_cmd(h.CT_MODE, h.OP_SAVE, bytes((h.MODE_FUSION, 1))), '59 53 4D 12 00 02 01 62 CE'),
            ('gyro zero bias', h.build_cmd(h.CT_MODE, h.OP_SAVE, bytes((h.MODE_GYRO_BIAS, 1))), '59 53 4D 12 00 50 01 B0 6A')]
    for name, made, want in cmds:
        expect(f'command bytes equal the manual: {name}', made == hx(want))
    noise = frame(3, (0, 0, h.G0), (0, 0, 0), (1, 0, 0, 0))
    expect('answer found between output frames: ok / failed / none',
           h.find_reply(noise + hx('59 53 4D 0A 00 00 57 52') + noise, h.CT_MODE) == (2, b'\x00')
           and h.find_reply(noise + hx('59 53 03 0A 00 FF 0C 29'), h.CT_RATE) == (2, b'\xff')
           and h.find_reply(noise + noise, h.CT_MODE) is None)

    # checksum against the vendor routine (ck = (b << 8) + a compared with low byte first)
    core = bytes(range(1, 40))
    a = b = 0
    for x in core:
        a += x
        b += a
    expect('checksum equals the vendor routine', h.checksum(core) == (a % 256, b % 256))

    # 1) level and still
    rd = h.H30Reader(start=False, mount_r=ident)
    p = h.YisParser()
    stream = b''.join(frame(i, (0.0, 0.0, h.G0), (0.1, -0.2, 0.3), quat_rp(0, 0, 30)) for i in range(40))
    for f in p.feed(stream):
        rd.handle(f, 1.0)
    acc, gyr, ang, cnt = rd.snapshot()
    expect('40 frames decoded, no errors', p.n_ok == 40 and p.n_bad == 0 and p.n_skip == 0)
    expect('acceleration unit found (m/s^2 -> g)', rd.acc_div == h.G0 and abs(acc[2] - 1.0) < 1e-3)
    expect('gyro passed through in deg/s', max(abs(x - y) for x, y in zip(gyr, (0.1, -0.2, 0.3))) < 1e-6)
    expect('level: roll, pitch 0 and yaw 30', abs(ang[0]) < 0.01 and abs(ang[1]) < 0.01 and abs(ang[2] - 30.0) < 0.01)
    expect('temperature and status', abs(rd.temp - 25.34) < 1e-6 and rd.status == 3)

    # 1b) a sensor that reports -g on the up axis (as in the document example), with the sampling timestamp
    rd = h.H30Reader(start=False, mount_r=ident)
    rd.acc_sign = None                      # as with H30_ACC_SIGN = 'auto'
    for i, f in enumerate(h.YisParser().feed(b''.join(
            frame(i, (0.0, 0.0, -h.G0), (0, 0, 0), quat_rp(0, 0, 0), ts=4294960000 + 5000 * i) for i in range(40)))):
        rd.handle(f, 1.0)
    acc, _, ang, _ = rd.snapshot()
    expect('sensor reporting -g: sign found, reader output still +1 g up, timestamp read',
           rd.acc_sign == -1.0 and abs(acc[2] - 1.0) < 1e-3 and abs(ang[0]) < 0.01
           and rd.ts_us == (4294960000 + 5000 * 39) & 0xFFFFFFFF)
    rd = h.H30Reader(start=False, mount_r=ident)
    rd.acc_sign = None
    for f in h.YisParser().feed(b''.join(frame(i, (h.G0, 0.0, 0.0), (0, 0, 0), quat_rp(0, 0, 0)) for i in range(40))):
        rd.handle(f, 1.0)
    expect('lying on its side at start: sign not decided, no acceleration published',
           rd.acc_sign is None and rd.cnt[0x33] == 0 and rd.cnt[0x35] == 40)

    # 2) tilted poses: standard right-handed angles (roll about x forward, pitch about y left)
    for roll, pitch in ((20.0, 0.0), (0.0, 25.0), (-15.0, -10.0), (35.0, 30.0)):
        rd = h.H30Reader(start=False, mount_r=ident)
        q = quat_rp(roll, pitch, -50.0)
        gs = h.gravity_sensor(q)
        f = h.YisParser().feed(frame(7, [-h.G0 * x for x in gs], (0, 0, 0), q))[0]
        for _ in range(25):
            rd.handle(f, 2.0)
        acc, _, ang, _ = rd.snapshot()
        g_acc = [-x for x in acc]
        want = (m.sin(pitch / h.R2D), -m.sin(roll / h.R2D) * m.cos(pitch / h.R2D), -m.cos(roll / h.R2D) * m.cos(pitch / h.R2D))
        expect(f'roll {roll:+.0f} pitch {pitch:+.0f}: angles, gravity formula of rl_io, accelerometer agree',
               abs(ang[0] - roll) < 0.01 and abs(ang[1] - pitch) < 0.01 and abs(ang[2] + 50.0) < 0.01
               and angle_deg(g_acc, want) < 0.01)

    # 3) mounting matrix: sensor x backward, y right, z up (turned 180 deg about z)
    mr = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
    rd = h.H30Reader(start=False, mount_r=mr)
    q = quat_rp(-20.0, -25.0, 0.0)         # sensor angles; the body sees roll +20, pitch +25
    gs = h.gravity_sensor(q)
    f = h.YisParser().feed(frame(1, [-h.G0 * x for x in gs], (10.0, 20.0, 30.0), q))[0]
    for _ in range(25):
        rd.handle(f, 3.0)
    acc, gyr, ang, _ = rd.snapshot()
    expect('mounting turned about z: roll, pitch and gyro signs', abs(ang[0] - 20.0) < 0.01 and abs(ang[1] - 25.0) < 0.01
           and gyr == [-10.0, -20.0, 30.0])

    # 3b) unit mounted upside down (KJ 12-18): both flips, sensor reads +g on its up axis, body rolled / pitched
    def qmul(a, b):
        return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])
    for name, mr, qflip in (('about the forward axis', ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), (0.0, 1.0, 0.0, 0.0)),
                            ('about the left axis', ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)), (0.0, 0.0, 1.0, 0.0))):
        rd = h.H30Reader(start=False, mount_r=mr)
        rd.acc_sign, rd.acc_div = 1.0, h.G0
        q = qmul(quat_rp(10.0, 20.0, 40.0), qflip)          # sensor attitude = body attitude, then the flip
        gs = h.gravity_sensor(q)
        gyr_body = (10.0, 20.0, 30.0)
        gyr_s = [sum(mr[i][j] * gyr_body[i] for i in range(3)) for j in range(3)]     # sensor = R^T body
        rd.handle(h.YisParser().feed(frame(1, [-h.G0 * x for x in gs], gyr_s, q))[0], 3.0)
        acc, gyr, ang, _ = rd.snapshot()
        expect(f'upside down, flipped {name}: body roll 10, pitch 20, yaw 40, gyro and +g up in the body frame',
               abs(ang[0] - 10.0) < 0.01 and abs(ang[1] - 20.0) < 0.01 and abs(ang[2] - 40.0) < 0.01
               and max(abs(x - y) for x, y in zip(gyr, gyr_body)) < 1e-6 and acc[2] > 0.9)
        level = [[-h.G0 * x for x in h.gravity_sensor(qmul(quat_rp(0, 0, 0), qflip))]] * 200
        nose = [[-h.G0 * x for x in h.gravity_sensor(qmul(quat_rp(0, 30.0, 0), qflip))]] * 200
        got = suggest_mount(level + nose, 1.0)
        expect(f'upside down, flipped {name}: mounting matrix found from level + nose-down samples',
               got is not None and got[1] == mr and got[2] < 0.01)

    # 4) damaged / fragmented stream
    p = h.YisParser()
    good = frame(100, (0, 0, h.G0), (0, 0, 0), quat_rp(0, 0, 0))
    bad = bytearray(good)
    bad[20] ^= 0x55
    junk = b'\x00\x59\x59\x53\x01' + b'\x59\x53\xff\xff\x03\x01\x02\x03\x00\x00'
    stream = junk + good + bytes(bad) + good[:11] + good + good
    got = []
    for i in range(0, len(stream), 7):      # 7-byte pieces
        got += p.feed(stream[i:i + 7])
    expect('damaged stream: 3 good frames found, damaged ones dropped', len(got) == 3 and p.n_bad >= 2
           and all(f['tid'] == 100 for f in got))
    rd = h.H30Reader(start=False, mount_r=ident)
    for tid in (5, 6, 9, 10, 59999, 60000, 1, 2, 4):    # 10 -> 59999 = counter restart, not counted as a loss
        rd.handle({'tid': tid}, 0.0)
    expect('lost frames counted by TID (2 + 1 lost, wrap and restart ok)', rd.n_lost == 3)

    # 5) record format = rl_io.ImuReader (time, key, raw units)
    rd = h.H30Reader(start=False, mount_r=ident)
    rd.acc_div = h.G0
    rd.acc_sign = 1.0
    rd.start_record()
    rd.handle(h.YisParser().feed(frame(1, (0, 0, h.G0), (1.0, 2.0, 3.0), quat_rp(10, 0, 0)))[0], 4.0)
    rec, n = rd.rec_slice(0)
    expect('record tuples: acc mg, gyro 0.1 deg/s, angle 0.01 deg',
           n == 3 and rec[0][1] == 0x33 and abs(rec[0][4] - 1000.0) < 0.5 and rec[1][1] == 0x34
           and abs(rec[1][3] - 20.0) < 1e-6 and rec[2][1] == 0x35 and abs(rec[2][2] - 1000.0) < 0.5)
    print('selftest', 'PASSED' if ok else 'FAILED')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default=None)
    ap.add_argument('--baud', type=int, default=h.H30_BAUD)
    ap.add_argument('--secs', type=float, default=20.0)
    ap.add_argument('--scan', action='store_true')
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--info', action='store_true', help='query version and fusion mode')
    ap.add_argument('--setup', action='store_true', help='write and save output content, rate and VRU mode')
    ap.add_argument('--rate', type=int, default=200, choices=sorted(h.RATE_CODE))
    ap.add_argument('--gyrocal', action='store_true', help='write and save the gyro zero bias (unit at rest)')
    ap.add_argument('--loop', action='store_true', help='H30Reader thread under a 50 Hz loop')
    ap.add_argument('--gc', action='store_true', help='leave the garbage collector on while reading (shows its pauses)')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    port = a.port or h.find_port()
    if port is None:
        print('no serial port found (looked for', ', '.join(h.H30_PORTS), ')')
        sys.exit(1)
    if a.loop:
        print(f'{port} at {a.baud} baud, {a.secs:.0f} s')
        sys.exit(0 if loop_test(port, a.baud, a.secs) else 1)
    bauds = [a.baud] + ([b for b in (460800, 115200, 230400, 921600) if b != a.baud] if a.scan else [])
    for i, baud in enumerate(bauds):
        secs = a.secs if i == 0 or not a.scan else a.secs
        if a.scan and len(bauds) > 1:
            secs = min(a.secs, 3.0)
        print(f'{port} at {baud} baud, {secs:.0f} s')
        frames, p, rd, n_bytes, span = read_port(port, baud, secs, a.raw,
                                                 a if (a.info or a.setup or a.gyrocal) else None, a.gc)
        if frames and a.scan and secs < a.secs:
            print(f'  frames found at {baud} baud - reading {a.secs:.0f} s')
            frames, p, rd, n_bytes, span = read_port(port, baud, a.secs, a.raw, None, a.gc)
        if report(frames, p, rd, n_bytes, span):
            break


if __name__ == '__main__':
    main()
