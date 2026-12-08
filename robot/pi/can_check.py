#!/usr/bin/env python3
"""CAN data check for Cheondung (run with quad.service stopped).

Listens on both buses for a few seconds and reports what arrives:
  can1 (250 kbit/s): ODrive drives 0x010..0x021 - encoder frames (cmd 0x009), heartbeats (cmd 0x001)
  can0 (500 kbit/s): MW-AHRS IMU (id 1) - acc 0x33, gyro 0x34, euler 0x35 (0xF0 header)

Usage:  python3 can_check.py [seconds]      (default 2 s)
"""

import os
import struct
import subprocess
import sys
import time

import can

NODES = [0x010, 0x011, 0x012, 0x013, 0x014, 0x015, 0x016, 0x017, 0x018, 0x019, 0x020, 0x021]
RATES = {'can0': 500000, 'can1': 250000}
AXIS_STATE = {0: 'undefined', 1: 'idle', 8: 'closed_loop'}
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0


def link_state(ch):
    out = subprocess.run(['ip', '-details', 'link', 'show', ch], capture_output=True, text=True).stdout
    up = 'state UP' in out or ',UP' in out
    can_state = 'unknown'
    for w in ('ERROR-ACTIVE', 'ERROR-WARNING', 'ERROR-PASSIVE', 'BUS-OFF', 'STOPPED'):
        if w in out:
            can_state = w
    return up, can_state, out


def ensure_up(ch):
    up, st, out = link_state(ch)
    if not out:
        print(f'{ch}: interface not found (CAN HAT / overlay?)')
        return False
    if 'LISTEN-ONLY' in out:
        print(f'{ch}: LISTEN-ONLY is on (no ACKs: senders repeat one frame forever) -> turning it off')
        up = False
    if not up or st in ('BUS-OFF', 'STOPPED'):
        print(f'{ch}: down or {st} -> bringing it up at {RATES[ch]} bit/s')
        os.system(f'sudo ip link set {ch} down')
        os.system(f'sudo ip link set {ch} type can bitrate {RATES[ch]} listen-only off restart-ms 100')
        os.system(f'sudo ip link set {ch} up')
        time.sleep(0.2)
        up, st, _ = link_state(ch)
    print(f'{ch}: {"UP" if up else "DOWN"}, {st}')
    return up


def listen(bus, dur):
    frames = []
    t_end = time.monotonic() + dur
    while time.monotonic() < t_end:
        g = bus.recv(0.1)
        if g is not None:
            frames.append(g)
    return frames


def check_drives(dur):
    print('\n== can1: drives ==')
    if not ensure_up('can1'):
        return
    bus = can.interface.Bus(channel='can1', interface='socketcan')
    frames = listen(bus, dur)
    bus.shutdown()
    enc = {n: [] for n in NODES}
    hb = {n: None for n in NODES}
    other = 0
    for g in frames:
        n, cmd = g.arbitration_id >> 5, g.arbitration_id & 0x1F
        if n not in enc or g.is_remote_frame or len(g.data) < 8:
            other += 1
            continue
        if cmd == 0x009:
            enc[n].append(struct.unpack('<ff', bytes(g.data[:8])))
        elif cmd == 0x001:
            hb[n] = struct.unpack('<IBBBB', bytes(g.data[:8]))
    print(f'{len(frames)} frames in {dur:.1f} s ({other} other)')
    print(' node   enc/s   pos [turn]   vel [turn/s]   state         axis_err   motor/enc/ctrl flags')
    missing = []
    for n in NODES:
        e = enc[n]
        rate = len(e) / dur
        pos, vel = (e[-1] if e else (float('nan'), float('nan')))
        if hb[n] is None:
            st_txt, err_txt, fl_txt = '-- no hb --', '', ''
        else:
            ax_err, ax_st, m_f, e_f, c_f = hb[n]
            st_txt = AXIS_STATE.get(ax_st, str(ax_st))
            err_txt = f'0x{ax_err:08X}'
            fl_txt = f'{m_f}/{e_f}/{c_f & 0x01}'
        if not e:
            missing.append(n)
        print(f' 0x{n:03X} {rate:7.1f} {pos:11.4f} {vel:13.4f}   {st_txt:12s}  {err_txt:10s} {fl_txt}')
    if missing:
        print('NO ENCODER FRAMES from: ' + ' '.join(f'0x{n:03X}' for n in missing))
    else:
        print('encoders ok: all 12 nodes')


def check_imu(dur):
    print('\n== can0: IMU ==')
    if not ensure_up('can0'):
        return
    bus = can.interface.Bus(channel='can0', interface='socketcan')
    frames = listen(bus, dur)
    bus.shutdown()
    cnt = {0x33: 0, 0x34: 0, 0x35: 0}
    last = {}
    ids = set()
    for g in frames:
        ids.add(g.arbitration_id)
        if len(g.data) < 8 or g.data[0] != 0xF0 or g.data[1] not in cnt:
            continue
        k = g.data[1]
        cnt[k] += 1
        last[k] = struct.unpack('<3h', bytes(g.data[2:8]))
    print(f'{len(frames)} frames in {dur:.1f} s, ids seen: ' + (' '.join(f'0x{i:03X}' for i in sorted(ids)) or 'none'))
    scale = {0x33: (1000.0, 'acc [g]'), 0x34: (10.0, 'gyro [deg/s]'), 0x35: (100.0, 'euler r/p/y [deg]')}
    for k, (s, name) in scale.items():
        v = last.get(k)
        txt = ' '.join(f'{x / s:8.3f}' for x in v) if v else '--'
        print(f' 0x{k:02X} {name:18s} {cnt[k] / dur:6.1f} /s   {txt}')
    if all(c > 0 for c in cnt.values()):
        print('imu ok: acc, gyro and euler streams present')
    elif any(cnt.values()):
        print('IMU PARTIAL: some streams missing (output config sc/sp? run imu_cfg.py)')
    else:
        print('NO IMU FRAMES (power, wiring, termination, or 500 kbit/s mismatch)')


if __name__ == '__main__':
    check_drives(DUR)
    check_imu(DUR)
