#!/usr/bin/env python3
"""Wiggle one ODrive node a little so you can see which joint it is (run with quad.service stopped).

Reads the node's encoder (cmd 0x009), moves it +amp / -amp around that position a few times with TRAP_TRAJ
(cmd 0x00B, 0x00C) and returns it to where it started. Only this node gets commands; the other drives keep
whatever they were doing.

Usage:  python3 node_wiggle.py [node] [amp_turn] [cycles]
        python3 node_wiggle.py 0x018            (default amp 0.3 motor turn, 3 cycles)
Roll drives: 1 motor turn = 10 deg joint (36:1), so 0.3 turn = 3 deg.

Expected place (can_do_rl_f.py: idl / sidl, code legs 0 RL, 1 RR, 2 FL, 3 FR; rolls as of RL54, old mounting again
since 2026-12-21; RL27 .. RL53 had 0x018 FR, 0x019 FL, 0x020 RR, 0x021 RL):
  0x010 RL hip   0x011 RL knee   0x012 RR hip   0x013 RR knee
  0x014 FL hip   0x015 FL knee   0x016 FR hip   0x017 FR knee
  0x018 RL roll  0x019 RR roll   0x020 FL roll  0x021 FR roll
"""

import os
import struct
import subprocess
import sys
import time

import can

PLACE = {0x010: 'RL hip', 0x011: 'RL knee', 0x012: 'RR hip', 0x013: 'RR knee',
         0x014: 'FL hip', 0x015: 'FL knee', 0x016: 'FR hip', 0x017: 'FR knee',
         0x018: 'RL roll', 0x019: 'RR roll', 0x020: 'FL roll', 0x021: 'FR roll'}
AXIS_STATE = {0: 'undefined', 1: 'idle', 8: 'closed_loop'}
AMP_MAX = 1.0          # motor turns, safety cap
HALF_S = 0.8           # time at each side [s]

node = int(sys.argv[1], 0) if len(sys.argv) > 1 else 0x018
amp = min(abs(float(sys.argv[2])), AMP_MAX) if len(sys.argv) > 2 else 0.3
cycles = int(sys.argv[3]) if len(sys.argv) > 3 else 3


def service_running():
    r = subprocess.run(['systemctl', 'is-active', 'quad.service'], capture_output=True, text=True)
    return r.stdout.strip() == 'active'


def ensure_can1():
    out = subprocess.run(['ip', '-details', 'link', 'show', 'can1'], capture_output=True, text=True).stdout
    if 'state UP' not in out and ',UP' not in out or 'BUS-OFF' in out or 'LISTEN-ONLY' in out:
        print('can1: bringing it up at 250000 bit/s')
        os.system('sudo ip link set can1 down')
        os.system('sudo ip link set can1 up type can bitrate 250000 listen-only off restart-ms 100')
        time.sleep(0.2)


def wait_frame(bus, cmd, timeout=1.0):
    want = (node << 5) | cmd
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        g = bus.recv(0.05)
        if g is not None and g.arbitration_id == want and not g.is_remote_frame and len(g.data) >= 8:
            return g
    return None


def read_pos(bus):
    g = wait_frame(bus, 0x009)
    if g is None:
        bus.send(can.Message(arbitration_id=(node << 5) | 0x009, is_remote_frame=True, is_extended_id=False))
        g = wait_frame(bus, 0x009)
    return None if g is None else struct.unpack('<ff', bytes(g.data[:8]))


def send_pos(bus, pos):
    bus.send(can.Message(arbitration_id=(node << 5) | 0x00C,
                         data=list(struct.pack('<fhh', pos, 0, 0)), is_extended_id=False))


def main():
    if service_running():
        print('quad.service is running - stop it first: sudo systemctl stop quad.service')
        return
    ensure_can1()
    bus = can.interface.Bus(channel='can1', interface='socketcan')
    try:
        print(f'node 0x{node:03X}: expected {PLACE.get(node, "unknown node")}')
        hb = wait_frame(bus, 0x001, 1.5)
        if hb is None:
            print('no heartbeat from this node - wrong id or drive off')
            return
        err, st = struct.unpack('<IB', bytes(hb.data[:5]))
        print(f'  state {AXIS_STATE.get(st, st)}, axis error 0x{err:08X}')
        if st != 8 or err:
            print('  not in closed loop without errors - nothing sent')
            return
        pv = read_pos(bus)
        if pv is None:
            print('  no encoder frame - nothing sent')
            return
        p0 = pv[0]
        print(f'  start position {p0:+.4f} turn')
        # position control + TRAP_TRAJ so each step is a smooth move
        bus.send(can.Message(arbitration_id=(node << 5) | 0x00B, data=list(struct.pack('<II', 3, 5)),
                             is_extended_id=False))
        send_pos(bus, p0)
        time.sleep(0.2)
        print(f'  wiggle +-{amp:.2f} turn x {cycles} (roll: +-{amp * 10:.1f} deg joint)')
        for k in range(cycles):
            for sgn in (1.0, -1.0):
                send_pos(bus, p0 + sgn * amp)
                time.sleep(HALF_S)
                pv = read_pos(bus)
                if pv is not None:
                    print(f'    {k + 1}/{cycles} target {p0 + sgn * amp:+.4f}  measured {pv[0]:+.4f} turn')
        send_pos(bus, p0)
        time.sleep(HALF_S)
        pv = read_pos(bus)
        if pv is not None:
            print(f'  back at {pv[0]:+.4f} turn (start {p0:+.4f}, diff {pv[0] - p0:+.4f})')
    except KeyboardInterrupt:
        print('stopped - sending the start position back')
        try:
            send_pos(bus, p0)
        except NameError:
            pass
    finally:
        bus.shutdown()


if __name__ == '__main__':
    main()
