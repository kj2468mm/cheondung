#!/usr/bin/env python3
"""Winding-temperature feasibility probe for Cheondung (read only: remote-frame requests, no commands).

Question (KJ 2026-12-12): can the motor winding temperature be estimated from the winding resistance while the
robot stands still? R = V_bus * I_bus / (1.5 * Iq^2) at standstill, T = T0 + (R / R0 - 1) / 0.00393.
The Pi so far reads only the first 4 bytes (bus voltage) of the drive message 0x017; newer ODrive firmware puts
the drive's bus current into bytes 4-7. This tool shows what the drives really send:
  0x017  bus voltage [V] (bytes 0-3) and, if present, bus current [A] (bytes 4-7), raw bytes printed too
  0x014  Iq setpoint / Iq measured [A]
for every drive, a number of rounds, then mean values per drive and the resistance that follows from them.

It may run next to quad.service (robot standing still or drives idle): it only adds 24 requests per round
(about 2 % bus load at the default pace) and does not touch the interface settings.

Usage:  python3 rtemp_probe.py [rounds] [--nodes all|roll|knee|hip] [--gap 0.02] [--period 1.0] [--save name]
        --save name writes the samples to logs/rtemp_<name>.npz (for the cold / warm comparison)
"""

import struct
import sys
import time

import can

NAMES = {0x010: 'RL hip', 0x011: 'RL knee', 0x012: 'RR hip', 0x013: 'RR knee', 0x014: 'FL hip', 0x015: 'FL knee',
         0x016: 'FR hip', 0x017: 'FR knee', 0x018: 'RL roll', 0x019: 'RR roll', 0x020: 'FL roll', 0x021: 'FR roll'}   # old mounting again (RL54, 2026-12-21)
GROUPS = {'all': sorted(NAMES), 'roll': [0x018, 0x019, 0x020, 0x021], 'knee': [0x011, 0x013, 0x015, 0x017],
          'hip': [0x010, 0x012, 0x014, 0x016]}
CMD_IQ, CMD_VBUS = 0x014, 0x017
ALPHA_CU = 0.00393          # 1/K, copper
IQ_MIN = 0.5                # A, below this the resistance is not computed


def arg(name, default, cast=float):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


def rtr(bus, node, cmd, timeout=0.03):
    """One remote-frame request; returns the answer's data bytes or None."""
    want = (node << 5) | cmd
    while bus.recv(0.0) is not None:
        pass
    try:
        bus.send(can.Message(arbitration_id=want, is_remote_frame=True, dlc=8, is_extended_id=False))
    except can.CanError:
        return None
    dl = time.monotonic() + timeout
    while time.monotonic() < dl:
        g = bus.recv(0.005)
        if g is not None and g.arbitration_id == want and not g.is_remote_frame:
            return bytes(g.data)
    return None


def resistance(vbus, ibus, iq):
    """Phase resistance [ohm] from the electrical input power at standstill, None when not computable."""
    if vbus is None or ibus is None or iq is None or abs(iq) < IQ_MIN or ibus <= 0.0:
        return None
    return vbus * ibus / (1.5 * iq * iq)


def main():
    nodes = GROUPS[arg('--nodes', 'all', str)]
    gap = arg('--gap', 0.02)
    period = arg('--period', 1.0)
    save = arg('--save', None, str)
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    bus = can.interface.Bus(channel='can1', bustype='socketcan')
    bus.set_filters([{'can_id': CMD_IQ, 'can_mask': 0x01F, 'extended': False},
                     {'can_id': CMD_VBUS, 'can_mask': 0x01F, 'extended': False}])
    rows = {n: [] for n in nodes}       # per node: (t, vbus, ibus, iq_set, iq_meas)
    first = True
    t0 = time.monotonic()
    for r in range(rounds):
        t_round = time.monotonic()
        for n in nodes:
            v = rtr(bus, n, CMD_VBUS)
            time.sleep(gap)
            q = rtr(bus, n, CMD_IQ)
            time.sleep(gap)
            vbus = struct.unpack('<f', v[:4])[0] if v is not None and len(v) >= 4 else None
            ibus = struct.unpack('<f', v[4:8])[0] if v is not None and len(v) >= 8 else None
            iq_s, iq_m = struct.unpack('<ff', q[:8]) if q is not None and len(q) >= 8 else (None, None)
            rows[n].append((time.monotonic() - t0, vbus, ibus, iq_s, iq_m))
            if first:
                raw = v.hex(' ') if v is not None else 'no answer'
                print(f'0x{n:03X} {NAMES[n]:8s} 0x017 raw [{raw}] len {len(v) if v is not None else 0}'
                      f'   0x014 {"ok" if q is not None else "no answer"}')
        first = False
        dl = t_round + period - time.monotonic()
        if dl > 0:
            time.sleep(dl)
    bus.shutdown()

    f = lambda x, p=2: '   --' if x is None else f'{x:6.{p}f}'  # noqa: E731
    print(f'\nmeans over {rounds} rounds (answers counted per drive)')
    print(' node  joint     n    Vbus [V]  bytes4-7 as A   Iq set   Iq meas   std     R [ohm]   R spread')
    out = {}
    for n in nodes:
        ok = [x for x in rows[n] if x[1] is not None and x[4] is not None]
        if not ok:
            print(f' 0x{n:03X} {NAMES[n]:8s}  0   no complete answers')
            continue
        vb = sum(x[1] for x in ok) / len(ok)
        ib_list = [x[2] for x in ok if x[2] is not None]
        ib = sum(ib_list) / len(ib_list) if ib_list else None
        iqs = sum(x[3] for x in ok) / len(ok)
        iqm = sum(x[4] for x in ok) / len(ok)
        sd = (sum((x[4] - iqm) ** 2 for x in ok) / len(ok)) ** 0.5
        rs = [resistance(x[1], x[2], x[4]) for x in ok]
        rs = [x for x in rs if x is not None]
        r_mean = sum(rs) / len(rs) if rs else None
        r_sd = (sum((x - r_mean) ** 2 for x in rs) / len(rs)) ** 0.5 if rs else None
        out[n] = r_mean
        print(f' 0x{n:03X} {NAMES[n]:8s} {len(ok):3d}   {f(vb)}    {f(ib, 3)}       {f(iqs)}   {f(iqm)}  {f(sd)}   '
              f'{f(r_mean, 4)}   {f(r_sd, 4)}')
    print('\nReading it: bytes4-7 near 0 with the motors loaded, or changing nonsense -> this firmware does not send the'
          '\nbus current and the resistance cannot be had over CAN. A value that grows with |Iq| and gives a stable R'
          '\n(spread well below 5 % of R) -> usable: 1 % of R is 2.5 K of winding temperature.')
    if save:
        import numpy as np
        arr = {f'n{n:03x}': np.array([[np.nan if y is None else y for y in x] for x in rows[n]], dtype=np.float64)
               for n in nodes}
        np.savez(f'logs/rtemp_{save}.npz', cols=np.array(['t', 'vbus', 'ibus', 'iq_set', 'iq_meas']), **arr)
        print(f'saved logs/rtemp_{save}.npz')


if __name__ == '__main__':
    main()
