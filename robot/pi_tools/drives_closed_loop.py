#!/usr/bin/env python3
"""Put the 12 ODrive axes back into closed loop without a jump (Cheondung, run on the Pi; KJ must have asked).

For each node: read the latest encoder estimate (cmd 0x009), send that position as the input position (cmd 0x00C)
so a stale target cannot pull the joint, then request CLOSED_LOOP (cmd 0x007, state 8). Afterwards the heartbeats
are checked. Does not touch quad.service and sends no other targets.

Usage: python3 drives_closed_loop.py           (dry run: prints positions and states only)
       python3 drives_closed_loop.py --go      (sends the commands)
"""
import struct
import sys
import time

import can

NODES = [0x010, 0x011, 0x012, 0x013, 0x014, 0x015, 0x016, 0x017, 0x018, 0x019, 0x020, 0x021]
GO = "--go" in sys.argv
bus = can.interface.Bus(channel="can1", bustype="socketcan")


def listen(dur):
    """Latest encoder position and heartbeat (error, state) per node during dur seconds."""
    pos, hb = {}, {}
    end = time.monotonic() + dur
    while time.monotonic() < end:
        m = bus.recv(0.05)
        if m is None or m.is_remote_frame:
            continue
        node, cmd = m.arbitration_id >> 5, m.arbitration_id & 0x1F
        if cmd == 0x09 and len(m.data) >= 4:
            pos[node] = struct.unpack("<f", bytes(m.data[:4]))[0]
        elif cmd == 0x01 and len(m.data) >= 5:
            hb[node] = (struct.unpack("<I", bytes(m.data[:4]))[0], m.data[4])
    return pos, hb


def send(node, cmd, data):
    bus.send(can.Message(arbitration_id=(node << 5) | cmd, data=data, is_extended_id=False))


pos, hb = listen(0.5)
missing = [n for n in NODES if n not in pos or n not in hb]
for n in NODES:
    print("0x%03X pos %9.4f turn  err 0x%X state %s" % (n, pos.get(n, float("nan")), hb.get(n, (0, 0))[0], hb.get(n, (0, "?"))[1]))
if missing:
    print("NO DATA from", ["0x%03X" % n for n in missing], "- nothing sent")
    sys.exit(1)
if any(hb[n][0] for n in NODES):
    print("a drive reports an error - nothing sent")
    sys.exit(1)
if not GO:
    print("dry run - nothing sent")
    sys.exit(0)

for n in NODES:
    if hb[n][1] == 8:
        continue                                             # already in closed loop: leave it alone
    p, _ = listen(0.05)                                      # fresh position of this node
    x = p.get(n, pos[n])
    send(n, 0x0C, struct.pack("<fhh", x, 0, 0))              # input position = where the joint is now
    time.sleep(0.01)
    send(n, 0x07, struct.pack("<I", 8))                      # AXIS_STATE_CLOSED_LOOP_CONTROL
    time.sleep(0.05)

time.sleep(0.5)
pos2, hb2 = listen(0.6)
bad = 0
for n in NODES:
    e, s = hb2.get(n, (0, "?"))
    moved = pos2.get(n, float("nan")) - pos[n]
    ok = (e == 0 and s == 8)
    bad += not ok
    print("0x%03X state %s err 0x%X  moved %+.4f turn  %s" % (n, s, e, moved, "ok" if ok else "PROBLEM"))
print("all 12 in closed loop" if not bad else "%d drive(s) not in closed loop" % bad)
sys.exit(1 if bad else 0)
