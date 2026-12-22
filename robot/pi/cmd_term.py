#!/usr/bin/env python3
"""Send controller lines to the walking loop from a terminal on the Pi (test input, RL37).

Same line format as the UART from the ESP32 bridge: <m,vx,vz,vr,tr,tp,ty,a,h*CS>, CS = XOR of the body (2 hex digits).
Units as on the UART (integers): vx forward (limit 1000), vz side (600), vr turn (92), tr / tp / ty tilt,
a button 0-9, h height x10, m mode 0 walk / 1 tilt.

  python3 cmd_term.py --vx 400 --t 5          forward 400 for 5 s, then zero lines for 0.5 s
  python3 cmd_term.py --seq "0,0,0:3 400,0,0:5 0,0,0:3 -300,0,0:4"     vx,vz,vr:seconds steps
  python3 cmd_term.py --raw                   read ready-made <...*CS> lines from stdin, send each once
Lines go out at 20 Hz; the walking loop returns to the zero command 0.5 s after the last line (Ctrl-C or a lost
ssh connection therefore stops the robot's walking command). A non-neutral line from the real controller takes over.
"""
import argparse
import socket
import sys
import time

PORT = 5599
RATE = 20.0


def line(m=0, vx=0, vz=0, vr=0, tr=0, tp=0, ty=0, a=0, h=0):
    body = ','.join(str(int(v)) for v in (m, vx, vz, vr, tr, tp, ty, a, h))
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f'<{body}*{c:02X}\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('m', 'vx', 'vz', 'vr', 'tr', 'tp', 'ty', 'a', 'h'):
        ap.add_argument('--' + k, type=int, default=0)
    ap.add_argument('--t', type=float, default=2.0, help='seconds to hold the command')
    ap.add_argument('--seq', default=None, help='steps "vx,vz,vr:seconds ..." (other fields from the options)')
    ap.add_argument('--raw', action='store_true', help='send lines read from stdin as they are')
    ap.add_argument('--print', action='store_true', help='only print the line, send nothing')
    g = ap.parse_args()
    base = {k: getattr(g, k) for k in ('m', 'vx', 'vz', 'vr', 'tr', 'tp', 'ty', 'a', 'h')}
    if g.print:
        sys.stdout.write(line(**base))
        return
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = ('127.0.0.1', PORT)
    if g.raw:
        for ln in sys.stdin:
            sk.sendto(ln.encode('ascii', 'ignore'), dst)
        return
    steps = []
    if g.seq:
        for part in g.seq.split():
            v, sec = part.split(':')
            vx, vz, vr = (int(x) for x in v.split(','))
            steps.append((dict(base, vx=vx, vz=vz, vr=vr), float(sec)))
    else:
        steps.append((base, g.t))
    steps.append((dict(base, vx=0, vz=0, vr=0, tr=0, tp=0, ty=0, a=0), 0.5))
    try:
        for d, sec in steps:
            ln = line(**d).encode('ascii')
            print(ln.decode().strip(), f'for {sec:g} s', flush=True)
            end = time.monotonic() + sec
            while time.monotonic() < end:
                sk.sendto(ln, dst)
                time.sleep(1.0 / RATE)
    except KeyboardInterrupt:
        print('stopped: zero command after 0.5 s')


if __name__ == '__main__':
    main()
