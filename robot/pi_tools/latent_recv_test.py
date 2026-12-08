"""Receive the depth latent packets from the Jetson and report rate, gaps and losses. Test only (run from /tmp).

Answers every packet with the "CDA1" acknowledgement. Does not touch the robot code or the CAN bus. Run on the Pi: python3 /tmp/latent_recv_test.py [seconds, default 20]
Packet: see scripts/jetson/depth_pipeline.py.
"""
import socket
import struct
import sys
import time

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
PACK = struct.Struct("<4sIdBI32f")
ACK = struct.Struct("<4sIdBI")
ACK_PORT = 5607
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 5606))
s.settimeout(1.0)
n, lost, bad, last_seq, last_t, gaps, flags_bad, loop_us = 0, 0, 0, None, None, [], 0, []
t0 = time.time()
while time.time() - t0 < DUR:
    try:
        data, _ = s.recvfrom(1024)
    except socket.timeout:
        continue
    t = time.time()
    if len(data) != PACK.size or data[:4] != b"CDL1":
        bad += 1
        continue
    f = PACK.unpack(data)
    seq, flags = f[1], f[3]
    s.sendto(ACK.pack(b"CDA1", seq, t, 0, 0), (_[0], ACK_PORT))        # answer so the Jetson can see the Pi
    if last_seq is not None:
        lost += max(seq - last_seq - 1, 0)
        gaps.append(t - last_t)
    last_seq, last_t = seq, t
    n += 1
    flags_bad += flags != 3
    loop_us.append(f[4])
if n < 2:
    print("received %d packets" % n)
    sys.exit(1)
gaps.sort()
print("packets %d in %.1f s (%.2f Hz) | lost %d | malformed %d | cameras not fresh in %d"
      % (n, DUR, n / DUR, lost, bad, flags_bad))
print("arrival gap ms: median %.1f  p99 %.1f  max %.1f | Jetson loop ms: mean %.1f max %.1f | last latent[0:3] %s"
      % (1e3 * gaps[len(gaps) // 2], 1e3 * gaps[int(len(gaps) * 0.99)], 1e3 * gaps[-1],
         sum(loop_us) / len(loop_us) / 1e3, max(loop_us) / 1e3, ["%.3f" % v for v in f[5:8]]))
