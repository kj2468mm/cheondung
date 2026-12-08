"""Boot-time logger on the Pi: records the depth latent packets coming from the Jetson (UDP port 5606).

Test tool for the "boot without the router" experiment (2026-12-09). Separate from the robot code: it does not
touch /home/pi/rl, the CAN bus or quad.service. Answers each packet with the "CDA1" acknowledgement so the Jetson
log shows "pi: answers". Remove the service before the robot code itself starts to listen on port 5606.

One line per second in /home/pi/depth_link_log/boot_<n>.log:
    uptime_s  wall_clock  packets  first_seq-last_seq  lost  not_fresh  eth0_carrier  static_addr  router_addr
The wall clock is not reliable without the router (no time server); use the uptime column.
"""
import glob
import os
import socket
import struct
import subprocess
import time

PACK = struct.Struct("<4sIdBI32f")
ACK = struct.Struct("<4sIdBI")
PORT, ACK_PORT = 5606, 5607
DIR = "/home/pi/depth_link_log"


def uptime():
    with open("/proc/uptime") as f:
        return float(f.read().split()[0])


def eth0_state():
    try:
        with open("/sys/class/net/eth0/carrier") as f:
            carrier = f.read().strip()
    except OSError:
        carrier = "?"
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "eth0"], stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=2).stdout
    except Exception:
        out = ""
    return carrier, "yes" if " 10.0.0.1/" in out else "no", "yes" if " 192.168." in out else "no"


os.makedirs(DIR, exist_ok=True)
n_boot = len(glob.glob(os.path.join(DIR, "boot_*.log"))) + 1
log = open(os.path.join(DIR, "boot_%03d.log" % n_boot), "w")
log.write("# started at uptime %.1f s, wall clock %s\n" % (uptime(), time.strftime("%Y-%m-%d %H:%M:%S")))
log.write("# uptime_s wall_clock packets first_seq-last_seq lost not_fresh eth0_carrier static_addr router_addr\n")

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", PORT))
s.settimeout(0.2)
last_seq, t_line, t_sync = None, time.monotonic(), time.monotonic()
n = lost = stale = 0
first = None
while True:
    try:
        data, src = s.recvfrom(1024)
        if len(data) == PACK.size and data[:4] == b"CDL1":
            seq, flags = struct.unpack_from("<I", data, 4)[0], data[16]
            try:
                s.sendto(ACK.pack(b"CDA1", seq, time.time(), 0, 0), (src[0], ACK_PORT))
            except OSError:
                pass
            if last_seq is not None and seq > last_seq:
                lost += seq - last_seq - 1
            if first is None:
                first = seq
            last_seq = seq
            n += 1
            stale += flags != 3
    except socket.timeout:
        pass
    except OSError:
        time.sleep(0.2)
    now = time.monotonic()
    if now - t_line >= 1.0:
        c, st, ro = eth0_state()
        log.write("%8.1f %s %3d %s %d %d %s %s %s\n" % (
            uptime(), time.strftime("%H:%M:%S"), n, "%d-%d" % (first, last_seq) if n else "-", lost, stale, c, st, ro))
        log.flush()
        if now - t_sync >= 5.0:                       # power may be cut at any time
            os.fsync(log.fileno())
            t_sync = now
        t_line, n, lost, stale, first = now, 0, 0, 0, None
